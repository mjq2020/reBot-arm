"""A PPO episode covers a complete physical tabletop, including retries and bin delivery."""

from enum import IntEnum

import torch
from isaaclab.utils.math import quat_apply

from grasping.household import HouseholdGraspEnv
from grasping.pregrasp import PregraspReward


class Phase(IntEnum):
    GRASP = 0
    RAISE = 1
    CARRY = 2
    RELEASE = 3
    SETTLE = 4
    RETURN = 5
    HOME = 6
    RETRY = 7


class TableClearingEnv(HouseholdGraspEnv):
    counter_names = ("tables", "cleared", "attempts", "grasps", "last_attempts", "last_grasps",
                     "edge_attempts", "edge_grasps", "deposited", "transfer_failures", "initial_items",
                     "finished_table_attempts", "finished_table_deposits", "attempts_with_contact",
                     "attempt_min_distance_sum_um")

    def __init__(self, cfg, spec):
        super().__init__(cfg, spec)
        self.table_cfg = spec["table_training"]
        stages = self.settings["count_curriculum_policy_steps"]
        self.count_max = stages[0][1]
        self.full_table_size = stages[-1][1]
        self.phase = torch.zeros_like(self.target)
        self.phase_step = torch.zeros_like(self.phase)
        self.phase_duration = self.phase.new_tensor([0, 30, 60, 20, 15, 60, 10, 40])
        self.attempt_step = torch.zeros_like(self.phase)
        self.attempt_contact = torch.zeros_like(self.success)
        self.attempt_min_distance = self.initial_object_z.new_full((self.num_envs,), torch.inf)
        self.failures = torch.zeros_like(self.phase)
        self.initial_count = torch.zeros_like(self.phase)
        self.table_attempts = torch.zeros_like(self.phase)
        self.edge_items = torch.zeros_like(self.active)
        self.table_done = torch.zeros_like(self.success)
        self.phase_start_q = self.joint_targets.clone()
        self.phase_goal_q = self.joint_targets.clone()
        self.macro_q = self.joint_targets.clone()
        self.pregrasp = None
        if "pregrasp" in spec["reward"]:
            self.pregrasp = PregraspReward(spec["reward"]["pregrasp"], self.active)
            self.counter_names += ("attempts_reaching_pregrasp",)
        self.counters = self.phase.new_zeros(len(self.counter_names))

    def _reset_idx(self, env_ids):
        if not hasattr(self, "phase"):
            return super()._reset_idx(env_ids)
        ids = self.rows if env_ids is None else torch.as_tensor(env_ids, device=self.device).long()
        # The parent records the outcome of the old table and spawns the new one.
        self.phase[ids] = Phase.GRASP
        super()._reset_idx(ids)
        self.phase_step[ids] = self.attempt_step[ids] = self.failures[ids] = 0
        self.attempt_contact[ids] = False
        self.attempt_min_distance[ids] = torch.inf
        if self.pregrasp is not None:
            self.pregrasp.reset_table(ids)
        self.table_done[ids] = False
        self.table_attempts[ids] = 0
        self.initial_count[ids] = self.active[ids].sum(-1)
        lo = self.workspace_lower.new_tensor(self.settings["xy_min"])
        hi = self.workspace_lower.new_tensor(self.settings["xy_max"])
        xy = self.pool.data.body_link_pose_w.torch[ids, :, :2] - self.scene.env_origins[ids, None, :2]
        unit = (xy - lo) / (hi - lo)
        self.edge_items[ids] = self.active[ids] & (torch.minimum(unit, 1 - unit).amin(-1)
                                                  <= self.table_cfg["edge_band_fraction"])

    def potential(self):
        distance, _, grip, lift = self.grasp_geometry()
        weights = self.spec["reward"]["potential"]
        return (weights["reach_weight"] * torch.exp(-distance.norm(dim=-1) / weights["reach_distance_scale_m"])
                + weights["contact_weight"] * grip
                + weights["grasped_lift_weight"] * grip * (lift / self.spec["success"]["lift_height_m"]).clamp(0, 1)
                + weights["hold_progress_weight"] * self.hold_valid.float().mean(-1))

    def _pre_physics_step(self, actions):
        self.extras.pop("table_result", None)
        self.raised_before_action = self.was_grasped.clone()
        self.action_phase = self.phase.clone()
        self.policy_step = self.action_phase == Phase.GRASP
        self.attempt_step += self.policy_step.long()
        self.phase_step += (~self.policy_step).long()
        super()._pre_physics_step(torch.where(self.policy_step[:, None], actions, 0.))
        if self.pregrasp is not None:
            self.reference_before = self.grasp_reference_world()
            self.distance_before = (self.tcp_pose()[0] - self.reference_before).norm(dim=-1)
        t = (self.phase_step / self.phase_duration[self.phase].clamp_min(1)).clamp(0, 1)
        self.macro_q = torch.lerp(self.phase_start_q, self.phase_goal_q, (t*t*(3-2*t))[:, None])
        carry = (self.phase == Phase.RAISE) | (self.phase == Phase.CARRY)
        self.macro_q[:, self.finger_ids] = torch.where(carry[:, None],
            self.phase_goal_q[:, self.finger_ids], self.macro_q[:, self.finger_ids])

    def _apply_action(self):
        super()._apply_action()
        self.joint_targets.copy_(torch.where(self.policy_step[:, None], self.joint_targets, self.macro_q))
        self.robot.actuators.target_command.set_position_index(value=self.joint_targets)

    def _track_approach(self, relative, grip):
        self.attempt_contact |= self.policy_step & grip
        distance = relative.norm(dim=-1).masked_fill(~self.policy_step, torch.inf)
        torch.minimum(self.attempt_min_distance, distance, out=self.attempt_min_distance)

    def _record_hold(self, relative, grip):
        self._track_approach(relative, grip)
        super()._record_hold(relative, grip)

    def _start_motion(self, mask, phase):
        ids = mask.nonzero().flatten()
        if not len(ids):
            return
        current = self.robot.data.joint_pos.torch[ids]
        home = self.robot.data.default_joint_pos.torch if self.transfer is None else self.transfer.home_q
        goal = home[ids].clone()
        if phase in (Phase.RAISE, Phase.CARRY, Phase.RELEASE, Phase.SETTLE):
            goal[:, self.arm_ids[:5]] = goal.new_tensor([0., -1.9963, -2.1010, 1.50, 0.])
            goal[:, self.arm_ids[-1]] = (current[:, self.arm_ids[-1]] if phase == Phase.RAISE
                                          else self.phase_goal_q[ids, self.arm_ids[-1]])
            if phase != Phase.RAISE:
                goal[:, self.arm_ids[0]] = -2.72
            goal[:, self.finger_ids] = self.joint_targets[ids][:, self.finger_ids]
        if phase in (Phase.RELEASE, Phase.SETTLE, Phase.RETURN):
            goal[:, self.finger_ids] = goal.new_tensor([.04, -.04])
        self.phase[ids] = phase
        self.phase_step[ids] = 0
        self.phase_start_q[ids] = current
        self.phase_goal_q[ids] = goal

    def _start_attempt(self, mask):
        ids = mask.nonzero().flatten()
        if not len(ids):
            return
        self.phase[ids] = Phase.GRASP
        self.attempt_step[ids] = self.phase_step[ids] = 0
        self.attempt_contact[ids] = False
        self.attempt_min_distance[ids] = torch.inf
        if self.pregrasp is not None:
            self.pregrasp.reached_this_attempt[ids] = False
        self.was_grasped[ids] = False
        self.samples[ids] = 0
        self.hold_valid[ids] = False
        self.hold_relative[ids] = 0
        self.actions[ids] = self.previous_actions[ids] = 0
        self.yaw[ids] = 0
        self.opening[ids] = self.robot.data.joint_pos.torch[ids, self.finger_ids[0]] * 2
        self.history_new[ids] = True
        self.approach.reset(ids)
        self.select_target()

    def _bounds(self, env_ids, items):
        pose = self.pool.data.body_link_pose_w.torch[env_ids, items]
        vertices = self.vertices[items]
        rotated = quat_apply(pose[:, None, 3:].expand(-1, vertices.shape[1], -1).reshape(-1, 4),
                             vertices.reshape(-1, 3)).reshape_as(vertices)
        center = pose[:, :3] - self.scene.env_origins[env_ids]
        return rotated.amin(1) + center, rotated.amax(1) + center

    def _inside_receiver(self, ids, items):
        low, high = self._bounds(ids, items)
        return ((low >= low.new_tensor([-1.062, -.332, .125])).all(-1)
                & (high <= high.new_tensor([-.638, .092, .63])).all(-1))

    def _get_dones(self):
        super()._get_dones()
        phase = self.action_phase
        policy = self.policy_step
        carrying = (phase == Phase.RAISE) | (phase == Phase.CARRY)
        moving_item = carrying | (phase == Phase.RELEASE) | (phase == Phase.SETTLE)
        positions = self.pool.data.body_link_pose_w.torch[:, :, :3] - self.scene.env_origins[:, None]
        off_table = ((positions[:, :, 2] < .735) | (positions[:, :, 0].abs() > .60)
                     | (positions[:, :, 1].abs() > .35)) & self.active
        off_table[self.rows, self.target] &= ~moving_item
        self.table_unsafe = (policy & self.unsafe) | self.collision_this_step | off_table.any(-1)
        self.table_unsafe |= self.robot.data.joint_vel.torch[:, self.arm_ids].abs().amax(-1) > 5
        relative, bottom, grip, lift = self.grasp_geometry()
        self._track_approach(relative, grip)
        macro_failed = carrying & ((relative.norm(dim=-1) > .065) | (positions[self.rows,self.target,2] < .81))
        macro_failed |= (phase == Phase.CARRY) & (bottom < .91)
        ends = ~policy & (self.phase_step >= self.phase_duration[phase])
        joint_error = (self.robot.data.joint_pos.torch - self.phase_goal_q)[:, self.arm_ids].abs().amax(-1)
        macro_failed |= ends & (joint_error > .12)
        ids = (ends & (phase == Phase.CARRY)).nonzero().flatten()
        if len(ids):
            _, high = self._bounds(ids, self.target[ids])
            macro_failed[ids] |= high[:, 0] >= -.60
        ids = (ends & (phase == Phase.SETTLE)).nonzero().flatten()
        if len(ids):
            macro_failed[ids] |= ~self._inside_receiver(ids, self.target[ids])
        self.table_unsafe |= macro_failed
        self.grasp_event = policy & self.success & ~self.table_unsafe
        self.lost_event = policy & self.lost & ~self.table_unsafe
        self.timeout_event = (policy & (self.attempt_step >= self.table_cfg["attempt_steps"])
                              & ~(self.grasp_event | self.lost_event | self.table_unsafe))
        failed_attempt = self.lost_event | self.timeout_event
        attempt_end = self.grasp_event | failed_attempt | (policy & self.table_unsafe)
        last = (self.active.sum(-1) == 1) & (self.initial_count > 1)
        edge = self.edge_items[self.rows, self.target]
        self.failures += failed_attempt.long()
        self.failures.masked_fill_(self.grasp_event, 0)
        self.table_done = self.table_unsafe | (self.failures >= self.spec["task"]["max_consecutive_failed_attempts"])
        ends &= ~self.table_done
        self.deposited = ends & (phase == Phase.SETTLE)
        ids = self.deposited.nonzero().flatten()
        self.active[ids, self.target[ids]] = False
        home = ends & ((phase == Phase.HOME) | (phase == Phase.RETRY))
        self.success = home & ~self.active.any(-1)
        ids, items = (self.success[:, None] & self.gravity_enabled).nonzero(as_tuple=True)
        if len(ids):
            escaped = ~self._inside_receiver(ids, items)
            self.table_unsafe[ids[escaped]] = True
            self.table_done |= self.table_unsafe
            self.success &= ~self.table_unsafe
        self.table_done |= self.success
        # The deterministic retry budget bounds a table. This independent limit
        # marks an incomplete table even if a future controller gets stuck.
        self.table_done |= self.episode_length_buf >= self.max_episode_length
        self.table_attempts += attempt_end.long()
        if self.table_done.any():
            self.extras["table_result"] = torch.stack((self.success, self.initial_count,
                self.initial_count - self.active.sum(-1), self.table_attempts, self.table_unsafe), dim=-1)
        counts = (self.table_done, self.success, attempt_end, self.grasp_event, attempt_end & last,
                  self.grasp_event & last, attempt_end & edge, self.grasp_event & edge, self.deposited,
                  self.table_unsafe & ~policy, self.initial_count * self.table_done,
                  self.table_attempts * self.table_done, (self.initial_count - self.active.sum(-1)) * self.table_done,
                  attempt_end & self.attempt_contact,
                  (self.attempt_min_distance.masked_fill(~attempt_end, 0.) * 1e6).round().long())
        if self.pregrasp is not None:
            tcp = self.tcp_pose()[0]
            joints = self.robot.data.joint_pos.torch[:, self.finger_ids]
            free = self.finger_forces().amax(-1) <= self.spec["success"]["minimum_normal_contact_force_per_finger_n"]
            eligible = policy & ~self.table_unsafe & ~self.was_grasped & (lift.abs() <= .01)
            self.milestone_bonus, self.progress_bonus = self.pregrasp.step(
                self.rows, self.target, self.distance_before, (tcp - self.reference_before).norm(dim=-1),
                tcp - self.grasp_reference_world(), joints[:, 0] - joints[:, 1], free, eligible)
            counts += (attempt_end & self.pregrasp.reached_this_attempt,)
        self.counters += torch.stack([x.sum() for x in counts])
        finished = attempt_end.nonzero().flatten()
        if len(finished):
            for item, passed in zip(self.target[finished].tolist(), self.grasp_event[finished].tolist()):
                self.shape_completed[self.items[item]["family"]].append(passed)
        self._start_motion(self.grasp_event & ~self.table_done, Phase.RAISE)
        self._start_motion(failed_attempt & ~self.table_done, Phase.RETRY)
        for old, new in ((Phase.RAISE, Phase.CARRY), (Phase.CARRY, Phase.RELEASE),
                         (Phase.RELEASE, Phase.SETTLE), (Phase.SETTLE, Phase.RETURN), (Phase.RETURN, Phase.HOME)):
            self._start_motion(ends & (phase == old), new)
        self.next_attempt = home & ~self.table_done
        return self.table_done, torch.zeros_like(self.table_done)

    def _get_rewards(self):
        p = self.spec["reward"]
        phi = torch.where(self.grasp_event | self.lost_event | self.timeout_event | self.table_done,
                          0., self.potential())
        shaping = p["potential"]["weight"] * (p["potential"]["gamma"] * phi - self.previous_phi)
        shaping += self.approach.reward(self) + self.step_dt * p["time_cost_per_s"]
        shaping += p["action_rate_cost_at_10hz"] * ((self.actions - self.previous_actions) / 2).square().mean(-1)
        reopen = ((self.opening - self.approach.previous_opening) / .004).clamp(0, 1)
        shaping -= p["post_lift_reopen_cost"] * self.raised_before_action * reopen
        reward = torch.where(self.policy_step, shaping, 0.)
        if self.pregrasp is not None:
            reward += self.milestone_bonus + self.progress_bonus
            self.extras["log"]["Reach/pregrasp_bonus"] = self.milestone_bonus.mean()
            self.extras["log"]["Reach/new_distance_bonus"] = self.progress_bonus.mean()
        reward += p["stable_grasp"] * self.grasp_event + p["confirmed_deposit"] * self.deposited
        reward += p["full_table_clear"] * self.success + p["incomplete_table"] * (self.table_done & ~self.success)
        reward += p["unsafe_collision_or_object_off_table_terminal"] * self.table_unsafe
        reward += p["lost_grasp_before_success_terminal"] * self.lost_event + p["timeout_truncation"] * self.timeout_event
        self.episode_return += reward
        self._start_attempt(self.next_attempt)
        return reward

    def _get_observations(self):
        obs = super()._get_observations()
        # Deployment and the WebRTC demo both restart this feature on returning home.
        obs["policy"][:, -1] = self.attempt_step / self.table_cfg["attempt_steps"]
        obs["critic"][:, obs["policy"].shape[-1]-1] = obs["policy"][:, -1]
        obs["table_state"] = torch.stack((self.active.sum(-1) / self.full_table_size,
            self.initial_count / self.full_table_size, self.failures / self.spec["task"]["max_consecutive_failed_attempts"],
            self.phase / max(Phase), self.phase_step / self.phase_duration[self.phase].clamp_min(1)), dim=-1)
        obs["policy_active"] = (self.phase == Phase.GRASP).unsqueeze(-1)
        return obs
