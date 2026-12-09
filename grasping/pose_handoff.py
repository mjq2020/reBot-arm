"""Open-jaw visual positioning, followed by an actor-independent close and lift."""

import math

import torch
from isaaclab.utils.math import quat_apply

from grasping.env import GraspEnv
from grasping.rewards import near_yaw_potential
from grasping.visibility_control import VISIBLE


class PoseHandoffEnv(GraspEnv):
    def __init__(self, cfg, spec, **kwargs):
        super().__init__(cfg, spec, **kwargs)
        self.handoff = spec["implementation"]["pose_handoff"]
        self.execute_grasp = False
        self.request_ticks = torch.zeros_like(self.samples)
        self.macro_ticks = torch.zeros_like(self.samples)
        self.close_ticks = round(self.handoff["close_duration_s"] / self.step_dt)
        self.macro_limit = self.close_ticks + round(self.handoff["lift_timeout_s"] / self.step_dt)
        self.latched_pose = torch.zeros_like(self.target_pose[:, :3])
        self.latched_yaw = torch.zeros_like(self.yaw)
        self.request = torch.zeros_like(self.success)
        self.committed = self.request.clone()
        self.correct = self.request.clone()
        self.ever_positioned = self.request.clone()
        self.unit_y = torch.zeros_like(self.latched_pose)
        self.unit_y[:, 1] = 1
        self.count_names = ("visible_episodes", "position_reached", "requests", "correct_requests", "stable_lifts")
        self.last_handoff = self.yaw.new_zeros(self.num_envs, len(self.count_names))
        self.handoff_counts = self.last_handoff.new_zeros(len(self.count_names))
        self.request_pose_errors = self.yaw.new_zeros(self.num_envs, 4)

    def handoff_target(self):
        obj = self.object.data.root_link_pose_w.torch
        goal = obj[:, :3].clone()
        goal[:, 2] += self.handoff["center_offset_z_m"]
        return goal, quat_apply(obj[:, 3:], self.unit_y), 2 * self.cube_half_size[1], 2 * self.cube_half_size[0], False

    def geometry_details(self, *, record_request=False):
        """Privileged geometry metrics for rewards, critic, teacher and diagnosis."""
        goal, short_axis, width, length, free_yaw = self.handoff_target()
        tcp, wrist = self.tcp_pose()
        err = tcp - goal
        jaw = torch.nn.functional.normalize(quat_apply(wrist, self.unit_y)[:, :2], dim=-1)
        short_axis = torch.nn.functional.normalize(short_axis[:, :2], dim=-1)
        dot_raw = (jaw * short_axis).sum(1)
        aligned_axis = torch.where((dot_raw < 0)[:, None], -short_axis, short_axis)
        cos = dot_raw.abs().clamp(max=1)
        cross_z = jaw[:, 0] * aligned_axis[:, 1] - jaw[:, 1] * aligned_axis[:, 0]
        signed_yaw = torch.atan2(cross_z, cos)
        sin = cross_z.abs()
        projected = length * sin + width * cos
        if torch.is_tensor(free_yaw):
            projected = torch.where(free_yaw, width, projected)
            cos = torch.where(free_yaw, 1., cos)
            signed_yaw = torch.where(free_yaw, 0., signed_yaw)
        elif free_yaw:
            projected = torch.as_tensor(width, device=self.device, dtype=cos.dtype).expand_as(cos)
            cos = torch.ones_like(cos)
            signed_yaw = torch.zeros_like(cos)
        required_gap = projected + 2 * ((jaw * err[:, :2]).sum(1).abs() + self.handoff["pad_margin_m"])
        measured_gap = self.robot.data.joint_pos.torch[:, self.finger_ids].abs().sum(1)
        ready = ((err[:, :2].norm(dim=-1) <= self.handoff["xy_tolerance_m"])
                 & (err[:, 2].abs() <= self.handoff["z_tolerance_m"])
                 & (cos >= math.cos(math.radians(self.handoff["yaw_tolerance_deg"])))
                 & (measured_gap >= required_gap))
        if record_request:
            constrained = torch.ones_like(cos) - torch.as_tensor(free_yaw, device=self.device).to(cos.dtype)
            errors = torch.stack((1000 * err[:, :2].norm(dim=-1), 1000 * err[:, 2],
                                  torch.rad2deg(torch.acos(cos)), constrained), dim=1)
            self.request_pose_errors.copy_(torch.where(self.request[:, None], errors, self.request_pose_errors))
        return err, err.norm(dim=-1), cos, signed_yaw, required_gap, measured_gap, free_yaw, ready

    def geometry(self, *, record_request=False):
        """Privileged labels for rewards and diagnosis only."""
        _, distance, cos, _, _, _, _, ready = self.geometry_details(record_request=record_request)
        return distance, cos, ready

    def pose_miss_ratio(self, err, signed_yaw, required_gap, measured_gap, free_yaw):
        """Normalized worst-axis error ratio; <= 1.0 iff inside the ready envelope."""
        s = self.handoff
        xy_ratio = err[:, :2].norm(dim=-1) / s["xy_tolerance_m"]
        z_ratio = err[:, 2].abs() / s["z_tolerance_m"]
        z_above_scale = float(s.get("z_above_penalty_scale", 1.0))
        if z_above_scale != 1.0:
            above = err[:, 2] > s["z_tolerance_m"]
            z_ratio = torch.where(above, 1.0 + z_above_scale * (z_ratio - 1.0), z_ratio)
        yaw_tol = math.radians(s["yaw_tolerance_deg"])
        yaw_ratio = signed_yaw.abs() / yaw_tol
        if torch.is_tensor(free_yaw):
            yaw_ratio = torch.where(free_yaw, 0., yaw_ratio)
        elif free_yaw:
            yaw_ratio = torch.zeros_like(xy_ratio)
        gap_ratio = ((required_gap - measured_gap) / 0.010).clamp_min(0.) + torch.where(
            measured_gap < required_gap, 1.0, 0.0)
        return torch.stack((xy_ratio, z_ratio, yaw_ratio, gap_ratio), dim=1).amax(dim=1)

    def potential(self):
        s = self.handoff
        err, distance, aligned, _, _, _, _, _ = self.geometry_details()
        # Give a measurable signal even far above the block at hardware servo speeds.
        yaw_scale = float(s.get("yaw_distance_scale_m", 0.05))
        yaw_floor = float(s.get("yaw_far_floor", 0.0))
        yaw_gain = yaw_floor + (1.0 - yaw_floor) * torch.exp(-distance / yaw_scale)
        value = -s["progress_per_m"] * distance + s["orientation_weight"] * aligned * yaw_gain
        fine_xy_w = float(s.get("fine_xy_weight", 0.0))
        if fine_xy_w > 0:
            fine_xy_scale = float(s.get("fine_xy_scale_m", 0.015))
            value = value + fine_xy_w * torch.exp(-err[:, :2].norm(dim=-1) / fine_xy_scale)
        fine_z_w = float(s.get("fine_z_weight", 0.0))
        if fine_z_w > 0:
            fine_z_scale = float(s.get("fine_z_scale_m", 0.010))
            value = value + fine_z_w * torch.exp(-err[:, 2].abs() / fine_z_scale)
        settings = self.spec["implementation"].get("near_yaw_shaping")
        if settings is not None:
            value = value + near_yaw_potential(distance, aligned, settings)
        return value

    def _pre_physics_step(self, actions):
        s = self.handoff
        enabled = actions[:, 5] > self.visibility.cfg["enable_threshold"]
        asking = enabled & (actions[:, 4] < s["request_threshold"]) & ~self.committed
        self.request_ticks = torch.where(asking, self.request_ticks + 1, 0)
        self.request = self.request_ticks == s["request_steps"]
        self.committed |= self.request
        tcp, wrist = self.tcp_pose(controller=True)
        jaw = quat_apply(wrist, self.unit_y)
        measured_yaw = torch.atan2(-jaw[:, 0], jaw[:, 1])
        self.latched_pose.copy_(torch.where(self.request[:, None], tcp, self.latched_pose))
        self.latched_yaw = torch.where(self.request, measured_yaw, self.latched_yaw)
        # Score the pose at takeover. The score never gates the actuator.
        _, _, ready = self.geometry(record_request=self.execute_grasp)
        self.correct |= self.request & ready & (self.visibility.mode == VISIBLE) & self.visibility.visible
        self.macro_ticks += self.committed.long()
        command = actions.clone()
        command[:, 4] = s["open_aperture_m"] / .04 - 1
        goal = self.latched_pose.clone()
        goal[:, 2] += s["lift_distance_m"] * (self.macro_ticks > self.close_ticks)
        fixed = torch.ones_like(actions)
        fixed[:, :3] = (goal - tcp) / self.spec["action"]["translation_norm_limit_m_per_policy_step"]
        if self.spec["action"].get("frame") == "yaw_local":
            cos_y, sin_y = measured_yaw.cos(), measured_yaw.sin()
            fx, fy = fixed[:, 0].clone(), fixed[:, 1].clone()
            fixed[:, 0] = cos_y * fx + sin_y * fy
            fixed[:, 1] = -sin_y * fx + cos_y * fy
        base_yaw = measured_yaw if self.spec["implementation"].get("closed_loop_yaw") else self.yaw
        delta_yaw = self.latched_yaw - base_yaw
        fixed[:, 3] = torch.atan2(delta_yaw.sin(), delta_yaw.cos()) / self.spec["action"]["yaw_limit_rad_per_policy_step"]
        # Opening is kept constant throughout PPO, including its terminal step.
        fixed[:, 4] = -1 if self.execute_grasp else s["open_aperture_m"] / .04 - 1
        super()._pre_physics_step(torch.where(self.committed[:, None], fixed, command))

    def _eligible_physical_grasp(self):
        return self.committed

    def _get_dones(self):
        terminated, timed_out = super()._get_dones()
        physical = self.success & self.committed
        distance, _, ready = self.geometry()
        visible = (self.visibility.mode == VISIBLE) & self.visibility.visible
        self.correct &= ~(self.unsafe & self.request)
        self.ever_positioned |= ready & visible & (~self.committed | self.request)
        self.ever_positioned |= self.correct
        if self.execute_grasp:
            self.success = physical
            # A late request still receives the full independent execution window.
            terminated = ((terminated & ~self.committed) | self.unsafe | self.lost | physical
                          | (self.macro_ticks >= self.macro_limit))
            timed_out &= ~self.committed
        else:
            self.success = self.correct & self.request
            terminated |= self.request
            timed_out &= ~terminated
        count = visible.sum().clamp_min(1)
        self.extras["log"]["Handoff/visible_pose_error_m"] = (distance * visible).sum() / count
        if self.validation_mode:
            return torch.zeros_like(terminated), torch.zeros_like(timed_out)
        return terminated, timed_out

    def _get_observations(self):
        obs = super()._get_observations()
        if hasattr(self, "handoff") and self.handoff.get("privileged_critic"):
            err, distance, cos, signed_yaw, required_gap, measured_gap, free_yaw, ready = self.geometry_details()
            free_f = torch.as_tensor(free_yaw, device=self.device, dtype=err.dtype).expand(self.num_envs)
            vis = self.visibility
            extra = torch.cat([
                err,
                distance[:, None],
                cos[:, None],
                signed_yaw[:, None],
                (measured_gap - required_gap)[:, None],
                free_f[:, None],
                ready.float()[:, None],
                (self.request_ticks.float() / max(1, self.handoff["request_steps"]))[:, None],
                vis.visible.float()[:, None],
                (vis.mode == VISIBLE).float()[:, None],
                vis.can_act.float()[:, None],
            ], dim=-1)
            obs["critic"] = torch.cat([obs["critic"], extra], dim=-1)
        return obs

    def _get_rewards(self):
        s = self.handoff
        shaping = self.potential() - self.previous_phi
        reward_cfg = self.spec["reward"]
        reward = shaping + self.step_dt * reward_cfg["time_cost_per_s"]
        reward += reward_cfg["action_rate_cost_at_10hz"] * ((self.actions - self.previous_actions) / 2).square().mean(-1)
        reward += torch.where(self.unsafe, reward_cfg["unsafe_collision_or_object_off_table_terminal"], 0.)
        reward += self.reset_time_outs * reward_cfg["timeout_truncation"]
        reward = self.visibility.rewards(self, reward)
        if s.get("shaped_false_request"):
            err, _, _, signed_yaw, required_gap, measured_gap, free_yaw, _ = self.geometry_details()
            miss = self.pose_miss_ratio(err, signed_yaw, required_gap, measured_gap, free_yaw)
            visible = (self.visibility.mode == VISIBLE) & self.visibility.visible
            base_near = s.get("near_false_request_base_cost", 0.5)
            slope = s.get("near_false_request_slope", 1.5)
            shaped_cost = (base_near + slope * (miss - 1.0).clamp_min(0.0)).clamp(max=float(s["false_request_cost"]))
            false_cost = torch.where(visible, shaped_cost, float(s["false_request_cost"]))
        else:
            false_cost = float(s["false_request_cost"])
        reward += self.request * torch.where(self.correct, float(s["correct_bonus"]), -false_cost)
        self.episode_return += reward
        return reward

    def reset_handoff(self, ids):
        for tensor in (self.request_ticks, self.macro_ticks, self.request, self.committed,
                       self.correct, self.ever_positioned):
            tensor[ids] = 0

    def _reset_idx(self, ids):
        if hasattr(self, "request_ticks"):
            if ids is None:
                ids = torch.arange(self.num_envs, device=self.device)
            finished = ids[self.episode_length_buf[ids] > 0]
            visible = self.visibility.mode[finished] == VISIBLE
            values = torch.stack((visible, self.ever_positioned[finished], self.committed[finished],
                                  self.correct[finished], self.success[finished] & self.execute_grasp), 1)
            self.last_handoff[finished] = values.float()
            self.handoff_counts += values.sum(0)
            self.reset_handoff(ids)
        super()._reset_idx(ids)


def handoff_metrics(values):
    visible, positioned, requests, correct, lifts = (int(x) for x in values.tolist())
    metrics = dict(visible_episodes=visible, position_reached=positioned, requests=requests,
                   correct_requests=correct, stable_lifts=lifts)
    if visible:
        metrics.update(position_reached_rate=positioned / visible, correct_handoff_rate=correct / visible)
    if requests:
        metrics["false_request_rate"] = (requests - correct) / requests
    return metrics


def verify_handoff(env):
    """Use the F2 reference pose through the public action interface, then oppose the macro."""
    import numpy as np

    if env.num_envs < 2:
        raise ValueError("Handoff verification needs a positive lane and a premature request lane")
    env.visibility.cfg = dict(env.visibility.cfg, empty_probability=0., offscreen_probability=0.)
    env.fixed_reset_xy = np.array([-.10, .08])
    env.spec["implementation"]["camera_visible_spawn"]["yaw_limits_rad"] = [0., 0.]
    mesh = hasattr(env, "items")
    if mesh:
        if env.num_envs != len(env.items) + 1:
            raise ValueError("Use one lane per library identity plus a premature-request control")
        env.fixed_ids = [i["id"] for i in env.items]
        env.reference_layout = True
    env.reset()
    n = env.num_envs
    device = env.device
    ids = torch.arange(n, device=device)
    # Last lane requests closure immediately while high above the object.
    positive = ids < n - 1
    live = torch.ones_like(positive)
    descend = torch.zeros_like(live)
    peak = torch.zeros(n, device=device)
    result = torch.zeros_like(env.last_handoff)
    for step in range(env.max_episode_length + env.macro_limit + 2):
        tcp = env.tcp_pose()[0] - env.scene.env_origins
        goal, axis, _, _, free_yaw = env.handoff_target()
        goal = goal - env.scene.env_origins
        grasp_z = goal[:, 2].clone()
        goal[:, 2] = torch.maximum(grasp_z + .035, torch.full_like(grasp_z, .85))
        descend |= ~descend & ((goal - tcp).norm(dim=-1) < .005)
        goal[descend, 2] = grasp_z[descend]
        err = goal - tcp
        request = ~positive | (descend & (err[:, :2].norm(dim=-1) < .003) & (err[:, 2].abs() < .0025))
        action = tcp.new_ones(n, 6)
        action[:, :3] = (err / .01).clamp(-1, 1)
        target_yaw = torch.atan2(-axis[:, 0], axis[:, 1])
        target_yaw = torch.remainder(target_yaw + torch.pi / 2, torch.pi) - torch.pi / 2
        if mesh:
            target_yaw = torch.where(free_yaw, 0., target_yaw)
        action[:, 3] = ((target_yaw - env.yaw) / env.spec["action"]["yaw_limit_rad_per_policy_step"]).clamp(-1, 1) if mesh else 0
        action[:, 4] = torch.where(request, -1., 1.)
        action[~positive, :3] = 0
        # Neither opposing motion nor disabling the policy can cancel a latched program.
        action[env.committed, :] = -1
        _, _, term, trunc, _ = env.step(action)
        height = env.object.data.root_link_pose_w.torch[:, 2] - env.scene.env_origins[:, 2] - env.initial_object_z
        peak = torch.where(live, torch.maximum(height, peak), peak)
        ended = live & (term | trunc)
        result[ended] = env.last_handoff[ended]
        live &= ~ended
        if mesh and (step + 1) % 250 == 0:
            print("Reference grasp steps", step + 1, "active", int(live.sum()), "requested",
                  int((env.committed & live).sum()), "stable lifts", int(result[:, 4].sum()), flush=True)
        if not live.any().item():
            break
    report = {"fields": env.count_names, "lanes": result.tolist(), "max_object_lift_m": peak.tolist(),
              "steps": step + 1, "positive_lanes": n - 1}
    if mesh:
        report["positive_ids"] = env.fixed_ids
    report["passed"] = bool((result[positive, 3:] == 1).all() and result[-1, 2] == 1
                            and (result[-1, 3:] == 0).all() and not live.any())
    return report
