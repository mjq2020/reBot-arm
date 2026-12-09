"""Learn when to hold position. Only the reward and diagnostics use rendered target labels."""

import torch


TARGET_RGBA = (37, 213, 83, 255)
VISIBLE, EMPTY, OFFSCREEN = range(3)
MODES = ("visible", "empty", "offscreen")


class VisibilityControl:
    def __init__(self, env, settings, max_delay=1, track_first_lift=False):
        self.cfg = settings
        self.mode = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.visible = torch.zeros_like(self.mode, dtype=torch.bool)
        self.frames = self.visible[:, None].repeat(1, max_delay + 1)
        self.rows = torch.arange(env.num_envs, device=env.device)
        self.cursor = -1
        self.frame_step = None
        self.seen = self.visible.clone()
        self.carrying = self.visible.clone()
        self.can_act = self.visible.clone()
        self.enabled = self.visible.clone()
        self.false_start = self.visible.clone()
        self.missing_visible = self.visible.clone()
        self.hold_q = env.robot.data.joint_pos.torch.clone()
        self.start_tcp = env.tcp_pose()[0].clone()
        self.pre_tcp = self.start_tcp.clone()
        self.pre_q = self.hold_q.clone()
        self.peak_drift = torch.zeros_like(self.mode, dtype=torch.float)
        self.color = torch.tensor(TARGET_RGBA[:3], dtype=torch.uint8, device=env.device)
        self.horizon = round(settings["wait_duration_s"] / env.step_dt)
        # Per-mode totals: episodes, grasps, episodes with a false start, sum of peak TCP drift (m).
        columns = 6 if track_first_lift else 4
        self.totals = torch.zeros((3, columns), device=env.device, dtype=torch.float64)
        self.last_result = self.totals.new_zeros((env.num_envs, columns))

    def place(self, env, ids, poses, rng):
        modes = rng.choice(3, len(ids), p=[1 - self.cfg["empty_probability"] - self.cfg["offscreen_probability"],
                                           self.cfg["empty_probability"], self.cfg["offscreen_probability"]])
        if env.spec["implementation"].get("transfer_stress"):
            missed = (modes == VISIBLE) & (env.visible_spawn.placement[ids.tolist()] == "no_visible_sample")
            self.missing_visible[ids] = torch.as_tensor(missed, device=env.device)
            modes[missed] = OFFSCREEN
        self.mode[ids] = torch.as_tensor(modes, device=env.device)
        for row, lane in enumerate(ids.tolist()):
            if modes[row] == OFFSCREEN:
                poses[row] = env.visible_spawn.samplers[lane].sample_offscreen(rng, self.cfg["offscreen_margin_px"])

    def reset(self, env, ids, q):
        self.seen[ids] = self.carrying[ids] = self.enabled[ids] = self.false_start[ids] = False
        self.hold_q[ids] = q
        self.start_tcp[ids] = env.tcp_pose()[0][ids]
        self.peak_drift[ids] = 0.

    def observe(self, env, fresh, delay):
        mask = env.camera.data.output["semantic_segmentation"].torch[..., :3]
        visible = (mask == self.color).all(-1).sum((1, 2)) >= self.cfg["minimum_visible_pixels"]
        if self.frame_step != env.common_step_counter:
            self.cursor = (self.cursor + 1) % self.frames.shape[1]
            self.frames[:, self.cursor] = visible
            self.frame_step = env.common_step_counter
        self.frames[fresh] = visible[fresh, None]
        self.visible.copy_(self.frames[:, self.cursor] if delay is None else
                           self.frames[self.rows, (self.cursor - delay) % self.frames.shape[1]])

    def commands(self, env, actions):
        # The actuator branch depends exclusively on the policy's output.
        # Latch measured joints once on entry; re-latching each step permits drift.
        enable = actions[:, 5] > self.cfg["enable_threshold"]
        self.pre_tcp.copy_(env.tcp_pose()[0])
        self.pre_q.copy_(env.robot.data.joint_pos.torch)
        stopping = self.enabled & ~enable
        self.hold_q.copy_(torch.where(stopping[:, None], self.pre_q, self.hold_q))
        aperture = self.pre_q[:, env.finger_ids].abs().sum(1).clamp(0., .08)
        env.opening.copy_(torch.where(stopping, aperture, env.opening))
        self.enabled.copy_(enable)
        self.seen |= self.visible
        grip = env.grasp_geometry()[2]
        self.carrying.copy_(grip & (self.carrying | self.visible))
        self.can_act.copy_(self.visible | self.carrying)
        self.false_start |= enable & ~self.can_act
        hold_action = torch.zeros_like(actions[:, :5])
        hold_action[:, 4] = env.opening / .04 - 1.
        return torch.where(enable[:, None], actions[:, :5], hold_action)

    def rewards(self, env, original):
        step_xyz = (env.tcp_pose()[0] - self.pre_tcp).norm(dim=-1)
        dq = env.robot.data.joint_pos.torch - self.pre_q
        scale = env.spec["action"]
        arm = dq[:, env.arm_ids].abs().amax(1) / scale["yaw_limit_rad_per_policy_step"]
        fingers = dq[:, env.finger_ids].abs().sum(1) / (scale["max_aperture_speed_m_s"] * env.step_dt)
        motion = torch.stack((step_xyz / scale["translation_norm_limit_m_per_policy_step"], arm, fingers)).amax(0).clamp_max(1.)
        # No reach/lift potential, timeout penalty or survival bonus for merely waiting.
        blind = -self.cfg["false_enable_cost"] * self.enabled.float() - self.cfg["blind_motion_cost"] * motion
        terminal = env.spec["reward"]
        blind += torch.where(env.unsafe, terminal["unsafe_collision_or_object_off_table_terminal"],
                             torch.where(env.lost, terminal["lost_grasp_before_success_terminal"], 0.))
        blind += (env.reset_time_outs & (self.mode == VISIBLE)) * terminal["timeout_truncation"]
        reward = torch.where(self.can_act, original - self.cfg["visible_wait_cost"] * (~self.enabled), blind)
        drift = (env.tcp_pose()[0] - self.start_tcp).norm(dim=-1)
        self.peak_drift.copy_(torch.maximum(self.peak_drift, drift))
        return reward

    def finish(self, ids, success, stages=()):
        values = torch.stack((torch.ones_like(success[ids]), success[ids], self.false_start[ids],
                              self.peak_drift[ids], *(stage[ids] for stage in stages)), dim=1).double()
        self.totals.index_add_(0, self.mode[ids], values)
        self.last_result[ids] = values

    @staticmethod
    def metrics(totals):
        metrics = {}
        for name, (episodes, grasps, false_starts, drift, *stages) in zip(MODES, totals.tolist()):
            metrics[f"{name}_episodes"] = int(episodes)
            if episodes:
                if name == "visible":
                    metrics["visible_grasp_rate"] = grasps / episodes
                    if stages:
                        contacts, lifts = stages
                        metrics["visible_bilateral_episodes"] = int(contacts)
                        metrics["visible_gripped_lift_1cm_episodes"] = int(lifts)
                        if contacts:
                            metrics["lift_1cm_given_bilateral_rate"] = lifts / contacts
                else:
                    metrics[f"{name}_false_start_rate"] = false_starts / episodes
                    metrics[f"{name}_mean_peak_tcp_drift_mm"] = 1000 * drift / episodes
        return metrics
