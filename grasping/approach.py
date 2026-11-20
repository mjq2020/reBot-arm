"""Training-only feedback during the approach and first finger closure."""

import numpy as np
import torch

from isaaclab.utils.math import quat_apply, quat_apply_inverse
from grasping.scene import wrist_camera_mount


class ApproachReward:
    def __init__(self, env, cfg):
        self.cfg = cfg
        self.visibility_penalty_scale = 1.0
        self.direction = torch.zeros_like(env.target)
        self.ready_steps = torch.zeros_like(env.target)
        self.last_target = torch.full_like(env.target, -1)
        self.unit_y = torch.zeros(env.num_envs, 3, device=env.device)
        self.unit_y[:, 1] = 1
        dimensions = torch.tensor([obj["size_m"] for obj in env.items], device=env.device)
        long_x = dimensions[:, 0] >= dimensions[:, 1]
        axes = torch.zeros(len(env.items), 3, device=env.device)
        axes[:, 0], axes[:, 1] = long_x.float(), (~long_x).float()
        self.long_axes = axes
        straight = torch.tensor([obj["family"] in ("pen", "bottle", "wood", "carton", "capsule", "cuboid", "ellipsoid")
                                 for obj in env.items], device=env.device)
        self.oriented = straight & (dimensions[:, :2].amax(-1) > 1.6 * dimensions[:, :2].amin(-1))
        self.mount = torch.tensor(np.stack([wrist_camera_mount(env, i) for i in range(env.num_envs)]),
                                  dtype=torch.float32, device=env.device)

    def reset(self, indices):
        self.direction[indices] = 0
        self.ready_steps[indices] = 0
        self.last_target[indices] = -1

    def before_action(self, env):
        cfg = self.cfg
        tcp, wrist = env.tcp_pose()
        reference = env.grasp_reference_world()
        error = reference - tcp
        xy = error[:, :2].norm(dim=-1)
        target_quat = env.object.data.root_link_pose_w.torch[:, 3:]
        jaw_in_object = quat_apply_inverse(target_quat, quat_apply(wrist, self.unit_y))
        projected = (env.vertices[env.target] * jaw_in_object[:, None]).sum(-1)
        width = projected.amax(-1) - projected.amin(-1)
        long_projection = (self.long_axes[env.target] * jaw_in_object).sum(-1).abs()
        angular_ok = ~self.oriented[env.target] | (long_projection < cfg["max_long_axis_projection"])
        self.needs_turn = self.oriented[env.target] & (xy < .05) & (error[:, 2].abs() < .08)
        self.angular_error = long_projection
        forces = env.finger_forces()
        bilateral = (forces > env.contact_threshold).all(-1)
        self.free = ~bilateral & ~env.was_grasped
        self.ready = (self.free & (forces.amax(-1) <= env.contact_threshold) & angular_ok & (width <= cfg["max_close_width_m"])
                      & (xy <= cfg["ready_xy_m"]) & (error[:, 2].abs() <= cfg["ready_z_m"]))
        self.room_to_close = env.opening > width + cfg["aperture_deadband_m"]
        continuing = self.ready & (env.target == self.last_target)
        self.ready_steps = torch.where(continuing, self.ready_steps + 1, self.ready.long())
        self.direction.masked_fill_(~continuing, 0)
        self.last_target.copy_(env.target)
        self.previous_opening = env.opening.clone()
        self.previous_z = tcp[:, 2].clone()
        # USD cameras look down local -Z. Test the grasp point against the sensor
        # rectangle. Finger occlusion inside that rectangle is not marked as exit.
        end_pos = env.robot.data.body_link_pose_w.torch[:, env.ee_id, :3]
        local = quat_apply_inverse(wrist, reference - end_pos) - self.mount[:, :3, 3]
        local = (local[:, None] @ self.mount[:, :3, :3]).squeeze(1)
        depth = -local[:, 2]
        intr = env.camera.data.intrinsic_matrices.torch
        u = intr[:, 0, 0] * local[:, 0] / depth.clamp_min(.001) + intr[:, 0, 2]
        v = -intr[:, 1, 1] * local[:, 1] / depth.clamp_min(.001) + intr[:, 1, 2]
        self.outside = self.free & (xy > cfg["recovery_xy_m"]) & (
            (depth <= .001) | (u < 0) | (u >= env.camera.cfg.width) | (v < 0) | (v >= env.camera.cfg.height))

    def reward(self, env):
        cfg = self.cfg
        change = env.opening - self.previous_opening
        motion = torch.where(change.abs() >= cfg["aperture_deadband_m"], change.sign().long(), 0)
        # Opening to fit a wider part and the first transition to closing are legitimate.
        reversal = self.ready & self.room_to_close & (self.direction < 0) & (motion > 0)
        self.direction = torch.where(self.ready & (motion != 0), motion, self.direction)
        idle = self.ready & self.room_to_close & (self.ready_steps >= cfg["patience_steps"]) & (motion >= 0)
        downward = ((self.previous_z - env.tcp_pose()[0][:, 2]) / .01).clamp(0, 1)
        env.extras["log"].update({
            "Approach/ready_fraction": self.ready.float().mean(),
            "Approach/unneeded_reopen_fraction": reversal.float().mean(),
            "Approach/ready_wait_fraction": idle.float().mean(),
            "Approach/outside_misaligned_fraction": self.outside.float().mean(),
            "Approach/blind_descent_fraction": (self.outside & (downward > .1)).float().mean(),
        })
        return (-cfg["reversal_cost"] * reversal.float() - cfg["ready_wait_cost"] * idle.float()
                - self.visibility_penalty_scale * self.outside.float() * (cfg["outside_cost"] + cfg["blind_descent_cost"] * downward)
                - cfg["misalignment_cost"] * (self.needs_turn & self.free).float() * self.angular_error)
