"""10 Hz reCamera target limits and measured free-space actuator response."""
from pathlib import Path
import xml.etree.ElementTree as ET

import torch
from scipy.spatial.transform import Rotation


class ToolFloor:
    """Minimum base-frame height of the deployed tool points along a joint command."""

    def __init__(self, cfg, like):
        urdf = Path(__file__).resolve().parents[1] / "third-party/rebot-armd/assets/reBot-DevArm_gripper.urdf"
        joints = {j.get("name"): j for j in ET.parse(urdf).findall("joint")}
        self.transforms = []
        signs = []
        for name in [*(f"joint{i}" for i in range(1, 7)), "end_joint"]:
            joint = joints[name]
            origin = joint.find("origin")
            xyz = list(map(float, origin.get("xyz").split()))
            rpy = list(map(float, origin.get("rpy").split()))
            transform = torch.eye(4, device=like.device, dtype=like.dtype)
            transform[:3, :3] = like.new_tensor(Rotation.from_euler("xyz", rpy).as_matrix())
            transform[:3, 3] = like.new_tensor(xyz)
            self.transforms.append(transform)
            if name != "end_joint":
                axis = list(map(float, joint.find("axis").get("xyz").split()))
                if axis[:2] != [0., 0.] or abs(axis[2]) != 1:
                    raise ValueError("Expected B601DM revolute axes along local Z")
                signs.append(axis[2])
        self.signs = like.new_tensor(signs)
        self.points = like.new_tensor([[*p, 1.] for p in [[0., 0., 0.], *cfg["tool_points_end_m"]]])
        self.alpha = torch.linspace(0., 1., 5, device=like.device, dtype=like.dtype)[None, :, None]

    def heights(self, q):
        angles = q * self.signs
        c, s = angles.cos(), angles.sin()
        matrices = torch.zeros((*angles.shape, 4, 4), device=q.device, dtype=q.dtype)
        matrices[..., 0, 0] = matrices[..., 1, 1] = c
        matrices[..., 0, 1] = -s
        matrices[..., 1, 0] = s
        matrices[..., 2, 2] = matrices[..., 3, 3] = 1.
        pose = self.transforms[0] @ matrices[..., 0, :, :]
        for i in range(1, 6):
            pose = pose @ self.transforms[i] @ matrices[..., i, :, :]
        pose = pose @ self.transforms[6]
        return (pose[..., 2, :] @ self.points.T).amin(-1)

    def path_min(self, current, target):
        positions = torch.lerp(current[:, None], target[:, None], self.alpha)
        return self.heights(positions).amin(1)


class HardwareServo:
    def __init__(self, env, cfg):
        self.arm = env.arm_ids
        self.left, self.right = env.finger_ids
        self.cfg = cfg
        self.reference = env.actions.new_zeros(env.num_envs, 7)
        self.start = self.reference.clone()
        self.gains = self.reference.new_tensor(cfg["tracking_gains"]).T.contiguous()
        self.history = self.reference[:, None].repeat(1, len(self.gains), 1)
        self.lower = self.reference.new_tensor(cfg["model_joint_min_rad"])
        self.upper = self.reference.new_tensor(cfg["model_joint_max_rad"])
        self.arm_step = cfg["arm_target_speed_rad_s"] * env.step_dt
        self.gap_step = cfg["aperture_target_speed_m_s"] * env.step_dt
        self.floor = ToolFloor(cfg, self.reference)
        self.rejected = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.substeps = env.cfg.decimation
        self.tick = 0

    def joints(self, q):
        return torch.cat((q[:, self.arm], (q[:, self.left]-q[:, self.right]).unsqueeze(1)), dim=1)

    def reset(self, ids, q):
        state = self.joints(q)
        self.reference[ids] = self.start[ids] = state
        self.history[ids] = state[:, None]
        self.rejected[ids] = False

    def command(self, env, desired):
        measured = self.joints(env.robot.data.joint_pos.torch)
        arm = measured[:, :6] + (desired - measured[:, :6]).clamp(-self.arm_step, self.arm_step)
        arm = arm.clamp(self.lower, self.upper)
        gap = measured[:, 6] + (env.opening - measured[:, 6]).clamp(-self.gap_step, self.gap_step)
        command = torch.cat((arm, gap[:, None]), dim=1)
        gate = env.visibility.enabled
        self.rejected.copy_(gate & (self.floor.path_min(measured[:, :6], arm) < self.cfg["floor_base_z_m"]))
        command = torch.where(gate[:, None], command, self.joints(env.visibility.hold_q))
        command = torch.where(self.rejected[:, None], measured, command)
        env.opening.copy_(command[:, 6])
        self.history = self.history.roll(1, dims=1)
        self.history[:, 0] = command
        self.start.copy_(self.reference)
        self.reference += ((self.history - self.reference[:, None]) * self.gains).sum(1)
        # A rejected target halts the episode. Do not continue an earlier pending descent.
        self.start.copy_(torch.where(self.rejected[:, None], measured, self.start))
        self.reference.copy_(torch.where(self.rejected[:, None], measured, self.reference))
        self.tick = 0

    def apply(self, joint_targets):
        self.tick += 1
        # Hardware interpolates targets at 50 Hz; Isaac integrates collisions at 120 Hz.
        ticks = self.cfg["servo_updates_per_policy_step"]
        alpha = ((self.tick*ticks + self.substeps-1) // self.substeps) / ticks
        q = torch.lerp(self.start, self.reference, alpha)
        joint_targets[:, self.arm] = q[:, :6]
        joint_targets[:, self.left] = q[:, 6] / 2
        joint_targets[:, self.right] = -q[:, 6] / 2
