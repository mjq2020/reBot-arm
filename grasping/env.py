"""Single-object RGB grasping environment, with privileged reward/critic only."""

from collections import deque

import torch
from grasping.history import RGBHistory
from grasping.rewards import attempt_reward, grasp_potential

from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz, quat_mul


class GraspEnv(DirectRLEnv):
    def __init__(self, cfg, spec, **kwargs):
        self.spec = spec
        self.transfer = None
        self.validation_mode = False
        super().__init__(cfg, **kwargs)
        self.robot = self.scene["robot"]
        self.object = self.scene["object"]
        self.camera = self.scene["camera"]
        self.arm_ids, _ = self.robot.find_joints([f"joint{i}" for i in range(1, 7)], preserve_order=True)
        self.finger_ids, _ = self.robot.find_joints(["finger_left", "finger_right"], preserve_order=True)
        self.ee_id = self.robot.find_bodies("end_link")[0][0]
        self.jacobian_id = self.ee_id - int(self.robot.is_fixed_base)
        # The imported arm is anchored by a world joint, but PhysX still exposes
        # six floating-root columns. Joint columns therefore need a separate offset.
        self.jacobian_columns = [i + (0 if self.robot.is_fixed_base else 6) for i in self.arm_ids]
        self.fast_control = spec.get("performance", {}).get("fast_control", False)
        controller_type = DifferentialIKController
        if self.fast_control:
            from grasping.control import AsyncDLSController
            controller_type = AsyncDLSController
            self.arm_ids = torch.tensor(self.arm_ids, device=self.device)
            self.jacobian_columns = torch.tensor(self.jacobian_columns, device=self.device)
        self.workspace_lower = torch.tensor(spec["implementation"]["tcp_workspace_min_m"], device=self.device)
        self.workspace_upper = torch.tensor(spec["implementation"]["tcp_workspace_max_m"], device=self.device)
        self.inside_bounds = torch.tensor([.025, .055, .025], device=self.device)
        self.cube_half_size = torch.tensor(spec["implementation"]["object_size_xyz_m"], device=self.device) / 2
        self.contact_threshold = spec["success"]["minimum_normal_contact_force_per_finger_n"]
        self.cube_basis = torch.eye(3, device=self.device).expand(self.num_envs, 3, 3)
        self.tcp_offset = torch.tensor([-.01, 0., 0.], device=self.device).repeat(self.num_envs, 1)
        self.ik = controller_type(
            DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls",
                                        ik_params={"lambda_val": 0.05}),
            self.num_envs, self.device,
        )
        self.actions = torch.zeros(self.num_envs, 5, device=self.device)
        self.previous_actions = torch.zeros_like(self.actions)
        self.target_pose = torch.zeros(self.num_envs, 7, device=self.device)
        self.yaw = torch.zeros(self.num_envs, device=self.device)
        self.opening = torch.full((self.num_envs,), .044, device=self.device)
        self.joint_targets = self.robot.data.default_joint_pos.torch.clone()
        self.initial_object_z = torch.full((self.num_envs,), .775, device=self.device)
        self.previous_phi = torch.zeros(self.num_envs, device=self.device)
        self.success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.unsafe = torch.zeros_like(self.success)
        self.collision_this_step = torch.zeros_like(self.success)
        self.nonfinger_contacts = [i for i, name in enumerate(self.scene["arm_contact"].body_names)
                                   if not name.startswith("finger_")]
        if self.fast_control:
            self.nonfinger_contacts = torch.tensor(self.nonfinger_contacts, device=self.device)
        self.lost = torch.zeros_like(self.success)
        self.was_grasped = torch.zeros_like(self.success)
        self.hold_samples = max(1, round(spec["success"]["hold_duration_s"] / cfg.sim.dt))
        self.hold_gap_limit = int(spec["success"]["max_continuous_bilateral_contact_gap_s"] / cfg.sim.dt + 1e-8) + 1
        self.hold_valid = torch.zeros(self.num_envs, self.hold_samples, dtype=torch.bool, device=self.device)
        self.hold_relative = torch.zeros(self.num_envs, self.hold_samples, 3, device=self.device)
        self.hold_cursor = 0
        self.samples = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.history = RGBHistory(spec["observation"], self.num_envs, self.camera.cfg.height,
                                  self.camera.cfg.width, self.device)
        self.history_new = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.episode_return = torch.zeros(self.num_envs, device=self.device)
        self.completed = deque(maxlen=1000)
        self.total_episodes = 0
        self.total_successes = 0
        self.max_lift = 0.0
        self.fixed_reset_xy = None
        self.variation = None
        self.shape_completed = {}
        if spec.get("randomization", {}).get("enabled", False):
            from grasping.variation import ObjectVariation
            self.variation = ObjectVariation(self)
            self.shape_completed = {r["shape"]: deque(maxlen=1000) for r in self.variation.records}

    def tcp_pose(self, *, controller=False):
        pose = self.robot.data.body_link_pose_w.torch[:, self.ee_id]
        offset = self.transfer.tcp_offset if controller and self.transfer is not None else self.tcp_offset
        return pose[:, :3] + quat_apply(pose[:, 3:7], offset), pose[:, 3:7]

    def local_object(self):
        pos, quat = self.tcp_pose()
        return quat_apply_inverse(quat, self.object.data.root_link_pose_w.torch[:, :3] - pos)

    def finger_forces(self, history=False):
        field = "normal_force_matrix_w_history" if history else "normal_force_matrix_w"
        forces = []
        for side in ("left_contact", "right_contact"):
            value = getattr(self.scene[side].data, field).torch
            if history:
                forces.append(value.norm(dim=-1).flatten(2).sum(-1))
            else:
                forces.append(value.norm(dim=-1).flatten(1).sum(-1))
        return torch.stack(forces, dim=-1)

    def grasp_geometry(self):
        obj = self.object.data.root_link_pose_w.torch
        tcp, quat = self.tcp_pose()
        relative = quat_apply_inverse(quat, obj[:, :3] - tcp)
        # The cube's actual rotated extent, not its initial half-height.
        basis = self.cube_basis if self.fast_control else torch.eye(3, device=self.device).expand(self.num_envs, 3, 3)
        rotated = quat_apply(obj[:, None, 3:7].expand(-1, 3, -1).reshape(-1, 4), basis.reshape(-1, 3))
        rotated = rotated.reshape(self.num_envs, 3, 3)
        half_z = (self.variation.half_height(rotated) if self.variation is not None
                  else (self.cube_half_size * rotated[:, :, 2].abs()).sum(-1))
        bottom = obj[:, 2] - half_z - self.scene.env_origins[:, 2]
        inside = (relative[:, 0].abs() < .025) & (relative[:, 1].abs() < .055) & (relative[:, 2].abs() < .025)
        force = self.finger_forces()
        grip = inside & (force > self.contact_threshold).all(-1)
        lift = obj[:, 2] - self.scene.env_origins[:, 2] - self.initial_object_z
        return relative, bottom, grip, lift

    def potential(self):
        tcp, _ = self.tcp_pose()
        obj = self.object.data.root_link_pose_w.torch[:, :3]
        _, _, grip, lift = self.grasp_geometry()
        return self.grasp_potential((tcp - obj).norm(dim=-1), grip, lift)

    def grasp_potential(self, distance, grip, lift):
        return grasp_potential(distance, grip, lift, self.spec["reward"]["potential"], self.spec["success"]["lift_height_m"])

    def _pre_physics_step(self, actions):
        self.extras.pop("final_obs", None)
        self.extras["log"] = {}
        self.collision_this_step[:] = False
        self.previous_actions.copy_(self.actions)
        self.actions.copy_(actions.clamp(-1, 1))
        self.previous_phi.copy_(self.potential())
        pos, _ = self.tcp_pose(controller=True)
        action_cfg = self.spec["action"]
        limit = action_cfg["translation_norm_limit_m_per_policy_step"]
        delta = self.actions[:, :3]
        delta = delta / delta.norm(dim=-1, keepdim=True).clamp(min=1.0) * limit
        if self.transfer is not None:
            jitter = self.transfer.settings["cartesian_command_jitter_m"]
            delta = delta + torch.empty_like(delta).uniform_(-jitter, jitter)
            delta = delta / (delta.norm(dim=-1, keepdim=True) / limit).clamp_min(1)
        target_local = pos + delta - self.scene.env_origins
        lower = self.workspace_lower if self.fast_control else torch.tensor(self.spec["implementation"]["tcp_workspace_min_m"], device=self.device)
        upper = self.workspace_upper if self.fast_control else torch.tensor(self.spec["implementation"]["tcp_workspace_max_m"], device=self.device)
        self.target_pose[:, :3] = target_local.clamp(lower, upper) + self.scene.env_origins
        self.yaw += self.actions[:, 3] * action_cfg["yaw_limit_rad_per_policy_step"]
        self.yaw.clamp_(*self.spec["implementation"]["yaw_range_rad"])
        zeros = torch.zeros_like(self.yaw)
        pitch = zeros + torch.pi / 2
        observation_pitch = self.spec["implementation"].get("observation_pitch_rad")
        if observation_pitch is not None:
            # Smoothly straighten on descent. A vertical wrist at the new high
            # observation pose would exceed joint 4's physical limit.
            implementation = self.spec["implementation"]
            vertical_z = implementation.get("pitch_schedule_vertical_below_z_m", .94)
            observation_z = implementation.get("pitch_schedule_observation_z_m", 1.03)
            blend = ((target_local[:, 2] - vertical_z) / (observation_z - vertical_z)).clamp(0, 1)
            pitch += blend * (observation_pitch - torch.pi / 2)
        self.target_pose[:, 3:7] = quat_from_euler_xyz(zeros, pitch, self.yaw)
        opening_des = (self.actions[:, 4] + 1) * .04
        opening_step = action_cfg["max_aperture_speed_m_s"] * self.step_dt
        self.opening += (opening_des - self.opening).clamp(-opening_step, opening_step)
        self.ik.set_command(self.target_pose)

    def _apply_action(self):
        contacts = self.scene["arm_contact"].data
        object_normal = contacts.normal_force_matrix_w.torch.sum(2)
        other_normal = contacts.net_normal_forces_w.torch - object_normal
        collision_threshold = self.spec["implementation"]["unsafe_external_normal_contact_threshold_n"]
        self.collision_this_step |= ((other_normal.norm(dim=-1).amax(-1) > collision_threshold)
                                    | (object_normal[:, self.nonfinger_contacts].norm(dim=-1).amax(-1) > collision_threshold))
        # Record each physics sample (contact history itself is maintained by the sensor).
        relative, bottom, grip, lift = self.grasp_geometry()
        external = self.external_object_contact()
        bounds = self.inside_bounds if self.fast_control else torch.tensor([.025, .055, .025], device=self.device)
        inside = (relative.abs() < bounds).all(-1)
        criteria = self.spec["success"]
        surface = self.spec["scripted_cycle"]["table_top_world_z_m"]
        valid = ((lift >= criteria["lift_height_m"]) & (bottom >= surface + criteria["minimum_bottom_clearance_m"])
                 & (external < .15) & inside)
        self.hold_valid[:, self.hold_cursor] = valid
        self._record_hold(relative, grip)
        self.hold_cursor = (self.hold_cursor + 1) % self.hold_samples
        self.samples += 1
        self.was_grasped |= grip & (lift > .01)
        pos, quat = self.tcp_pose(controller=True)
        jac = self.robot.data.body_link_jacobian_w.torch[:, self.jacobian_id][:, :, self.jacobian_columns].clone()
        offset = quat_apply(quat, self.tcp_offset if self.transfer is None else self.transfer.tcp_offset)
        jac[:, :3] += torch.cross(jac[:, 3:].transpose(1, 2), offset[:, None, :], dim=-1).transpose(1, 2)
        current = self.robot.data.joint_pos.torch[:, self.arm_ids]
        desired = self.ik.compute(pos, quat, jac, current)
        desired = current + (desired - current).clamp(-.05, .05)
        limits = self.robot.data.joint_pos_limits.torch[:, self.arm_ids]
        self.joint_targets[:, self.arm_ids] = desired.clamp(limits[..., 0] + .002, limits[..., 1] - .002)
        self.joint_targets[:, self.finger_ids[0]] = self.opening / 2
        self.joint_targets[:, self.finger_ids[1]] = -self.opening / 2
        self.robot.actuators.target_command.set_position_index(value=self.joint_targets)
        # Incremental Cartesian commands otherwise lose their entire 1 cm step
        # to the arm's static gravitational tracking error.
        gravity = self.robot.data.gravity_compensation_forces.torch[:, -self.robot.num_joints:].clone()
        gravity[:, self.finger_ids] = 0
        self.robot.actuators.target_command.set_effort_index(value=gravity)

    def external_object_contact(self):
        obj_contact = self.scene["object_contact"].data
        return (obj_contact.net_normal_forces_w.torch.sum(1)
                - obj_contact.normal_force_matrix_w.torch.sum((1, 2))).norm(dim=-1)

    def _record_hold(self, relative, grip):
        self.hold_relative[:, self.hold_cursor] = relative

    def _hold_contacts(self):
        return (self.finger_forces(history=True) > self.spec["success"]["minimum_normal_contact_force_per_finger_n"]).all(-1)

    def _get_dones(self):
        relative, bottom, grip, lift = self.grasp_geometry()
        bilateral = self._hold_contacts()
        coverage = bilateral.float().mean(-1)
        long_gap = ((~bilateral).unfold(1, self.hold_gap_limit, 1).all(-1).any(-1)
                    if self.hold_gap_limit <= self.hold_samples else torch.zeros_like(self.success))
        oldest = self.hold_cursor if self.spec["success"].get("pad_contact") else 0
        drift = (self.hold_relative - self.hold_relative[:, oldest, None]).norm(dim=-1).amax(-1)
        local = self.object.data.root_link_pose_w.torch[:, :3] - self.scene.env_origins
        ee_local = self.tcp_pose()[0] - self.scene.env_origins
        arm_vel = self.robot.data.joint_vel.torch[:, self.arm_ids]
        # Geometric floor/table penetration and excessive joint speed are hard failures.
        # Normal fingertip/object contact is intentionally excluded.
        self.unsafe = ((local[:, 2] < .735) | (local[:, 0].abs() > .60) | (local[:, 1].abs() > .35)
                       | (ee_local[:, 2] < .758) | (arm_vel.abs().amax(-1) > 5) | self.collision_this_step)
        self.lost = self.was_grasped & ~grip & (bottom <= .762) & ~self.unsafe
        criteria = self.spec["success"]
        self.success = ((self.samples >= self.hold_samples) & self.hold_valid.all(-1)
                        & (coverage >= criteria["minimum_bilateral_contact_fraction_in_hold_window"])
                        & ~long_gap & (drift <= criteria["max_object_translation_drift_in_tcp_frame_m"])
                        & ~self.unsafe & ~self.lost)
        if criteria.get("pad_contact"):
            self.success &= grip
        timeout = (self.episode_length_buf >= self.max_episode_length) & ~(self.unsafe | self.lost | self.success)
        self.extras["log"].update({
            "Grasp/lift_m": lift.mean(), "Grasp/dual_contact": grip.float().mean(),
            "Grasp/contact_force_n": self.finger_forces().mean(),
            "Grasp/tcp_object_distance_m": relative.norm(dim=-1).mean(),
        })
        if self.validation_mode:
            return torch.zeros_like(self.success), torch.zeros_like(timeout)
        return self.unsafe | self.lost | self.success, timeout

    def _get_rewards(self):
        reward = attempt_reward(self.spec["reward"], self.potential(), self.previous_phi, self.actions,
                                self.previous_actions, self.step_dt, self.reset_terminated, self.reset_time_outs,
                                self.unsafe, self.lost, self.success)
        self.episode_return += reward
        return reward

    def _get_observations(self):
        rgb = self.camera.data.output["rgb"].torch[..., :3].permute(0, 3, 1, 2).contiguous()
        if self.transfer is not None:
            rgb = self.transfer.camera_rgb(rgb)
        stacked_rgb = self.history.sample(rgb, self.common_step_counter, self.history_new)
        self.history_new[:] = False
        tcp, quat = self.tcp_pose(controller=True)
        proprio = torch.cat([
            self.robot.data.joint_pos.torch[:, self.arm_ids],
            self.robot.data.joint_vel.torch[:, self.arm_ids] * .1,
            self.robot.data.joint_pos.torch[:, self.finger_ids],
            tcp - self.scene.env_origins, quat, self.actions,
            (self.episode_length_buf.float() / self.max_episode_length).unsqueeze(-1),
        ], dim=-1)
        obj = self.object.data.root_link_pose_w.torch.clone()
        obj[:, :3] -= self.scene.env_origins
        critic = torch.cat([proprio, obj, self.object.data.root_link_vel_w.torch,
                            self.local_object(), self.finger_forces()], dim=-1)
        return {"policy": proprio.clone(), "rgb": stacked_rgb, "critic": critic.clone()}

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.int32)
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.int32)
        if hasattr(self, "success"):
            finished = env_ids[self.episode_length_buf[env_ids] > 0]
            if len(finished):
                results = self.success[finished].tolist()
                self.completed.extend(results)
                self.total_episodes += len(results)
                self.total_successes += sum(results)
                self.extras.setdefault("log", {})["Episode/success_rate"] = self.success[finished].float().mean()
                self.extras["log"]["Episode/return"] = self.episode_return[finished].mean()
                if self.variation is not None:
                    for i, result in zip(finished.cpu().tolist(), results):
                        self.shape_completed[self.variation.records[i]["shape"]].append(result)
                    for shape, values in self.shape_completed.items():
                        if values:
                            self.extras["log"][f"Shape/{shape}_success_rate"] = sum(values) / len(values)
        super()._reset_idx(env_ids)
        if not hasattr(self, "robot"):
            return
        q = self.robot.data.default_joint_pos.torch[env_ids].clone()
        self.robot.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=env_ids)
        self.robot.actuators.target_command.set_position_index(value=q, env_ids=env_ids)
        self.joint_targets[env_ids] = q
        obj = self.object.data.default_root_pose.torch[env_ids].clone()
        implementation = self.spec["implementation"]
        center = implementation["object_xy_center_m"]
        spread = implementation["object_xy_randomization_half_range_m"]
        obj[:, 0] = center[0] + (torch.rand(len(env_ids), device=self.device) - .5) * 2 * spread
        obj[:, 1] = center[1] + (torch.rand(len(env_ids), device=self.device) - .5) * 2 * spread
        half_z = self.variation.initial_half_z[env_ids] if self.variation is not None else self.cube_half_size[2]
        obj[:, 2] = (.7601 if self.variation is not None else .761) + half_z
        if self.fixed_reset_xy is not None:
            obj[:, :2] = torch.tensor(self.fixed_reset_xy, device=self.device)
        yaw_range = self.spec.get("randomization", {}).get("object_yaw_range_rad", .5)
        angle = (torch.rand(len(env_ids), device=self.device) - .5) * yaw_range
        obj[:, 3:7] = quat_from_euler_xyz(torch.zeros_like(angle), torch.zeros_like(angle), angle)
        obj[:, :3] += self.scene.env_origins[env_ids]
        self.object.write_root_pose_to_sim_index(root_pose=obj, env_ids=env_ids)
        self.object.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros(len(env_ids), 6, device=self.device), env_ids=env_ids)
        self.initial_object_z[env_ids] = .76 + half_z
        if self.variation is not None:
            self.variation.randomize_colors(env_ids)
        self.actions[env_ids] = 0
        self.previous_actions[env_ids] = 0
        self.yaw[env_ids] = 0
        self.opening[env_ids] = .044
        self.success[env_ids] = False
        self.unsafe[env_ids] = False
        self.lost[env_ids] = False
        self.was_grasped[env_ids] = False
        self.hold_valid[env_ids] = False
        self.hold_relative[env_ids] = 0
        self.samples[env_ids] = 0
        self.episode_return[env_ids] = 0
        self.history_new[env_ids] = True
