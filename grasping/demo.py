"""Evaluation-only multi-object scene and fixed physical transfer controller.

The actor receives the original RGB/proprioception inputs. Object poses select
the success detector only; they never select or modify policy actions.
"""

import torch

from grasping.env import GraspEnv


def add_demo_objects(cfg, count):
    paths = ["{ENV_REGEX_NS}/Object"]
    for index in range(1, count):
        path = f"{{ENV_REGEX_NS}}/Object_{index}"
        paths.append(path)
        setattr(cfg.scene, f"object_{index}", cfg.scene.object.replace(prim_path=path))
        setattr(cfg.scene, f"object_contact_{index}", cfg.scene.object_contact.replace(prim_path=path))
    for name in ("left_contact", "right_contact", "arm_contact"):
        getattr(cfg.scene, name).filter_prim_paths_expr = paths
    add_receiver(cfg)


def add_receiver(cfg):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg

    # Physical open-top receiver outside the table; its walls contain release
    # bounce without hiding, teleporting or attaching any of the cubes.
    receiver = [
        ("floor", (-.85, -.12, .115), (.44, .44, .03)),
        ("front", (-.63, -.12, .38), (.02, .46, .50)),
        ("back", (-1.07, -.12, .38), (.02, .46, .50)),
        ("left", (-.85, -.34, .38), (.44, .02, .50)),
        ("right", (-.85, .10, .38), (.44, .02, .50)),
    ]
    for name, position, size in receiver:
        setattr(cfg.scene, f"receiver_{name}", AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Receiver/" + name,
            spawn=sim_utils.CuboidCfg(size=size,
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.12, .25, .32)),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=.9, dynamic_friction=.75)),
            init_state=AssetBaseCfg.InitialStateCfg(pos=position)))


class DemoCommands:
    def object_max_x(self, index):
        return self.bounds(index)[1][0]

    def in_receiver(self, index):
        low, high = self.bounds(index)
        # Interior of the receiver plus 2 mm for solver tolerances; allow stacking.
        return bool(low[0] >= -1.062 and high[0] <= -.638 and
                    low[1] >= -.332 and high[1] <= .092 and
                    low[2] >= .125 and high[2] < .63)

    def reset_policy_history(self):
        """Begin another policy attempt without resetting robot or object poses."""
        self.episode_length_buf.zero_()
        self.actions.zero_()
        self.previous_actions.zero_()
        self.yaw.zero_()
        self.opening[:] = self.robot.data.joint_pos.torch[:, self.finger_ids[0]] * 2
        self.success.zero_()
        self.unsafe.zero_()
        self.lost.zero_()
        self.was_grasped.zero_()
        self.collision_this_step.zero_()
        self.hold_valid.zero_()
        self.hold_relative.zero_()
        self.samples.zero_()
        self.episode_return.zero_()
        self.history_new[:] = True
        if getattr(self, "approach", None) is not None:
            self.approach.reset(slice(None))

    def set_joint_command(self, q):
        self.robot.actuators.target_command.set_position_index(value=q)
        gravity = self.robot.data.gravity_compensation_forces.torch[:, -self.robot.num_joints:].clone()
        gravity[:, self.finger_ids] = 0
        self.robot.actuators.target_command.set_effort_index(value=gravity)


class ClearingDemoEnv(DemoCommands, GraspEnv):
    def __init__(self, cfg, spec, count):
        self.demo_ready = False
        super().__init__(cfg, spec)
        self.objects = [self.scene["object" if i == 0 else f"object_{i}"] for i in range(count)]
        self.object_contacts = [self.scene["object_contact" if i == 0 else f"object_contact_{i}"]
                                for i in range(count)]
        self.active_index = 0
        self.remaining = set(range(count))
        self.validation_mode = True  # Preserve all objects after a successful lift.
        self.demo_ready = True

    def finger_forces(self, history=False):
        if not self.demo_ready:
            return super().finger_forces(history)
        field = "normal_force_matrix_w_history" if history else "normal_force_matrix_w"
        values = []
        for name in ("left_contact", "right_contact"):
            force = getattr(self.scene[name].data, field).torch
            force = force[..., self.active_index:self.active_index + 1, :]
            values.append(force.norm(dim=-1).flatten(2 if history else 1).sum(-1))
        return torch.stack(values, -1)

    def _pre_physics_step(self, actions):
        if self.demo_ready and self.remaining:
            tcp = self.tcp_pose()[0]
            index = min(self.remaining, key=lambda i: float(
                (self.objects[i].data.root_link_pose_w.torch[:, :3] - tcp).norm()))
            if index != self.active_index:
                self.hold_valid.zero_()
                self.hold_relative.zero_()
                self.samples.zero_()
                self.was_grasped.zero_()
            self.active_index = index
            self.object = self.objects[index]
            self.scene.sensors["object_contact"] = self.object_contacts[index]
        super()._pre_physics_step(actions)

    def begin_cycle(self, layout):
        self.remaining = set(range(len(self.objects)))
        self.active_index = 0
        self.object = self.objects[0]
        self.scene.sensors["object_contact"] = self.object_contacts[0]
        self.reset()
        if layout is None:
            return  # The training reset sampled the pose, color and camera-relative placement.
        for i, obj in enumerate(self.objects):
            pose = obj.data.default_root_pose.torch.clone()
            pose[:, :3] = torch.tensor([*layout[i], .776], device=self.device)
            obj.write_root_pose_to_sim_index(root_pose=pose)
            obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=self.device))

    def object_position(self, index):
        return self.objects[index].data.root_link_pose_w.torch[0, :3]

    def bounds(self, index):
        from isaaclab.utils.math import quat_apply
        pose = self.objects[index].data.root_link_pose_w.torch[0]
        axes = quat_apply(pose[3:].expand(3, -1), self.cube_basis[0])
        half = (axes.abs() * self.cube_half_size[:, None]).sum(0)
        return pose[:3] - half, pose[:3] + half

    def confirm_removed(self, index):
        self.remaining.remove(index)
