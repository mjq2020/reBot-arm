"""Per-identity TCP targets and closing axes for single-object mesh positioning."""

import numpy as np
import torch
from isaaclab.utils.math import quat_apply

from grasping.household import HouseholdGraspEnv
from grasping.pose_handoff import PoseHandoffEnv


class MeshPoseHandoffEnv(PoseHandoffEnv, HouseholdGraspEnv):
    def __init__(self, cfg, spec, **kwargs):
        super().__init__(cfg, spec, **kwargs)
        labels = [item["handoff_label"] for item in self.items]
        self.surfaces = self.actions.new_tensor([g["surface"] for g in labels])
        self.axes = self.actions.new_tensor([g["axis"] for g in labels])
        self.surface_offsets = self.actions.new_tensor([g.get("surface_to_tcp_m", self.settings["surface_to_tcp_m"])
                                                        for g in labels])
        self.minimum_z = self.actions.new_tensor([g.get("minimum_tcp_above_table_m", self.settings["minimum_tcp_above_table_m"])
                                                 for g in labels])
        self.widths = self.actions.new_tensor([g["width_m"] for g in labels])
        self.lengths = self.actions.new_tensor([g["length_m"] for g in labels])
        self.free_yaw = torch.tensor([not g["yaw_constrained"] for g in labels], device=self.device)
        if (self.widths + 2 * self.handoff["pad_margin_m"] >= self.handoff["open_aperture_m"]).any():
            raise ValueError("The approach aperture must clear every mesh grasp width")

    def _camera_object_layout(self, ids):
        if not getattr(self, "reference_layout", False):
            return super()._camera_object_layout(ids)
        # Reference trials place every identity at the same reachable point.
        # Visibility is still measured from the actual rendered wrist image.
        from grasping.visibility_control import VISIBLE
        selected = [self.id_index[self.fixed_ids[i % len(self.fixed_ids)]] for i in ids.tolist()]
        axes = np.array([self.items[i]["handoff_label"]["axis"] for i in selected])
        angles = np.pi / 2 - np.arctan2(axes[:, 1], axes[:, 0])
        poses = np.column_stack((np.tile(self.fixed_reset_xy, (len(ids), 1)), angles))
        self.visibility.mode[ids] = VISIBLE
        heights = self.spec["scripted_cycle"]["table_top_world_z_m"] + .001 - self.spawn_bottoms[selected]
        return selected, poses, heights

    def _get_observations(self):
        obs = super()._get_observations()
        if getattr(self, "label_actions", False):
            from grasping.handoff_teacher import teacher_labels
            obs["handoff_teacher"] = teacher_labels(self)
        return obs

    def handoff_target(self):
        pose = self.object.data.root_link_pose_w.torch
        goal = pose[:, :3] + quat_apply(pose[:, 3:], self.surfaces[self.target])
        goal[:, 2] += self.surface_offsets[self.target]
        floor = self.spec["scripted_cycle"]["table_top_world_z_m"] + self.minimum_z[self.target]
        goal[:, 2] = torch.maximum(goal[:, 2], self.scene.env_origins[:, 2] + floor)
        return (goal, quat_apply(pose[:, 3:], self.axes[self.target]), self.widths[self.target],
                self.lengths[self.target], self.free_yaw[self.target])
