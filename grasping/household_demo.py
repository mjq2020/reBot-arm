"""Continuous evaluation of the household RGB policy with physical bin placement."""
import torch
from isaaclab.utils.math import quat_apply
from grasping.demo import DemoCommands
from grasping.household import HouseholdGraspEnv


class HouseholdClearingDemo(DemoCommands, HouseholdGraspEnv):
    def __init__(self, cfg, spec):
        super().__init__(cfg, spec)
        self.validation_mode = True

    def begin_cycle(self, count):
        self.fixed_count = count
        self.reset()
        self.remaining = set(self.active[0].nonzero().flatten().tolist())
        self.initial_objects = sorted(self.remaining)

    @property
    def active_index(self):
        return int(self.target[0])

    def object_position(self, index):
        return self.pool.data.body_link_pose_w.torch[0, index, :3]

    def bounds(self, index):
        pose = self.pool.data.body_link_pose_w.torch[0, index]
        vertices = self.vertices[index]
        world = quat_apply(pose[3:].expand(len(vertices), -1), vertices) + pose[:3]
        return world.amin(0), world.amax(0)

    def confirm_removed(self, index):
        # Only exclude it from future grasp scoring. Keep it visible, dynamic
        # and collidable in the bin through the end of the table.
        self.active[0, index] = False
        self.remaining.remove(index)
