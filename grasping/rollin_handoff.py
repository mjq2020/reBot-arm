"""Mix independent starts with scripted physical approaches during PPO collection."""

import torch

from grasping.mesh_handoff import MeshPoseHandoffEnv
from grasping.visibility_control import VISIBLE


class RollinHandoffEnv(MeshPoseHandoffEnv):
    groups = ("home", "far", "near", "ready")
    columns = ("visible_episodes", "student_episodes", "student_positioned", "correct_requests")

    def __init__(self, cfg, spec, **kwargs):
        super().__init__(cfg, spec, **kwargs)
        settings = spec["handoff_rollin"]
        self.far = settings["far_distance_m"]
        self.near = settings["near_distance_m"]
        # Stratify by lane. Every rollout contains full-policy episodes/steps;
        # object identity, spawn, visibility and perturbations still vary per reset.
        edges = torch.tensor(settings["lane_fractions"], device=self.device).cumsum(0)
        order = torch.randperm(self.num_envs, device=self.device)
        self.group = torch.bucketize((order + .5) / self.num_envs, edges)
        if not (self.group == 0).any():
            raise ValueError("The training batch must include an independent home lane")
        self.student = torch.ones_like(self.success)
        self.acted = torch.zeros_like(self.student)
        self.positioned = torch.zeros_like(self.student)
        self.rollin_counts = self.actions.new_zeros(len(self.groups), len(self.columns))

    def _get_observations(self):
        obs = super()._get_observations()
        label = obs["handoff_teacher"]
        goal = self.handoff_target()[0]
        distance = (goal - self.tcp_pose()[0]).norm(dim=1)
        visible = label[:, 5] > 0
        self.student |= visible & (((self.group == 1) & (distance <= self.far))
                                   | ((self.group == 2) & (distance <= self.near))
                                   | ((self.group == 3) & (label[:, 6] == 3)))
        obs["student_action"] = self.student[:, None].clone()
        self.prefix_command = label[:, :6].clone()
        self.prefix_command[:, 4] = 1.  # Only the student can initiate the physical macro.
        return obs

    def _pre_physics_step(self, actions):
        self.acted |= self.student
        super()._pre_physics_step(torch.where(self.student[:, None], actions, self.prefix_command))

    def _get_dones(self):
        result = super()._get_dones()
        self.positioned |= self.student & self.visibility.visible & self.geometry()[2]
        self.positioned |= self.correct
        return result

    def _reset_idx(self, ids):
        if ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        if hasattr(self, "rollin_counts"):
            finished = ids[(self.episode_length_buf[ids] > 0) & (self.visibility.mode[ids] == VISIBLE)]
            counts = torch.stack((torch.ones_like(self.acted[finished]), self.acted[finished],
                                  self.positioned[finished], self.correct[finished]), dim=1)
            self.rollin_counts.index_add_(0, self.group[finished], counts.float())
        super()._reset_idx(ids)
        if hasattr(self, "rollin_counts"):
            self.student[ids] = (self.group[ids] == 0) | (self.visibility.mode[ids] != VISIBLE)
            self.acted[ids] = False
            self.positioned[ids] = False
