"""Measure short-range object and TCP rise during the same uninterrupted grip."""

import torch


class FirstLift:
    def __init__(self, settings, num_envs, device):
        self.height = settings["height_m"]
        self.weight = settings["weight"]
        self.peak = torch.zeros(num_envs, device=device)
        self.accounted = torch.zeros_like(self.peak)
        self.contact_start_lift = torch.zeros_like(self.peak)
        self.contact_start_tcp_z = torch.zeros_like(self.peak)
        self.gripping = torch.zeros_like(self.peak, dtype=torch.bool)
        self.had_bilateral = torch.zeros_like(self.gripping)

    def sample(self, grip, lift, tcp_z, unsupported):
        start = grip & ~self.gripping
        self.contact_start_lift = torch.where(start, lift.clamp(0, self.height), self.contact_start_lift)
        self.contact_start_tcp_z = torch.where(start, tcp_z, self.contact_start_tcp_z)
        object_rise = lift.clamp(0, self.height) - self.contact_start_lift
        tcp_rise = tcp_z - self.contact_start_tcp_z
        rise = torch.where(grip & unsupported, torch.minimum(object_rise, tcp_rise), 0.)
        self.peak = torch.maximum(self.peak, rise)
        self.gripping.copy_(grip)

    def reward(self, eligible):
        # Credit each increment once per episode, even after a drop or a regrasp.
        delta = self.peak - self.accounted
        self.accounted.copy_(self.peak)
        return eligible * (self.weight / self.height) * delta

    def reset(self, ids):
        self.gripping[ids] = False
        self.had_bilateral[ids] = False
        self.peak[ids] = 0
        self.accounted[ids] = 0
