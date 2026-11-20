"""Bounded approach rewards for physical table-clearing attempts."""
import torch


class PregraspReward:
    def __init__(self, settings, active):
        self.settings = settings
        self.best_distance = torch.full_like(active, settings["progress_range_m"], dtype=torch.float)
        self.paid = torch.zeros_like(active)
        self.reached_this_attempt = torch.zeros_like(active[:, 0])

    def reset_table(self, ids):
        self.best_distance[ids] = self.settings["progress_range_m"]
        self.paid[ids] = False
        self.reached_this_attempt[ids] = False

    def step(self, rows, target, distance_before, distance_after, offset_now, opening, free, eligible):
        cfg = self.settings
        # Both distances use the reference at the start of the action. Object motion
        # or choosing a closer reference cannot pay for motion the wrist did not make.
        old_best = self.best_distance[rows, target]
        start = torch.minimum(old_best, distance_before)
        improvement = (start - distance_after).clamp_min(0.)
        self.best_distance[rows, target] = torch.where(eligible, start - improvement, old_best)
        progress = torch.where(eligible, improvement, 0.) * (cfg["progress_bonus_max"] / cfg["progress_range_m"])

        height = offset_now[:, 2]
        reached = (eligible & free & (opening >= cfg["min_opening_m"])
                   & (offset_now[:, :2].norm(dim=-1) <= cfg["xy_tolerance_m"])
                   & (height >= cfg["height_min_m"]) & (height <= cfg["height_max_m"]))
        first = reached & ~self.paid[rows, target]
        self.paid[rows, target] |= reached
        self.reached_this_attempt |= reached
        return cfg["milestone_bonus"] * first, progress
