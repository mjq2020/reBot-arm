"""Chronological RGB observations sampled at policy steps."""

import torch


class RGBHistory:
    def __init__(self, observation, num_envs, height, width, device):
        frames = observation["image_history_policy_steps"]
        ages = observation.get("image_history_offsets", list(reversed(range(frames))))
        if (not ages or len(ages) != frames or ages[-1] != 0
                or any(type(age) is not int for age in ages)
                or any(a <= b for a, b in zip(ages, ages[1:]))):
            raise ValueError("RGB history ages must be distinct descending policy steps ending at zero")
        capacity = ages[0] + 1
        self.buffer = torch.zeros(num_envs, capacity, 3, height, width, dtype=torch.uint8, device=device)
        self.indices = torch.tensor([[(cursor - age) % capacity for age in ages]
                                     for cursor in range(capacity)], device=device)
        self.cursor = -1
        self.step = None

    def sample(self, rgb, step, fresh):
        if self.step != step:
            self.cursor = (self.cursor + 1) % self.buffer.shape[1]
            self.buffer[:, self.cursor] = rgb
            self.step = step
        # New episodes/attempts see only their own first view, even when some
        # rows reset after the terminal observation within the same policy step.
        self.buffer[fresh] = rgb[fresh, None]
        return self.buffer.index_select(1, self.indices[self.cursor]).flatten(1, 2)
