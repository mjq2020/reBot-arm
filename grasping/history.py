"""Chronological RGB observations sampled at policy steps."""

import torch


class CameraTimingTrace:
    """Replay measured capture ages; independently rotate the trace for each episode."""

    def __init__(self, trace, num_envs, device, seed):
        self.ages = torch.tensor(trace["frame_ages_steps"], dtype=torch.long, device=device)
        self.max_latest_age = max(row[-1] for row in trace["frame_ages_steps"])
        self.phase = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.rng = torch.Generator(device=device).manual_seed(seed + 8209)

    def at(self, step, fresh):
        start = torch.randint(len(self.ages), self.phase.shape, device=self.phase.device, generator=self.rng)
        self.phase = torch.where(fresh, start - step, self.phase)
        return self.ages[(self.phase + step) % len(self.ages)]


class RGBHistory:
    def __init__(self, observation, num_envs, height, width, device, max_delay=0):
        self.mode = observation.get("image_history_mode", "sliding")
        frames = observation["image_history_policy_steps"]
        trace = observation.get("rgb_timing_trace")
        if self.mode == "anchor_and_current":
            if frames != 2:
                raise ValueError("anchor_and_current mode requires image_history_policy_steps == 2")
            max_latest = max(row[-1] for row in trace["frame_ages_steps"]) if trace else 0
            capacity = 1 + max(max_delay, max_latest)
            self.buffer = torch.zeros(num_envs, capacity, 3, height, width, dtype=torch.uint8, device=device)
            self.anchor = torch.zeros(num_envs, 3, height, width, dtype=torch.uint8, device=device)
            self.indices = None
            self.cursor = -1
            self.step = None
            self.rows = torch.arange(num_envs, device=device) if (max_delay or trace) else None
            return
        if self.mode != "sliding":
            raise ValueError(f"Unknown image_history_mode: {self.mode!r}")
        ages = observation.get("image_history_offsets", list(reversed(range(frames))))
        if (not ages or len(ages) != frames or ages[-1] != 0
                or any(type(age) is not int for age in ages)
                or any(a <= b for a, b in zip(ages, ages[1:]))):
            raise ValueError("RGB history ages must be distinct descending policy steps ending at zero")
        capacity = ages[0] + 1 + max_delay
        if trace:
            capacity = max(capacity, 1 + max(row[0] for row in trace["frame_ages_steps"]))
        self.buffer = torch.zeros(num_envs, capacity, 3, height, width, dtype=torch.uint8, device=device)
        self.indices = torch.tensor([[(cursor - age) % capacity for age in ages]
                                     for cursor in range(capacity)], device=device)
        self.cursor = -1
        self.step = None
        self.rows = torch.arange(num_envs, device=device) if max_delay or trace else None

    def sample(self, rgb, step, fresh, delay=None, frame_ages=None):
        if self.step != step:
            self.cursor = (self.cursor + 1) % self.buffer.shape[1]
            self.buffer[:, self.cursor] = rgb
            self.step = step
        # New episodes/attempts see only their own first view, even when some
        # rows reset after the terminal observation within the same policy step.
        self.buffer[fresh] = rgb[fresh, None]
        if self.mode == "anchor_and_current":
            self.anchor[fresh] = rgb[fresh]
            if delay is not None:
                index = (self.cursor - delay) % self.buffer.shape[1]
                current = self.buffer[self.rows, index]
            else:
                current = self.buffer[:, self.cursor]
            return torch.cat((self.anchor, current), dim=1)
        if frame_ages is not None:
            indices = (self.cursor - frame_ages) % self.buffer.shape[1]
            return self.buffer[self.rows[:, None], indices].flatten(1, 2)
        if delay is not None:
            indices = (self.indices[self.cursor] - delay[:, None]) % self.buffer.shape[1]
            return self.buffer[self.rows[:, None], indices].flatten(1, 2)
        return self.buffer.index_select(1, self.indices[self.cursor]).flatten(1, 2)
