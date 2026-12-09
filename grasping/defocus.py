"""Training-image defocus from optical-axis depth at the policy resolution."""
import math

import torch
from torch.nn import functional as F


class NearFocusBlur:
    def __init__(self, settings, num_envs, device, seed):
        self.settings = settings
        sigma = settings["sigma_px"]
        self.radius = math.ceil(3 * sigma)
        offsets = torch.arange(-self.radius, self.radius + 1, device=device, dtype=torch.float32)
        weights = torch.exp(-0.5 * (offsets / sigma).square())
        weights /= weights.sum()
        self.kernel = torch.outer(weights, weights).expand(3, 1, -1, -1).contiguous()
        self.enabled = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.generator = torch.Generator(device=device).manual_seed(seed + 7319)

    def apply(self, rgb, depth, fresh):
        # One lens condition per episode. Each captured frame is transformed only
        # before it enters the history; previously captured frames keep their pixels.
        sample = torch.rand(self.enabled.shape, device=rgb.device, generator=self.generator)
        self.enabled = torch.where(fresh, sample < self.settings["episode_probability"], self.enabled)
        depth = depth.reshape(depth.shape[0], 1, *depth.shape[1:3])
        if depth.shape[-2:] != rgb.shape[-2:]:
            depth = F.interpolate(depth, size=rgb.shape[-2:], mode="nearest-exact")
        near = self.settings["full_blur_distance_m"]
        far = self.settings["clear_distance_m"]
        blend = ((far - depth) / (far - near)).clamp(0, 1)
        valid = self.enabled[:, None, None, None] & (depth > 0) & torch.isfinite(depth)
        blend = torch.where(valid, blend, 0.)
        pixels = rgb.float()
        padded = F.pad(pixels, [self.radius] * 4, mode="replicate")
        blurred = F.conv2d(padded, self.kernel, groups=3)
        return torch.lerp(pixels, blurred, blend).round_().clamp_(0, 255).to(torch.uint8)
