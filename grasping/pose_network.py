"""Single-frame wrist grasp detector. The robot state belongs to the same capture as the RGB."""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


def state_features(joints, gap, pose):
    return np.r_[np.sin(joints), np.cos(joints), gap / 0.08, pose[:3, 3] / 0.5, pose[:3, 2]].astype(
        np.float32
    )


def conv(inp, out, kernel=3):
    return nn.Sequential(
        nn.Conv2d(inp, out, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(out),
        nn.ReLU(inplace=True),
    )


def yolo26_weights():
    from pathlib import Path
    import hashlib
    from tempfile import TemporaryDirectory

    cache = Path(torch.hub.get_dir()) / "checkpoints"
    cache.mkdir(exist_ok=True, parents=True)
    digest = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
    path = cache / "yolo26n-9b09cc8b.pt"
    if not path.exists():
        url = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt"
        with TemporaryDirectory(dir=cache) as directory:
            tmp = Path(directory) / path.name
            torch.hub.download_url_to_file(url, str(tmp), hash_prefix=digest)
            tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"YOLO26n checkpoint checksum differs from the official release at {path}")
    return path


class GraspPoseNet(nn.Module):
    stride = 4

    def __init__(self, pretrained=False, backbone="mobilenet_v2"):
        super().__init__()
        if backbone == "mobilenet_v2":
            encoder = mobilenet_v2(
                weights=MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
            ).features
            self.stages = nn.ModuleList([encoder[:4], encoder[4:7], encoder[7:14], encoder[14:18]])
            widths = (24, 32, 96, 320)
            mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        elif backbone == "yolo26n":
            from ultralytics.nn.tasks import DetectionModel, load_checkpoint

            if pretrained:
                encoder = load_checkpoint(str(yolo26_weights()))[0].model
            else:
                encoder = DetectionModel("yolo26n.yaml", verbose=False).model
            self.stages = nn.ModuleList([encoder[:3], encoder[3:5], encoder[5:7], encoder[7:11]])
            self.stages.requires_grad_(True)
            widths = (64, 128, 128, 256)
            mean, std = [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
        else:
            raise ValueError(f"Unknown grasp backbone {backbone}")
        channels = 48
        self.projections = nn.ModuleList([conv(c, channels, 1) for c in widths])
        self.decoder = nn.ModuleList([conv(channels, channels) for _ in range(3)])
        self.state = nn.Sequential(nn.Linear(19, 64), nn.ReLU(), nn.Linear(64, channels))
        self.head = nn.Sequential(conv(channels, 32), nn.Conv2d(32, 7, 1))
        nn.init.constant_(self.head[-1].bias[0], -3.5)
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, rgb, state):
        x = (rgb.float() / 255.0 - self.mean) / self.std
        levels = []
        for stage, projection in zip(self.stages, self.projections):
            x = stage(x)
            levels.append(projection(x))
        x = levels[-1] + self.state(state)[:, :, None, None]
        for block, skip in zip(self.decoder, reversed(levels[:-1])):
            x = block(F.interpolate(x, size=skip.shape[-2:], mode="nearest") + skip)
        # score, subcell offsets XY, cos/sin(2*closing angle), width, surface height.
        return self.head(x)


def read_cell(maps, flat_index):
    index = flat_index[:, None, None].expand(-1, maps.shape[1], 1)
    return maps.flatten(2).gather(2, index).squeeze(2)


def decode_cells(maps, index, pose, intrinsics, table_z):
    m = read_cell(maps.float(), index)
    cell = torch.stack((index % maps.shape[-1], index // maps.shape[-1]), dim=1)
    uv = (cell + m[:, 1:3].sigmoid()) * GraspPoseNet.stride
    height = 0.10 * m[:, 6].sigmoid()
    width = 0.085 * m[:, 5].sigmoid()
    ray_xy = (uv - intrinsics[:, 2:4]) / intrinsics[:, :2]
    ray = torch.cat((ray_xy, torch.ones_like(ray_xy[:, :1])), dim=1)
    ray_base = (pose[:, :3, :3] @ ray.unsqueeze(-1)).squeeze(-1)
    # The table fixes the metric reference; the network learns the surface height
    # which disambiguates the depth of an object protruding above that plane.
    dz = ray_base[:, 2]
    denom = torch.where(dz.abs() < 0.05, torch.where(dz < 0, -0.05, 0.05), dz)
    depth = (table_z + height - pose[:, 2, 3]) / denom
    xyz = pose[:, :3, 3] + ray_base * depth[:, None]
    return dict(
        uv=uv,
        height=height,
        width=width,
        depth=depth,
        xyz=xyz,
        angle=m[:, 3:5],
        score=m[:, 0].sigmoid(),
        ray_down=dz,
    )


def pose_loss(maps, b):
    maps = maps.float()
    n, _, h, w = maps.shape
    mask = b["visible"].float()
    npositive = mask.sum().clamp_min(1)
    target_grid = b["uv"] / GraspPoseNet.stride
    cell = target_grid.floor().long()
    index = (cell[:, 1] * w + cell[:, 0]).clamp(0, h * w - 1)
    yy = torch.arange(h, device=maps.device)[None, :, None]
    xx = torch.arange(w, device=maps.device)[None, None, :]
    distance2 = (xx - cell[:, 0, None, None]).square() + (yy - cell[:, 1, None, None]).square()
    gaussian = (-distance2 / 8).exp() * mask[:, None, None]
    positive = (distance2 == 0) & b["visible"][:, None, None]
    logit = maps[:, 0]
    p = logit.sigmoid()
    foreground = F.softplus(-logit) * (1 - p).square()
    background = F.softplus(logit) * p.square() * (1 - gaussian).pow(4)
    heat = torch.where(positive, foreground, background).sum() / npositive
    pred = decode_cells(maps, index, b["pose"], b["intrinsics"], b["table_z"])

    def reg(error, active=mask):
        loss = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none")
        return (loss.reshape(n, -1).mean(1) * active).sum() / active.sum().clamp_min(1)

    offset = reg((pred["uv"] - b["uv"]) / 2)
    orient = reg((pred["angle"] - b["angle"]) * 2, mask * b.get("yaw_valid", 1))
    width = reg((pred["width"] - b["width"]) / 0.005)
    depth = reg((pred["depth"] - b["depth"]) / 0.008)
    return heat + offset + orient + width + depth, dict(
        heat=heat, offset=offset, orientation=orient, width=width, depth=depth
    )
