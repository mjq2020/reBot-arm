"""Train the single-image grasp detector on atomically published Isaac render shards."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from torch.utils.tensorboard import SummaryWriter
from grasping.pose_imaging import augment_frame
from grasping.pose_geometry import camera_from_joints
from grasping.pose_network import GraspPoseNet, state_features, pose_loss, decode_cells


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


class RenderDataset(Dataset):
    def __init__(self, directory, count, augmented, imaging=None):
        self.directory = directory
        self.augmented = augmented
        self.imaging = imaging
        self.cal = json.loads((directory / "calibration.json").read_text())
        k = np.asarray(self.cal["K_input"])
        self.intrinsics = np.array([k[0, 0], k[1, 1], k[0, 2], k[1, 2]], np.float32)
        mount = np.array(self.cal["end_from_camera_cv"])
        self.records = []
        for shard in sorted(directory.glob("labels-*.jsonl")):
            for line in shard.read_text().splitlines():
                row = json.loads(line)
                pose = camera_from_joints(row["joints_rad"], mount)
                row["pose"] = pose.astype(np.float32)
                row["state"] = state_features(row["joints_rad"], row["jaw_m"], pose)
                self.records.append(row)
                if len(self.records) == count:
                    return
        raise RuntimeError(f"Requested {count} samples, found {len(self.records)} in {directory}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        image = cv2.imread(str(self.directory / row["file"]))
        if image is None or image.shape[:2] != tuple(reversed(self.cal["input_wh"])):
            raise ValueError(f"Invalid image {row['file']}")
        if self.augmented and self.imaging:
            image = augment_frame(
                image, self.imaging, row["pose"], self.intrinsics, self.cal["table_z_base_m"], np.random
            )
        elif self.augmented:
            factors = np.random.uniform(0.89, 1.11, (1, 1, 3)) * np.random.uniform(0.82, 1.18)
            image = np.clip(image * factors.astype(np.float32) + np.random.uniform(-8, 8), 0, 255).astype(
                np.uint8
            )
            if np.random.random() < 0.18:
                image = cv2.GaussianBlur(image, (3, 3), np.random.uniform(0.4, 1.3))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).copy()
        theta = row.get("image_closing_angle_rad", 0.0)
        return dict(
            rgb=image,
            state=row["state"],
            pose=row["pose"],
            intrinsics=self.intrinsics,
            table_z=np.float32(self.cal["table_z_base_m"]),
            visible=row["visible"],
            uv=np.array(row.get("uv", [0, 0]), np.float32),
            depth=np.float32(row.get("depth_m", 0)),
            xyz=np.array(row.get("surface_base_m", [0, 0, 0]), np.float32),
            width=np.float32(row.get("width_m", 0)),
            angle=np.array([np.cos(2 * theta), np.sin(2 * theta)], np.float32),
            yaw_valid=row.get("yaw_valid", True),
            heldout_family=row.get("heldout_family", False),
            yaw=np.float32(row.get("tool_yaw_rad", 0)),
        )


def wait_data(root, split, count):
    directory = root / "data" / split
    lengths = {}
    while True:
        completed = (directory / "complete.json").exists()
        if (directory / "failed.json").exists():
            raise RuntimeError((directory / "failed.json").read_text())
        for p in directory.glob("labels-*.jsonl"):
            if p not in lengths:
                lengths[p] = len(p.read_text().splitlines())
        if sum(lengths.values()) >= count:
            return
        if completed:
            raise RuntimeError(f"{split} finished with fewer than {count} published examples")
        pid_file = root / f"render-{split}.pid"
        if pid_file.exists():
            try:
                os.kill(int(pid_file.read_text()), 0)
            except ProcessLookupError:
                raise RuntimeError(
                    f"{split} renderer exited after publishing {sum(lengths.values())} examples"
                )
        time.sleep(3)


def loader(ds, batch, shuffle, seed):
    return DataLoader(
        ds,
        batch_size=batch,
        shuffle=shuffle,
        num_workers=4,
        pin_memory=True,
        generator=torch.Generator().manual_seed(seed),
    )


def to_device(batch):
    return {k: v.cuda(non_blocking=True) for k, v in batch.items()}


@torch.inference_mode()
def evaluate(net, ds, cfg):
    net.eval()
    samples = []
    for batch in loader(ds, cfg["batch_size"], False, 0):
        b = to_device(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            maps = net(b["rgb"], b["state"])
        index = maps[:, 0].flatten(1).argmax(1)
        pred = decode_cells(maps, index, b["pose"], b["intrinsics"], b["table_z"])
        angle = 0.5 * torch.atan2(pred["angle"][:, 1], pred["angle"][:, 0])
        uv_error = (pred["uv"] - b["uv"]).norm(dim=1)
        xyz_err = pred["xyz"] - b["xyz"]
        # Evaluate the angle in the controller's base frame, including camera tilt.
        xy = (pred["uv"] - b["intrinsics"][:, 2:]) / b["intrinsics"][:, :2]
        xy2 = xy + torch.stack((angle.cos(), angle.sin()), 1) * 12 / b["intrinsics"][:, :2]
        rays = torch.cat((xy2, torch.ones_like(xy2[:, :1])), 1)
        direction = (b["pose"][:, :3, :3] @ rays.unsqueeze(-1)).squeeze(-1)
        height = pred["xyz"][:, 2] - b["pose"][:, 2, 3]
        tip = b["pose"][:, :3, 3] + direction * (height / direction[:, 2].clamp(max=-0.001))[:, None]
        tangent = tip - pred["xyz"]
        yaw = torch.atan2(tangent[:, 1], tangent[:, 0]) - torch.pi / 2
        err_yaw = torch.rad2deg(torch.acos(torch.cos(2 * (yaw - b["yaw"])).clamp(-1, 1)) * 0.5)
        stats = torch.stack(
            (
                b["visible"].float(),
                pred["score"],
                uv_error,
                (pred["depth"] - b["depth"]).abs() * 1000,
                xyz_err.norm(dim=1) * 1000,
                xyz_err[:, :2].norm(dim=1) * 1000,
                xyz_err[:, 2].abs() * 1000,
                err_yaw,
                (pred["width"] - b["width"]).abs() * 1000,
                b["yaw_valid"].float(),
                b["heldout_family"].float(),
            ),
            1,
        )
        samples.extend(stats.cpu().tolist())
    a = np.asarray(samples)
    vis = a[:, 0].astype(bool)
    detect = a[:, 1] >= cfg["score_threshold"]
    v = a[vis]
    result = dict(
        visible=int(vis.sum()),
        empty=int((~vis).sum()),
        recall=float(detect[vis].mean()),
        empty_false_positive_rate=float(detect[~vis].mean()) if (~vis).any() else 0.0,
    )
    for j, name in enumerate(("pixel", "depth_mm", "xyz_mm", "xy_mm", "height_mm", "yaw_deg", "width_mm"), 2):
        values = v[v[:, 9].astype(bool), j] if name == "yaw_deg" else v[:, j]
        if len(values):
            result[name + "_median"] = float(np.median(values))
            result[name + "_p90"] = float(np.percentile(values, 90))
    good = detect[vis] & (v[:, 5] < 5) & (v[:, 6] < 3) & ((v[:, 7] < 10) | (v[:, 9] == 0)) & (v[:, 8] < 5)
    result["pose_within_tolerance_rate"] = float(good.mean())
    if "object_library" in cfg:
        for held, name in ((False, "new_identity"), (True, "new_family")):
            include = v[:, 10].astype(bool) == held
            if not include.any():
                raise ValueError(f"No visible examples for {name}")
            result[name + "/visible"] = int(include.sum())
            result[name + "/xyz_mm_median"] = float(np.median(v[include, 4]))
            result[name + "/xyz_mm_p90"] = float(np.percentile(v[include, 4], 90))
            result[name + "/recall"] = float(detect[vis][include].mean())
            result[name + "/pose_within_tolerance_rate"] = float(good[include].mean())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--data-root", type=Path, help="Shared render run; defaults to outdir")
    parser.add_argument("--base-data-root", type=Path, help="Completed S2 run for an expanded dataset")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    root = Path(args.outdir).resolve()
    data_root = (args.data_root or root).resolve()
    base_root = args.base_data_root.resolve() if args.base_data_root else None
    reuse = cfg.get("reuse_data")
    if bool(reuse) != bool(base_root):
        parser.error("reuse_data and --base-data-root must be supplied together")
    if data_root != root:
        published = json.loads((data_root / "config.json").read_text())
        if any(
            cfg.get(key) != published.get(key)
            for key in (
                "object_library",
                "scene_preset",
                "input_wh",
                "native_wh",
                "train_seed",
                "val_seed",
                "train_samples",
                "val_samples",
                "home_joint_span_deg",
                "lighting",
                "empty_probability",
            )
        ):
            raise ValueError("Configuration does not match shared render run")
    output = root / "train"
    output.mkdir(exist_ok=True, parents=True)
    with (output / "request.json").open("x") as f:
        json.dump(cfg, f, indent=2)
    torch.manual_seed(cfg["train_seed"])
    np.random.seed(cfg["train_seed"])
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = True
    net = (
        GraspPoseNet(pretrained=True, backbone=cfg.get("backbone", "mobilenet_v2"))
        .cuda()
        .to(memory_format=torch.channels_last)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"], weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, cfg["epochs"], eta_min=cfg["learning_rate"] * 0.04
    )
    writer = SummaryWriter(str(output), flush_secs=5)
    best = None
    wait_data(data_root, "val", cfg["val_samples"])
    val = RenderDataset(data_root / "data/val", cfg["val_samples"], False)
    if reuse:
        requested = json.loads((ROOT / reuse["preset"]).read_text())
        if json.loads((base_root / "config.json").read_text()) != requested:
            raise ValueError("The base run differs from the declared reference preset")
        for split in ("train", "val"):
            if (
                json.loads((base_root / "data" / split / "complete.json").read_text())["samples"]
                != reuse[split + "_samples"]
            ):
                raise ValueError(f"Unexpected reference {split} split")
        base_train = RenderDataset(
            base_root / "data/train", reuse["train_samples"], True, cfg.get("rgb_augmentation")
        )
        base_val = RenderDataset(base_root / "data/val", reuse["val_samples"], False)
        base_order = np.random.default_rng(cfg["train_seed"]).permutation(len(base_train)).tolist()
        for field in ("K_input", "end_from_camera_cv", "table_z_base_m"):
            if not np.allclose(val.cal[field], base_train.cal[field], atol=1e-5):
                raise ValueError(f"Camera calibration mismatch at {field}")
    atomic_json(
        output / "data_sources.json", dict(render=str(data_root), reuse=str(base_root) if base_root else None)
    )
    for epoch in range(1, cfg["epochs"] + 1):
        # Predetermined growing prefixes allow learning while the remaining frames render.
        count = min(cfg["train_samples"], cfg["minimum_train_samples"] * epoch)
        wait_data(data_root, "train", count)
        fresh = RenderDataset(data_root / "data/train", count, True, cfg.get("rgb_augmentation"))
        train = fresh
        if reuse:
            base_count = count * len(base_train) // cfg["train_samples"]
            train = ConcatDataset([fresh, Subset(base_train, base_order[:base_count])])
        count = len(train)
        net.train()
        sums = {}
        train_loader = loader(train, cfg["batch_size"], True, cfg["train_seed"] + epoch)
        lr = opt.param_groups[0]["lr"]
        steps_per_epoch = len(train_loader)
        for batch in train_loader:
            b = to_device(batch)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                maps = net(b["rgb"], b["state"])
            loss, parts = pose_loss(maps, b)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite supervised loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            for key, value in dict(total=loss, **parts).items():
                sums[key] = sums.get(key, 0.0) + float(value.detach()) * len(b["rgb"])
        metrics = evaluate(net, val, cfg)
        base_metrics = evaluate(net, base_val, cfg) if reuse else {}
        for key, value in base_metrics.items():
            writer.add_scalar(f"ReferenceS2/{key}", value, epoch)
        losses = {k: v / count for k, v in sums.items()}
        for group, stats in (("Loss", losses), ("Validation", metrics)):
            for k, v in stats.items():
                writer.add_scalar(f"{group}/{k}", v, epoch)
        writer.add_scalar("Dataset/train_examples", count, epoch)
        writer.add_scalar("Optimizer/learning_rate", lr, epoch)
        writer.add_scalar("Optimizer/steps_per_epoch", steps_per_epoch, epoch)
        writer.flush()
        schedule.step()
        record = dict(
            epoch=epoch,
            train_examples=count,
            validation_examples=len(val),
            loss=losses,
            validation=metrics,
            learning_rate=lr,
            steps_per_epoch=steps_per_epoch,
        )
        if reuse:
            record.update(
                reference_s2=base_metrics, reference_samples=len(base_val), new_train_examples=len(fresh)
            )
        score = (
            metrics["pose_within_tolerance_rate"],
            -metrics["empty_false_positive_rate"],
            -metrics["xyz_mm_median"],
        )
        state = dict(
            model=net.state_dict(), config=cfg, calibration=fresh.cal, epoch=epoch, validation=metrics
        )
        for name in ["last", "best"] if best is None or score > best else ["last"]:
            tmp = output / (name + ".tmp")
            torch.save(state, tmp)
            tmp.replace(output / (name + ".pt"))
        best = max(score, best) if best is not None else score
        with (output / "progress.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        atomic_json(output / "progress.json", record)
        print("POSE_TRAIN", json.dumps(record), flush=True)
    atomic_json(output / "complete.json", record)
    writer.close()


if __name__ == "__main__":
    main()
