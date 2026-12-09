"""One RGB exposure and synchronized model-frame joint state -> one base-frame target."""

import argparse
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from grasping.pose_geometry import camera_from_joints, grasp_command
from grasping.pose_network import GraspPoseNet, state_features, decode_cells


def predict(checkpoint, image_bgr, state, calibration=None, threshold=None, device="cpu"):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = saved["config"]
    cal = calibration or saved["calibration"]
    k = np.asarray(cal["K_input"], dtype=float)
    mount = np.asarray(cal["end_from_camera_cv"], dtype=float)
    angles = np.asarray(state["joints_rad"], dtype=float)
    gap = float(state["jaw_m"])
    if (
        angles.shape != (6,)
        or k.shape != (3, 3)
        or mount.shape != (4, 4)
        or not np.isfinite(angles).all()
        or not np.isfinite(mount).all()
        or not np.isfinite(k).all()
        or not 0 <= gap <= 0.10
    ):
        raise ValueError("Invalid capture state or camera calibration")
    wh = tuple(cfg["input_wh"])
    native = cfg["native_wh"]
    h, w = image_bgr.shape[:2]
    if tuple(cal["input_wh"]) != wh or ((w, h) != wh and abs(w / h - native[0] / native[1]) > 0.01):
        raise ValueError("Use the uncropped calibrated wrist frame or its network-size resize")
    rgb = cv2.cvtColor(cv2.resize(image_bgr, wh, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    pose = camera_from_joints(angles, mount)
    net = GraspPoseNet(backbone=cfg.get("backbone", "mobilenet_v2")).to(device).eval()
    net.load_state_dict(saved["model"], strict=True)

    def tensor(values):
        return torch.as_tensor(values, dtype=torch.float32, device=device).unsqueeze(0)

    with torch.inference_mode():
        maps = net(
            torch.from_numpy(rgb.transpose(2, 0, 1)).to(device).unsqueeze(0),
            tensor(state_features(angles, gap, pose)),
        )
        index = maps[:, 0].flatten(1).argmax(1)
        pred = decode_cells(
            maps,
            index,
            tensor(pose),
            tensor([k[0, 0], k[1, 1], k[0, 2], k[1, 2]]),
            tensor(cal["table_z_base_m"]),
        )
    score = float(pred["score"][0])
    threshold = cfg["score_threshold"] if threshold is None else threshold
    if not 0 <= threshold <= 1:
        raise ValueError("Confidence threshold must be in [0,1]")
    result = dict(epoch=saved["epoch"], score=score, threshold=threshold)
    if score < threshold or float(pred["ray_down"][0]) >= -0.05 or float(pred["depth"][0]) <= 0:
        return dict(result, has_target=False)
    uv = pred["uv"][0].cpu().numpy()
    orient = pred["angle"][0].cpu().numpy()
    depth = float(pred["depth"][0])
    command = grasp_command(
        uv, 0.5 * math.atan2(orient[1], orient[0]), depth, float(pred["width"][0]), pose, k, cfg
    )
    return dict(
        result,
        has_target=True,
        pixel_uv=uv.tolist(),
        optical_depth_m=depth,
        surface_height_above_table_m=float(pred["height"][0]),
        **command,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--state", required=True, help="Capture-time joints_rad (six URDF angles) and jaw_m in JSON"
    )
    parser.add_argument(
        "--calibration", help="Override the checkpoint camera transform, intrinsics and table height"
    )
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    image = cv2.imread(args.image)
    if image is None:
        parser.error("Cannot read RGB image")
    prediction = predict(
        args.checkpoint,
        image,
        json.loads(Path(args.state).read_text()),
        json.loads(Path(args.calibration).read_text()) if args.calibration else None,
        args.threshold,
        args.device,
    )
    print(json.dumps(prediction, indent=2, allow_nan=False))
