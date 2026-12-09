"""Appearance-only changes for calibrated single-frame grasp supervision (OpenCV BGR)."""

import cv2
import numpy as np


def augment_frame(image, settings, pose, intrinsics, table_z, rng):
    if rng.random() < settings["identity_probability"]:
        return image
    gain = 2 ** rng.uniform(*settings["exposure_ev"])
    balance = rng.uniform(*settings["white_balance"], 3)
    contrast = rng.uniform(*settings["contrast"])
    gamma = rng.uniform(*settings["gamma"])
    lut = np.arange(256, dtype=np.float32)[:, None] / 255.0
    lut = ((np.maximum(lut, 0) ** gamma - 0.5) * contrast + 0.5) * gain * balance
    image = cv2.LUT(image, np.clip(lut * 255, 0, 255).astype(np.uint8)[:, None, :])
    gray = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    sat = rng.uniform(*settings["saturation"])
    image = cv2.addWeighted(image, sat, gray, 1 - sat, 0)
    if rng.random() < settings["blur_probability"]:
        image = cv2.GaussianBlur(image, (7, 7), rng.uniform(*settings["blur_sigma_px"]))
    if rng.random() < settings["near_blur_probability"]:
        # Smooth distance-dependent blur using the known table as a depth proxy.
        # Identical rule on empty scenes and positives; no object masks or labels.
        h, w = image.shape[:2]
        x, y = np.meshgrid(np.linspace(0, w - 1, 32), np.linspace(0, h - 1, 32))
        fx, fy, cx, cy = intrinsics
        dz = (x - cx) / fx * pose[2, 0] + (y - cy) / fy * pose[2, 1] + pose[2, 2]
        depth = np.where(dz < -0.02, (table_z - pose[2, 3]) / np.minimum(dz, -0.02), 10.0)
        limit = rng.uniform(*settings["near_distance_m"])
        weight = cv2.resize(np.clip((limit - depth) / 0.08, 0, 1).astype(np.float32), (w, h))
        blurred = cv2.GaussianBlur(image, (9, 9), rng.uniform(*settings["near_blur_sigma_px"]))
        image = cv2.blendLinear(image, blurred, 1 - weight, weight)
    if rng.random() < settings["noise_probability"]:
        # Independent per-pixel luminance noise, sampled at 8-bit sensor levels.
        noise = rng.normal(0, rng.uniform(*settings["noise_sd_8bit"]), image.shape[:2]).astype(np.float32)
        image = np.clip(image.astype(np.float32) + noise[..., None], 0, 255).astype(np.uint8)
    if rng.random() < settings["compression_probability"]:
        lo, hi = settings["jpeg_quality"]
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(lo, hi + 1))])
        if not ok:
            raise RuntimeError("JPEG augmentation failed")
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return image
