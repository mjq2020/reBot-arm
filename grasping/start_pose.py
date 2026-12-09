"""Change the initial TCP height while preserving wrist orientation and XY."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def _urdf_kinematics():
    robot = ET.parse(Path(__file__).resolve().parents[1] / "assets/tabletop_room/B601_DM.urdf")
    joints = [robot.find(f".//joint[@name='{name}']") for name in
              [*(f"joint{i}" for i in range(1, 7)), "end_joint"]]
    origins = [np.fromstring(j.find("origin").get("xyz"), sep=" ") for j in joints]
    rotations = [Rotation.from_euler("xyz", np.fromstring(j.find("origin").get("rpy"), sep=" ")) for j in joints]
    axes = [np.fromstring(j.find("axis").get("xyz"), sep=" ") for j in joints]
    bounds = [[float(j.find("limit").get(k)) for j in joints[:6]] for k in ("lower", "upper")]

    def forward(angles):
        position = np.array([-.43, .08, .772])
        rotation = Rotation.identity()
        for xyz, orientation, axis, angle in zip(origins, rotations, axes, (*angles, 0.0)):
            position += rotation.apply(xyz)
            rotation = rotation * orientation * Rotation.from_rotvec(axis * angle)
        return position + rotation.apply([-.01, 0, 0]), rotation

    return forward, bounds


def set_start_height(impl, table_z):
    height = impl["start_height_above_table_m"]
    if type(height) not in (float, int) or not np.isfinite(height):
        raise ValueError("start_height_above_table_m must be a finite number in metres")
    target_z = table_z + height
    if not impl["tcp_workspace_min_m"][2] <= target_z <= impl["tcp_workspace_max_m"][2]:
        raise ValueError(f"Target TCP z={target_z:g} m is outside the configured workspace")
    forward, bounds = _urdf_kinematics()

    home = impl["training_start_joint_positions_rad"]
    target, wrist = forward(home)
    if abs(target[2] - target_z) < 1e-8:
        return
    target[2] = target_z

    def error(angles):
        pos, rot = forward(angles)
        return np.r_[pos - target, (rot.inv() * wrist).as_rotvec()]

    result = least_squares(error, home, bounds=bounds, gtol=1e-14, ftol=1e-14, xtol=1e-14)
    if np.linalg.norm(result.fun) > 1e-6:
        raise ValueError(f"TCP height {height:g} m cannot preserve XY and wrist orientation within joint limits")
    impl["training_start_joint_positions_rad"] = result.x.tolist()


def build_observation_pose_bank(impl, table_z, settings, seed=0):
    """Pre-solve a bank of valid randomized 6-DoF observation joint configs via URDF IK."""
    forward, bounds = _urdf_kinematics()
    servo = impl.get("hardware_servo")
    if servo is not None:
        lower = np.maximum(bounds[0], np.asarray(servo["model_joint_min_rad"], dtype=np.float64) + 0.02)
        upper = np.minimum(bounds[1], np.asarray(servo["model_joint_max_rad"], dtype=np.float64) - 0.02)
        bounds = [lower.tolist(), upper.tolist()]
    home = np.asarray(impl["training_start_joint_positions_rad"], dtype=np.float64)
    home_tcp, _ = forward(home)
    ws_min = np.asarray(impl["tcp_workspace_min_m"], dtype=np.float64)
    ws_max = np.asarray(impl["tcp_workspace_max_m"], dtype=np.float64)
    xy_min = np.maximum(home_tcp[:2] + np.asarray(settings["xy_offset_min_m"], dtype=np.float64), ws_min[:2] + 0.005)
    xy_max = np.minimum(home_tcp[:2] + np.asarray(settings["xy_offset_max_m"], dtype=np.float64), ws_max[:2] - 0.005)
    z_low = max(table_z + float(settings["height_above_table_range_m"][0]), ws_min[2] + 0.005)
    z_high = min(table_z + float(settings["height_above_table_range_m"][1]), ws_max[2])
    yaw_low, yaw_high = (float(v) for v in settings["yaw_range_rad"])
    obs_pitch = impl.get("observation_pitch_rad")
    vert_z = float(impl.get("pitch_schedule_vertical_below_z_m", 0.94))
    obs_z = float(impl.get("pitch_schedule_observation_z_m", 1.03))
    count = int(settings.get("bank_size", 128))
    rng = np.random.default_rng(int(seed) + 17389)
    poses = []
    attempts = 0
    max_attempts = max(count * 8, 64)
    while len(poses) < count and attempts < max_attempts:
        attempts += 1
        target = np.array([rng.uniform(xy_min[0], xy_max[0]),
                           rng.uniform(xy_min[1], xy_max[1]),
                           rng.uniform(z_low, z_high)], dtype=np.float64)
        yaw = rng.uniform(yaw_low, yaw_high)
        pitch = np.pi / 2
        if obs_pitch is not None:
            blend = np.clip((target[2] - vert_z) / (obs_z - vert_z), 0.0, 1.0)
            pitch += blend * (float(obs_pitch) - np.pi / 2)
        wrist = Rotation.from_euler("ZYX", [yaw, pitch, 0.0])

        def error(angles):
            pos, rot = forward(angles)
            return np.r_[pos - target, (rot.inv() * wrist).as_rotvec()]

        guess = home.copy()
        guess[5] = np.clip(guess[5] + yaw, bounds[0][5], bounds[1][5])
        result = least_squares(error, guess, bounds=bounds, gtol=1e-9, ftol=1e-9, xtol=1e-9, max_nfev=60)
        if np.linalg.norm(result.fun) < 1e-4:
            poses.append(result.x.astype(np.float32))
    if len(poses) < max(1, count // 2):
        raise ValueError(f"Only solved {len(poses)}/{count} randomized observation poses within joint limits")
    return np.stack(poses, axis=0)
