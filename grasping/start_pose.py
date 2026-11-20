"""Change the initial TCP height while preserving wrist orientation and XY."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def set_start_height(impl, table_z):
    height = impl["start_height_above_table_m"]
    if type(height) not in (float, int) or not np.isfinite(height):
        raise ValueError("start_height_above_table_m must be a finite number in metres")
    target_z = table_z + height
    if not impl["tcp_workspace_min_m"][2] <= target_z <= impl["tcp_workspace_max_m"][2]:
        raise ValueError(f"Target TCP z={target_z:g} m is outside the configured workspace")
    robot = ET.parse(Path(__file__).resolve().parents[1] / "assets/tabletop_room/B601_DM.urdf")
    joints = [robot.find(f".//joint[@name='{name}']") for name in
              [*(f"joint{i}" for i in range(1, 7)), "end_joint"]]
    origins = [np.fromstring(j.find("origin").get("xyz"), sep=" ") for j in joints]
    rotations = [Rotation.from_euler("xyz", np.fromstring(j.find("origin").get("rpy"), sep=" ")) for j in joints]
    axes = [np.fromstring(j.find("axis").get("xyz"), sep=" ") for j in joints]

    def forward(angles):
        position = np.array([-.43, .08, .772])
        rotation = Rotation.identity()
        for xyz, orientation, axis, angle in zip(origins, rotations, axes, (*angles, 0.0)):
            position += rotation.apply(xyz)
            rotation = rotation * orientation * Rotation.from_rotvec(axis * angle)
        return position + rotation.apply([-.01, 0, 0]), rotation

    home = impl["training_start_joint_positions_rad"]
    target, wrist = forward(home)
    if abs(target[2] - target_z) < 1e-8:
        return
    target[2] = target_z

    def error(angles):
        pos, rot = forward(angles)
        return np.r_[pos - target, (rot.inv() * wrist).as_rotvec()]

    bounds = [[float(j.find("limit").get(k)) for j in joints[:6]] for k in ("lower", "upper")]
    result = least_squares(error, home, bounds=bounds, gtol=1e-14, ftol=1e-14, xtol=1e-14)
    if np.linalg.norm(result.fun) > 1e-6:
        raise ValueError(f"TCP height {height:g} m cannot preserve XY and wrist orientation within joint limits")
    impl["training_start_joint_positions_rad"] = result.x.tolist()
