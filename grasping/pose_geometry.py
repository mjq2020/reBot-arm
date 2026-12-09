"""Wrist camera geometry. OpenCV optical axes, metres and URDF model joint radians."""

from math import atan2, pi

import numpy as np

CV_FROM_GL = np.diag([1.0, -1.0, -1.0, 1.0])


def camera_from_joints(q, end_from_camera_cv):
    from rebot_companion.kinematics import tcp_pose

    return tcp_pose(q).matrix @ end_from_camera_cv


def scaled_intrinsics(k, native_wh, input_wh):
    result = np.array(k, dtype=float, copy=True)
    scale = np.asarray(input_wh) / np.asarray(native_wh)
    result[:2] *= scale[:, None]
    # OpenCV resize aligns pixel centres at half-integer offsets.
    result[:2, 2] += (scale - 1.0) / 2.0
    return result


def project(points_base, pose, k):
    optical = (np.asarray(points_base) - pose[:3, 3]) @ pose[:3, :3]
    uv = optical[..., :2] / optical[..., 2:3] * [k[0, 0], k[1, 1]] + k[:2, 2]
    return uv, optical[..., 2]


def ray_base(uv, pose, k):
    xy = (np.asarray(uv) - k[:2, 2]) / [k[0, 0], k[1, 1]]
    ray = np.concatenate((xy, np.ones((*xy.shape[:-1], 1))), axis=-1)
    return ray @ pose[:3, :3].T


def intersect_plane(uv, z, pose, k):
    ray = ray_base(uv, pose, k)
    depth = (z - pose[2, 3]) / ray[..., 2]
    return pose[:3, 3] + depth[..., None] * ray, depth


def grasp_command(uv, image_angle, depth, width, pose, k, config):
    """Convert a top-surface prediction to the existing vertical TCP convention."""
    surface = pose[:3, 3] + depth * ray_base(uv, pose, k)
    direction_uv = np.asarray(uv) + 12 * np.array([np.cos(image_angle), np.sin(image_angle)])
    tip, _ = intersect_plane(direction_uv, surface[2], pose, k)
    delta = tip - surface
    closing = atan2(delta[1], delta[0])
    # At controller yaw zero fingers close along base Y.
    yaw = (closing % pi) - pi / 2
    tcp = surface + [0, 0, config["tcp_above_top_m"]]
    return dict(
        surface_base_m=surface.tolist(),
        tcp_base_m=tcp.tolist(),
        tool_yaw_rad=yaw,
        closing_axis_rad=closing,
        width_m=width,
        preopen_m=min(config["max_opening_m"], width + config["preopen_margin_m"]),
    )


def sample_view(rng, config, impl, size, mount, k, table_z):
    """Sample a visible tabletop point and encoder posture jointly across image cells."""
    wh = np.array(config["input_wh"])
    grid = np.array(config["cells_wh"])
    cell = rng.integers(grid)
    home = np.array(impl["training_start_joint_positions_rad"])
    span = np.deg2rad(config["home_joint_span_deg"])
    servo = impl["hardware_servo"]
    lower, upper = np.array(servo["model_joint_min_rad"]), np.array(servo["model_joint_max_rad"])
    xy_min, xy_max = np.array(config["target_xy_base_bounds_m"])
    for _ in range(1500):
        q = home + rng.uniform(-1, 1, 6) * span * (0.30 if rng.random() < 0.15 else 1.0)
        if np.any((q < lower) | (q > upper)):
            continue
        pose = camera_from_joints(q, mount)
        end = pose @ np.linalg.inv(mount)
        z_min, z_max = config["observation_end_z_above_table_m"]
        if not z_min < end[2, 3] - table_z < z_max:
            continue
        tool_points = np.asarray(servo["tool_points_end_m"])
        if np.min(tool_points @ end[2, :3] + end[2, 3]) < max(servo["floor_base_z_m"], table_z + 0.02):
            continue
        uv = (cell + rng.uniform(0.045, 0.955, 2)) * wh / grid
        ray = ray_base(uv, pose, k)
        if ray[2] > -0.32:
            continue
        surface, depth = intersect_plane(uv, table_z + size[2], pose, k)
        near, far = config["optical_depth_m"]
        if not (near < depth < far and np.all(surface[:2] >= xy_min) and np.all(surface[:2] <= xy_max)):
            continue
        yaw = rng.uniform(-pi, pi)
        return q, surface, yaw
    raise RuntimeError("No observable tabletop sample in the requested wrist pose and image cell bounds")
