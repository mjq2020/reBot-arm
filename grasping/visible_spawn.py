"""Sample reachable tabletop cuboids using the wrist camera at the reset pose."""

from itertools import product

import numpy as np


class VisibleCuboidSampler:
    def __init__(self, optical, intrinsics, image_wh, size, center_z, settings, workspace):
        self.optical = optical
        self.intrinsics = intrinsics
        self.wh = np.asarray(image_wh)
        self.corners = np.array(list(product((-0.5, 0.5), repeat=3))) * size
        self.image_cell = -1
        self.center_z = center_z
        self.settings = settings
        self.low = np.maximum(settings["xy_min_m"], workspace[0][:2])
        self.high = np.minimum(settings["xy_max_m"], workspace[1][:2])
        if (not np.all(self.low < self.high) or not 0 <= settings["edge_probability"] <= 1
                or not 0 < settings["edge_fraction"] < .5
                or not 0 < settings["minimum_margin_px"] < min(self.wh) * settings["edge_fraction"]
                or settings["yaw_limits_rad"][0] > settings["yaw_limits_rad"][1]):
            raise ValueError("Invalid wrist-camera placement bounds or image margins")

    def margins(self, xy, yaw):
        """Left, top, right and bottom pixel clearance of all eight corners."""
        c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
        x, y, z = self.corners.T
        vertices = np.stack((xy[:, :1] + c*x - s*y, xy[:, 1:] + s*x + c*y,
                             np.broadcast_to(z + self.center_z, (len(yaw), len(z)))), axis=-1)
        camera = (vertices - self.optical[:3, 3]) @ self.optical[:3, :3]
        depth = -camera[..., 2]
        k = self.intrinsics
        uv = camera[..., :2] / np.maximum(depth[..., None], 1e-8) * [k[0, 0], -k[1, 1]] + k[:2, 2]
        margins = np.column_stack((uv.min(1), self.wh - 1 - uv.max(1)))
        margins[depth.min(1) <= 0] = -np.inf
        return margins

    def sample(self, count, rng, fixed_xy=None):
        settings = self.settings
        want_edge = rng.random(count) < settings["edge_probability"]
        if fixed_xy is not None:
            want_edge[:] = False
        result = np.empty((count, 3))
        remaining = np.arange(count)
        for _ in range(32):
            n = max(64, 4 * len(remaining))
            xy = rng.uniform(self.low, self.high, (n, 2))
            if fixed_xy is not None:
                if np.any(fixed_xy < self.low) or np.any(fixed_xy > self.high):
                    raise ValueError("Fixed spawn is outside the requested placement area")
                xy[:] = fixed_xy
            yaw = rng.uniform(*settings["yaw_limits_rad"], n)
            margins = self.margins(xy, yaw)
            visible = margins.min(1) >= settings["minimum_margin_px"]
            edge = (margins / np.tile(self.wh, 2)).min(1) <= settings["edge_fraction"]
            pending = []
            for band in (False, True):
                lanes = remaining[want_edge[remaining] == band]
                eligible = visible if fixed_xy is not None else visible & (edge == band)
                picks = np.flatnonzero(eligible)[:len(lanes)]
                result[lanes[:len(picks)]] = np.column_stack((xy[picks], yaw[picks]))
                pending.extend(lanes[len(picks):])
            if not pending:
                return result
            remaining = np.asarray(pending, dtype=int)
        raise ValueError("No fully visible pose in the requested image band within the reachable XY bounds")

    def sample_offscreen(self, rng, margin):
        # Inside the 1.2 x 0.7 m tabletop, clear of the robot base and tabletop edges.
        xy = rng.uniform([-.19, -.28], [.30, .28], (256, 2))
        yaw = rng.uniform(*self.settings["yaw_limits_rad"], len(xy))
        margins = self.margins(xy, yaw)
        # E.g. a right margin larger than the image width puts even the
        # rightmost corner to the left of the image. All corners must be in front.
        outside = (margins > np.tile(self.wh - 1, 2) + margin).any(1)
        indices = np.flatnonzero(outside)
        if not len(indices):
            raise ValueError("No fully offscreen tabletop placement for this camera")
        i = indices[0]
        return (*xy[i], yaw[i])

    def sample_grid(self, rng, settings):
        """Select a feasible image cell first, to avoid favoring dense table projections."""
        n = settings["proposals"]
        xy = rng.uniform(self.low, self.high, (n, 2))
        yaw = rng.uniform(*self.settings["yaw_limits_rad"], n)
        margins = self.margins(xy, yaw)
        valid = np.isfinite(margins).all(1)
        centers = np.zeros_like(xy)
        centers[valid] = (margins[valid, :2] + self.wh - 1 - margins[valid, 2:]) / 2
        valid &= ((centers >= 0) & (centers < self.wh)).all(1)
        partial = margins.min(1) < 0
        eligible = valid & (partial == (rng.random() < settings["partial_probability"]))
        indices = np.flatnonzero(eligible if eligible.any() else valid)
        if not len(indices):
            return None, "no_visible_sample"
        columns, rows = settings["cells_wh"]
        bins = (centers[indices] / self.wh * [columns, rows]).astype(int)
        labels = bins[:, 1] * columns + bins[:, 0]
        cell = rng.choice(np.unique(labels))
        self.image_cell = int(cell)
        i = rng.choice(indices[labels == cell])
        return (*xy[i], yaw[i]), "grid_partial" if partial[i] else "grid_full"

    def sample_stress(self, rng):
        """Keep the original tabletop region as the camera installation moves."""
        want_edge = rng.random() < self.settings["edge_probability"]
        alternative = None
        for _ in range(4):
            xy = rng.uniform(self.low, self.high, (256, 2))
            yaw = rng.uniform(*self.settings["yaw_limits_rad"], len(xy))
            margins = self.margins(xy, yaw)
            visible = margins.min(1) >= self.settings["minimum_margin_px"]
            edge = (margins / np.tile(self.wh, 2)).min(1) <= self.settings["edge_fraction"]
            preferred = np.flatnonzero(visible & (edge == want_edge))
            if len(preferred):
                i = preferred[0]
                return (*xy[i], yaw[i]), "requested_band"
            if alternative is None and visible.any():
                i = np.flatnonzero(visible)[0]
                alternative = (*xy[i], yaw[i])
        return (alternative, "other_band") if alternative is not None else (None, "no_visible_sample")

    @classmethod
    def from_reset_pose(cls, env, lane, center_z):
        from scipy.spatial.transform import Rotation
        from grasping.scene import wrist_camera_mount

        env.sim.forward()
        end = env.robot.data.body_link_pose_w.torch[lane, env.ee_id].detach().clone()
        end[:3] -= env.scene.env_origins[lane]
        end = end.cpu().numpy()
        wrist = np.eye(4)
        wrist[:3, :3] = Rotation.from_quat(end[3:]).as_matrix()
        wrist[:3, 3] = end[:3]
        cfg = env.spec["implementation"]
        return cls(wrist @ wrist_camera_mount(env, lane),
                   env.camera.data.intrinsic_matrices.torch[lane].cpu().numpy().copy(),
                   (env.camera.cfg.width, env.camera.cfg.height), cfg["object_size_xyz_m"], center_z,
                   cfg["camera_visible_spawn"], (cfg["tcp_workspace_min_m"], cfg["tcp_workspace_max_m"]))


class InstalledCameraSpawns:
    """Use each installation's optical frame at that lane's latest reset posture."""

    def __init__(self, env):
        from grasping.scene import wrist_camera_mount

        self.mounts = np.stack([wrist_camera_mount(env, i) for i in range(env.num_envs)])
        self.intrinsics = env.camera.data.intrinsic_matrices.torch.cpu().numpy().copy()
        self.wh = np.array((env.camera.cfg.width, env.camera.cfg.height))
        self.settings = env.spec["implementation"]["camera_visible_spawn"]
        self.samplers = [None] * env.num_envs
        self.image_cells = np.full(env.num_envs, -1)
        self.placement = np.full(env.num_envs, "requested_band", dtype="U18")

    def sample_reset(self, env, ids, center_z, rng, fixed_xy, sizes=None):
        from scipy.spatial.transform import Rotation

        env.sim.forward()
        wrist = env.robot.data.body_link_pose_w.torch[ids, env.ee_id].clone()
        wrist[:, :3] -= env.scene.env_origins[ids]
        wrist = wrist.cpu().numpy()
        rotations = Rotation.from_quat(wrist[:, 3:]).as_matrix()
        cfg = env.spec["implementation"]
        workspace = cfg["tcp_workspace_min_m"], cfg["tcp_workspace_max_m"]
        result = np.empty((len(ids), 3))
        heights = np.broadcast_to(center_z, (len(ids),))
        sizes = np.broadcast_to(cfg["object_size_xyz_m"] if sizes is None else sizes, (len(ids), 3))
        for row, lane in enumerate(ids.tolist()):
            optical = np.eye(4)
            optical[:3, :3] = rotations[row]
            optical[:3, 3] = wrist[row, :3]
            sampler = VisibleCuboidSampler(optical @ self.mounts[lane], self.intrinsics[lane], self.wh,
                                           sizes[row], heights[row], self.settings, workspace)
            self.samplers[lane] = sampler
            stress = cfg.get("transfer_stress")
            grid = cfg.get("image_spawn_grid")
            if fixed_xy is None and grid:
                pose, self.placement[lane] = sampler.sample_grid(rng, grid)
                self.image_cells[lane] = sampler.image_cell
                result[row] = pose if pose is not None else (*sampler.low, 0.)
            elif fixed_xy is None and stress and stress["allow_visible_band_fallback"]:
                pose, self.placement[lane] = sampler.sample_stress(rng)
                # VisibilityControl replaces this slot with a certified offscreen
                # pose or an empty table before publishing any object to PhysX.
                result[row] = pose if pose is not None else (*sampler.low, 0.)
            else:
                result[row] = sampler.sample(1, rng, fixed_xy)[0]
                self.placement[lane] = "requested_band"
        return result

    def margins(self, xy, yaw):
        if len(xy) != len(self.samplers):
            raise ValueError("Installation margins require a pose for every camera in scene order")
        return np.vstack([s.margins(xy[i:i+1], yaw[i:i+1]) for i, s in enumerate(self.samplers)])
