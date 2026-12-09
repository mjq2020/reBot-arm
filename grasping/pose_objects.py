"""Metric top-down grasp candidates from the same visible triangles used by RTX."""

from pathlib import Path
import json

import numpy as np
from scipy.spatial import ConvexHull


def split_assets(config, split):
    items = json.loads(Path(config["library"]).read_text())["objects"]
    held = set(config["heldout_families"])
    if split == "train":
        selected = [
            s
            for s in items
            if s["split"] == "train"
            and s["family"] not in held
            and s["family"] not in config["excluded_families"]
        ]
    else:
        by_id = {s["id"]: s for s in items}
        selected = [by_id[name] for name in config["validation_ids"]]
        if any(s["split"] != "holdout" and s["family"] not in held for s in selected):
            raise ValueError("Validation includes a training identity")
    if len({s["id"] for s in selected}) != len(selected):
        raise ValueError("Repeated geometry in split")
    # Each rendering group sees a mixture of household and procedural meshes.
    perm = np.random.default_rng(config["ordering_seed"]).permutation(len(selected))
    return [selected[i] for i in perm]


def visible_triangles(prim):
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache()
    inverse = cache.GetLocalToWorldTransform(prim).GetInverse()
    result = []
    for child in Usd.PrimRange(prim):
        if not child.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(child)
        if mesh.ComputeVisibility() == "invisible" or mesh.ComputePurpose() in ("guide", "proxy"):
            continue
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        transform = np.asarray(cache.GetLocalToWorldTransform(child) * inverse)
        points = points @ transform[:3, :3] + transform[3, :3]
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        if not np.all(counts == 3):
            raise ValueError(f"Expected triangulated grasp asset at {child.GetPath()}")
        result.append(points[indices.reshape(-1, 3)])
    if not result:
        raise ValueError(f"No visible meshes on {prim.GetPath()}")
    return np.concatenate(result)


def ray_hits(triangles, axis, point):
    """Coordinates of intersections along an axis-parallel line."""
    other = [i for i in range(3) if i != axis]
    a, b, c = triangles.transpose(1, 0, 2)
    i, j = other
    u, v = b - a, c - a
    dx, dy = point[i] - a[:, i], point[j] - a[:, j]
    det = u[:, i] * v[:, j] - u[:, j] * v[:, i]
    valid = np.abs(det) > 1e-12
    den = np.where(valid, det, 1)
    t = (dx * v[:, j] - dy * v[:, i]) / den
    s = (u[:, i] * dy - u[:, j] * dx) / den
    ok = valid & (t >= -1e-7) & (s >= -1e-7) & (s + t <= 1 + 1e-7)
    return (a[:, axis] + t * u[:, axis] + s * v[:, axis])[ok]


def grasp_geometry(triangles, item, max_width):
    pts = np.unique(triangles.reshape(-1, 3), axis=0)
    lo, hi = pts.min(0), pts.max(0)
    span = hi - lo
    if "grasp_local" in item:
        g = item["grasp_local"]
        scale = span.max() / max(item["size_m"])
        surface = np.asarray(g["surface"]) * scale
        width = g["width"] * scale
        if not 0.009 <= width <= max_width:
            raise ValueError(f"Grasp width {width} out of range for {item['id']}")
        return dict(
            surface=surface,
            width=width,
            height=surface[2] - lo[2],
            axis=np.asarray(g["axis"]),
            yaw_valid=g["yaw_valid"],
            hull=pts[ConvexHull(pts).vertices],
            size=span,
        )
    # Assets are authored axis-aligned. Choose a central section across the shorter axis.
    close = int(np.argmin(span[:2]))
    along = 1 - close
    for fraction in (0.5, 0.42, 0.58):
        point = (lo + hi) / 2
        point[along] = lo[along] + fraction * span[along]
        hits = ray_hits(triangles, close, point)
        if hits.size < 2:
            continue
        left, right = hits.min(), hits.max()
        point[close] = (left + right) / 2
        top = ray_hits(triangles, 2, point)
        if top.size < 2 or top.max() - point[2] < 0.002:
            continue
        # Check solid material under the candidate across the pad, including concavities.
        for delta in (-0.002, 0.002):
            side = point.copy()
            side[along] += delta
            contact = ray_hits(triangles, close, side)
            if contact.size < 2 or not (contact.min() < point[close] < contact.max()):
                break
        else:
            width = right - left
            if 0.009 <= width <= max_width:
                point[2] = top.max()
                free_yaw = item["family"] == "cylinder" or item["id"] in ("can", "tuna_can")
                return dict(
                    surface=point,
                    width=width,
                    height=point[2] - lo[2],
                    axis=np.eye(3)[close],
                    yaw_valid=not free_yaw,
                    hull=pts[ConvexHull(pts).vertices],
                    size=span,
                )
    raise ValueError(f"No central tabletop grasp candidate for {item['id']}")
