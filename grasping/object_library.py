"""Geometry identity sampling shared by scene review and future mesh training.

This sampler does not itself change an RL environment or its reward semantics.
"""
import json
from pathlib import Path

import numpy as np


def sample_separated_layout(items, rng, xy_min, xy_max, gap=.008, edge_band=None, yaw_range=(-np.pi, np.pi)):
    """Restart the entire layout when greedy packing traps the last object.

    Reject rotated AABB overlap, a conservative check for the collision meshes.
    Returned order matches the requested identities.
    """
    order = sorted(range(len(items)), key=lambda i: np.prod(items[i]["size_m"][:2]), reverse=True)
    # Anchor one randomly chosen identity first, leaving the usual collision
    # checks in effect for every other object and the original uniform sampler.
    if edge_band is not None:
        anchor = int(rng.choice(order))
        order.remove(anchor)
        order.insert(0, anchor)
        axis = int(rng.integers(2))
        low, high = np.array(xy_min, dtype=float), np.array(xy_max, dtype=float)
        width = (high[axis] - low[axis]) * edge_band
        if rng.integers(2):
            low[axis] = high[axis] - width
        else:
            high[axis] = low[axis] + width
    for _ in range(300):
        placed, result = [], [None] * len(items)
        for i in order:
            item = items[i]
            angles = rng.uniform(*yaw_range, 400)
            bounds = (low, high) if edge_band is not None and i == anchor else (xy_min, xy_max)
            xys = rng.uniform(*bounds, (400, 2))
            c, s = np.abs(np.cos(angles)), np.abs(np.sin(angles))
            half = np.asarray(item["size_m"][:2]) / 2
            extents = np.stack((c*half[0]+s*half[1], s*half[0]+c*half[1]), -1)
            valid = np.ones(400, dtype=bool)
            for p, e in placed:
                valid &= (np.abs(xys-p) > extents+e+gap).any(-1)
            candidates = np.flatnonzero(valid)
            if not len(candidates):
                break
            j = candidates[0]
            placed.append((xys[j], extents[j]))
            result[i] = (xys[j], float(angles[j]))
        else:
            return result
    raise RuntimeError("No separated layout found; review density and workspace bounds")


class EpisodeObjectSampler:
    def __init__(self, path, seed, env_id=0, count_range=(1, 8), split="train"):
        self.manifest = json.loads(Path(path).read_text())
        self.entries = [x for x in self.manifest["objects"] if split == "all" or x["split"] == split]
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, env_id]))
        self.count_range = count_range
        self.episode = 0
        self.families = sorted({x["family"] for x in self.entries})

    def sample(self, count=None):
        if count is None:
            count = int(self.rng.integers(self.count_range[0], self.count_range[1] + 1))
        if not self.count_range[0] <= count <= self.count_range[1] or count > len(self.entries):
            raise ValueError(f"Invalid object count: {count}")
        chosen = []
        # Sampling families first prevents families with many parameter variants
        # from crowding out single household assets such as the banana.
        for _ in range(count):
            large = sum(max(x["size_m"][:2]) > .095 for x in chosen)
            candidates = [x for x in self.entries if x not in chosen
                          and (large < 2 or max(x["size_m"][:2]) <= .095)]
            families = sorted({x["family"] for x in candidates})
            unused = [f for f in families if f not in {x["family"] for x in chosen}]
            families = unused or families
            family = self.rng.choice(families)
            group = [x for x in candidates if x["family"] == family]
            chosen.append(group[int(self.rng.integers(len(group)))])
        self.episode += 1
        return [dict(x) for x in chosen]
