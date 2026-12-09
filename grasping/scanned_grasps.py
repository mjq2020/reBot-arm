"""Top-down targets for solid scan sections and accessible annular rims, in metres."""

import numpy as np
from .pose_objects import ray_hits


def intervals(triangles, axis, point):
    hits = np.unique(np.round(ray_hits(triangles, axis, point), 7))
    if len(hits) % 2:
        return []
    return list(zip(hits[::2], hits[1::2]))


def containing(triangles, axis, point):
    return next(((a, b) for a, b in intervals(triangles, axis, point) if a < point[axis] < b), None)


def clear_approach(triangles, axis, center, left, right):
    # A finger must descend from above into each side of the proposed pinch.
    for edge, sign in ((left, -1), (right, 1)):
        for outside in (0.003, 0.007):
            for along in (-0.002, 0.002):
                probe = center.copy()
                probe[axis] = edge + sign * outside
                probe[1 - axis] += along
                top = ray_hits(triangles, 2, probe)
                if len(top) and top.max() > center[2] - 0.001:
                    return False
    return True


def round_section(triangles, point, width):
    # Check diameters around the full cross-section, including centre offsets.
    relative = triangles - point
    for angle in np.linspace(0, np.pi, 8, endpoint=False):
        c, s = np.cos(angle), np.sin(angle)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        span = containing(relative @ rot, 0, np.zeros(3))
        if span is None or max(abs(span[0] + width / 2), abs(span[1] - width / 2)) > 0.0014:
            return False
    return True


def scan_candidate(triangles, ring=False, round_body=False):
    lo, hi = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
    size = hi - lo
    axis = 0 if ring else int(np.argmin(size[:2]))
    long = 1 - axis
    # Keep room for the maximum scale jitter and the pre-opening margin.
    for zfrac in (0.52, 0.40, 0.64):
        for along in (0.5,) if ring else (0.5, 0.42, 0.58, 0.33, 0.67):
            p = (lo + hi) / 2
            p[long] = lo[long] + size[long] * along
            p[2] = lo[2] + size[2] * zfrac
            spans = intervals(triangles, axis, p)
            if ring:
                if len(spans) != 2 or spans[1][0] - spans[0][1] < 0.020:
                    continue
                spans = spans[1:]
            for a, b in sorted(spans, key=lambda ab: abs(sum(ab) / 2 - p[axis])):
                if not 0.011 <= b - a <= 0.060:
                    continue
                q = p.copy()
                q[axis] = (a + b) / 2
                vertical = containing(triangles, 2, q)
                if vertical is None or min(q[2] - vertical[0], vertical[1] - q[2]) < 0.003:
                    continue
                # Require opposing material across the finger pad, away from a pointed tip.
                widths = []
                for dl, dz in ((-0.003, 0), (0.003, 0), (0, -0.002), (0, 0.002)):
                    side = q.copy()
                    side[long] += dl
                    side[2] += dz
                    limits = containing(triangles, axis, side)
                    if limits is None or max(abs(limits[0] - a), abs(limits[1] - b)) > 0.005:
                        break
                    widths.append(limits[1] - limits[0])
                else:
                    if not clear_approach(triangles, axis, q, a, b):
                        continue
                    yaw_valid = not (round_body and round_section(triangles, q, b - a))
                    q[2] = vertical[1]
                    if q[2] - lo[2] > 0.083 or q[2] - lo[2] < 0.011:
                        continue
                    return dict(
                        surface=q.tolist(),
                        width=float(max(b - a, *widths)),
                        axis=np.eye(3)[axis].tolist(),
                        yaw_valid=yaw_valid,
                        radial_rim=ring,
                    )
    return None
