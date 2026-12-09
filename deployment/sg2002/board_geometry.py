"""Six-axis FK and damped Jacobian step for the board's standard-library Python."""

import ctypes as ct
import math
from pathlib import Path


def add(a, b):
    return [x + y for x, y in zip(a, b)]


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def scale(v, k):
    return [x * k for x in v]


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return [y * w - z * v, z * u - x * w, x * v - y * u]


def mul(a, b):
    w, x, y, z = a
    r, i, j, k = b
    return [
        w * r - x * i - y * j - z * k,
        w * i + x * r + y * k - z * j,
        w * j + y * r + z * i - x * k,
        w * k + z * r + x * j - y * i,
    ]


def rotate(q, v):
    # Quaternion-vector rotation is the inner loop of every sampled clearance check.
    w, x, y, z = q
    vx, vy, vz = v
    cx, cy, cz = y * vz - z * vy, z * vx - x * vz, x * vy - y * vx
    return [
        vx + 2 * (w * cx + y * cz - z * cy),
        vy + 2 * (w * cy + z * cx - x * cz),
        vz + 2 * (w * cz + x * cy - y * cx),
    ]


def rotation_error(target, current):
    w, *v = mul(target, [current[0], *scale(current[1:], -1)])
    if w < 0:
        w, v = -w, scale(v, -1)
    n = math.hypot(*v)
    return scale(v, 2 * math.atan2(n, w) / n if n else 2.0)


def solve(matrix, vector):
    # The damping term makes J J^T + lambda^2 I positive definite.
    aug = [row + [rhs] for row, rhs in zip(matrix, vector)]
    for i, row in enumerate(aug):
        pivot = row[i]
        if pivot <= 1e-12:
            raise ValueError("Invalid damped Jacobian")
        for other in aug[i + 1 :]:
            ratio = other[i] / pivot
            for k in range(i + 1, 7):
                other[k] -= ratio * row[k]
    result = [0.0] * 6
    for i in reversed(range(6)):
        result[i] = (aug[i][-1] - sum(aug[i][j] * result[j] for j in range(i + 1, 6))) / aug[i][i]
    return result


def clip(x, low, high):
    return max(low, min(high, x))


IK_DAMPING = 0.05


def refine_translation(columns, signs, desired, seed, bounds, rotation_weight):
    """Reduce the grasp-point translation residual within the joint step bounds."""
    # Penalize changes to the bounded IK step's angular motion as well as its
    # joint travel. Scale radians into metres using one policy translation/yaw step.
    jacobian = [scale(col[:3] + scale(col[3:], rotation_weight), sign)
                for col, sign in zip(columns, signs)]
    residual = [d - sum(col[k] * v for col, v in zip(jacobian, seed))
                for k, d in enumerate(desired)] + [0.] * 3
    norm_sq = [sum(v*v for v in col) + IK_DAMPING**2 for col in jacobian]
    step = list(seed)
    # Bounded coordinate descent. Alternating the order lets a joint that hit
    # a limit pass the remaining displacement to joints visited earlier.
    axes = range(len(step))
    for order in (axes, reversed(axes), axes):
        for i in order:
            col = jacobian[i]
            gradient = sum(v*r for v, r in zip(col, residual)) - IK_DAMPING**2 * (step[i] - seed[i])
            updated = clip(step[i] + gradient/norm_sq[i], *bounds[i])
            change = updated - step[i]
            if change:
                residual = [r - v*change for r, v in zip(residual, col)]
                step[i] = updated
    return step


class Geometry:
    path_minimum = None
    approach_kernel = None

    def __init__(self, config, schema):
        self.chain = config["chain"]
        self.sign = [v["sign"] for v in schema["model_joint_map"]]
        self.offset = [v["offset_rad"] for v in schema["model_joint_map"]]
        self.limits = schema["limits"]
        self.points = [[0, 0, 0], *schema["workspace"]["check_points_end_m"]]
        self.floor = max(0.008, schema["workspace"]["floor_z_m"])
        self.workspace = schema["workspace"]
        self.transfer_points = list(self.points)
        camera = (schema.get("camera_mount") or {}).get("offset_m")
        if camera is not None:
            self.transfer_points.append(camera)
        self.config = config
        library = Path(__file__).with_name("libgrasp_path.so")
        if library.is_file():
            self.load_path_kernel(library)

    def load_path_kernel(self, library):
        links = []
        for i, (xyz, fixed, axis) in enumerate(self.chain):
            if len(xyz) != 3 or len(fixed) != 4 or (axis is not None and
                    (len(axis) != 3 or i >= min(7, len(self.sign), len(self.offset)) or not self.sign[i])):
                raise ValueError("Invalid kinematic chain")
            links.extend([*xyz, *fixed, *(axis or [0., 0., 0.]),
                          self.sign[i] if axis is not None else 0., self.offset[i] if axis is not None else 0.])
        if not links or not self.points or any(len(p) != 3 for p in self.points):
            raise ValueError("Invalid clearance geometry")
        points = [v for p in self.points for v in p]
        if not all(map(math.isfinite, links + points)):
            raise ValueError("Non-finite clearance geometry")
        native = ct.CDLL(str(library))
        func = native.grasp_min_height
        vec = ct.POINTER(ct.c_double)
        func.argtypes = [vec, ct.c_int, vec, ct.c_int, vec, vec, ct.c_int]
        func.restype = ct.c_double
        self.path_links = (ct.c_double * len(links))(*links)
        self.path_points = (ct.c_double * len(points))(*points)
        self.path_minimum = func
        self.approach_kernel = getattr(native, "grasp_approach_step", None)
        if self.approach_kernel is not None:
            self.approach_kernel.argtypes = [vec, vec, vec, vec, ct.c_double, ct.c_double, vec]
            self.approach_kernel.restype = ct.c_int

    def fk(self, motors, pivots=None):
        pos, rot = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
        for i, (xyz, fixed, axis) in enumerate(self.chain):
            pos = add(pos, rotate(rot, xyz))
            rot = mul(rot, fixed)
            if axis is not None:
                if pivots is not None:
                    pivots.append((pos, rotate(rot, axis)))
                angle = (motors[i] * self.sign[i] + self.offset[i]) / 2
                rot = mul(rot, [math.cos(angle), *scale(axis, math.sin(angle))])
        return pos, rot

    def clearance(self, q):
        pos, rot = self.fk(q)
        return pos[2] + min(rotate(rot, p)[2] for p in self.points)

    def check_transfer_pose(self, q, *, rise=0.0, min_height=0.040):
        """Clearance for a joint-space transfer on the B601-DM, in the base frame."""
        pos, rot = self.fk(q)
        ws = self.workspace
        # B601-DM armd measures radial reach from its shoulder axis.
        if ws.get("max_reach_m") is not None and math.hypot(
            math.hypot(*pos[:2]) - 0.0200, max(abs(pos[2] - 0.1402), abs(pos[2] + rise - 0.1402))
        ) > ws["max_reach_m"]:
            raise ValueError("Outside shoulder reach")
        lowest = math.inf
        for local in self.transfer_points:
            point = add(pos, rotate(rot, local))
            lowest = min(lowest, point[2])
            if point[2] < max(min_height, self.floor):
                raise ValueError("Insufficient floor clearance for the transfer")
            if any(not lo <= v <= hi for v, lo, hi in zip(point, ws["box_min_m"], ws["box_max_m"])):
                raise ValueError("Outside workspace box")
            if point[2] + rise > ws["box_max_m"][2]:
                raise ValueError("Vertical retreat outside workspace box")
            for box in ws.get("keepout_boxes", ()):
                lo, hi = box["min_m"], box["max_m"]
                if (lo[0] <= point[0] <= hi[0] and lo[1] <= point[1] <= hi[1]
                        and point[2] <= hi[2] and point[2] + rise >= lo[2]):
                    raise ValueError("Inside keep-out box")
        return lowest

    def check_transfer_joints(self, q):
        if len(q) != len(self.limits) or not all(
            lim["min_position"] + 0.015 <= v <= lim["max_position"] - 0.015
            for v, lim in zip(q, self.limits)
        ):
            raise ValueError("Transfer endpoint outside calibrated joint limits")

    def check_transfer(self, start, goal):
        for q in (start, goal):
            self.check_transfer_joints(q)
        delta = sub(goal, start)
        steps = max(1, math.ceil(max(map(abs, delta[:6])) / 0.02))
        return min(self.check_transfer_pose(add(start, scale(delta, i / steps))) for i in range(steps + 1))

    def check_path(self, q, target, samples=5):
        if len(q) != 7 or not all(map(math.isfinite, q)) or len(target) != 7 or not all(
            math.isfinite(x) and lim["min_position"] + 0.015 <= x <= lim["max_position"] - 0.015
            for x, lim in zip(target, self.limits)
        ):
            raise ValueError("Joint target outside calibrated limits")
        if samples < 2:
            raise ValueError("A path needs at least two samples")
        if self.path_minimum is not None:
            joints = ct.c_double * 7
            height = self.path_minimum(self.path_links, len(self.chain), self.path_points, len(self.points),
                                       joints(*q), joints(*target), samples)
            if not math.isfinite(height) or height < self.floor:
                raise ValueError("Workspace floor")
            return
        for i in range(samples):
            sample = add(q, scale(sub(target, q), i / (samples - 1)))
            if self.clearance(sample) < self.floor:
                raise ValueError("Workspace floor")

    def approach(self, q, raw, yaw):
        pivots = []
        tcp, rot = self.fk(q, pivots)
        grasp = add(tcp, rotate(rot, [-0.01, 0, 0]))
        c = self.config
        delta = scale(raw[:3], c["translation"] / max(1.0, math.hypot(*raw[:3])))
        xyz = [
            clip(x, lo, hi)
            for x, lo, hi in zip(add(add(grasp, c["origin"]), delta), c["min_xyz"], c["max_xyz"])
        ]
        blend = clip((xyz[2] - c["vertical_z"]) / (c["observation_z"] - c["vertical_z"]), 0.0, 1.0)
        pitch = math.pi / 2 + blend * (c["pitch"] - math.pi / 2)
        wanted = mul(
            [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)], [math.cos(pitch / 2), 0, math.sin(pitch / 2), 0]
        )
        return self.step(q, pivots, grasp, rot, sub(xyz, c["origin"]), wanted, preserve_translation=True)

    def vertical(self, q, xyz, wanted):
        pivots = []
        pos, rot = self.fk(q, pivots)
        return self.step(q, pivots, pos, rot, xyz, wanted)

    def step(self, q, pivots, point, rot, xyz, wanted, *, preserve_translation=False):
        angular = rotation_error(wanted, rot)
        if preserve_translation:
            # The yaw target can accumulate while the physical wrist lags. Do
            # not ask one policy tick to catch up the entire orientation error.
            angle = math.hypot(*angular)
            if angle > self.config["yaw_step"]:
                angular = scale(angular, self.config["yaw_step"] / angle)
        error = sub(xyz, point) + angular
        cols = [cross(axis, sub(point, pivot)) + axis for pivot, axis in pivots]
        bounds = []
        for i in range(len(cols)):
            lim = self.limits[i]
            step = lim["max_velocity"] / self.config["hz"]
            lo = max(-step, lim["min_position"] + 0.015 - q[i])
            hi = min(step, lim["max_position"] - 0.015 - q[i])
            if lo > hi:
                raise ValueError("No joint step within speed and position limits")
            bounds.append((lo, hi))
        damping = IK_DAMPING
        if preserve_translation and self.approach_kernel is not None and len(cols) == 6:
            vec = ct.c_double * 6
            bounded = vec()
            if not self.approach_kernel(
                (ct.c_double * 36)(*(v for col in cols for v in col)), vec(*self.sign[:6]), vec(*error),
                (ct.c_double * 12)(*(v for pair in bounds for v in pair)), damping,
                self.config["translation"] / self.config["yaw_step"], bounded,
            ):
                raise ValueError("Invalid damped Jacobian")
        else:
            normal = [
                [sum(col[i] * col[j] for col in cols) + (damping**2 if i == j else 0.) for j in range(6)]
                for i in range(6)
            ]
            y = solve(normal, error)
            requested = [sum(x * v for x, v in zip(col, y)) / self.sign[i] for i, col in enumerate(cols)]
            bounded = [clip(dq, *interval) for dq, interval in zip(requested, bounds)]
            if preserve_translation:
                bounded = refine_translation(cols, self.sign, error[:3], bounded, bounds,
                                             self.config["translation"] / self.config["yaw_step"])
        result = list(q)
        for i, dq in enumerate(bounded):
            result[i] += dq
        self.check_path(q, result)
        return result
