"""Run the Isaac wrist policy with a rolling RGB history and preemptible servo targets."""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import select
import shlex
import signal
import statistics
import subprocess
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation
from rebot.client import ArmdClient
from rebot_companion.kinematics import JointMap, tcp_pose
from rebot_companion.policy_runner import Policy, PolicyRunner, STATE_KEY


if __package__:
    from .closing_contact import ClosingContact
else:
    from closing_contact import ClosingContact


def grasp_pose(model_q):
    matrix = tcp_pose(model_q).matrix.copy()
    matrix[:3, 3] -= .01 * matrix[:3, 0]
    return matrix


def check_device_gripper_guard(schema):
    guard = schema["gripper_policy"].get("closing_guard") or {}
    trip = guard.get("trip_torque_nm", float("nan"))
    release = guard.get("release_opening_m", float("nan"))
    if not (isinstance(trip, (float, int)) and not isinstance(trip, bool) and math.isfinite(trip) and trip > 0
            and isinstance(release, (float, int)) and not isinstance(release, bool) and 0 < release <= .065
            and isinstance(guard.get("limit_closing_on_torque", True), bool)):
        raise RuntimeError("Real grasp requires a valid device-side gripper guard and verified-release park interlock")


def closing_torque_limit(guard):
    """The optional instantaneous cutoff. Older device profiles always applied it."""
    if guard and guard.get("limit_closing_on_torque", True):
        return guard["trip_torque_nm"]
    return None


class GraspTargets:
    """Translate one trained action into one absolute motor target, from current feedback."""

    supports_handoff = False
    def __init__(self, spec, schema, origin):
        self.spec = spec
        self.impl = spec["implementation"]
        self.origin = np.asarray(origin)
        self.hz = spec["timing"]["policy_hz"]
        self.action = spec["action"]
        if "request_handoff" in self.action.get("components", []) and not self.supports_handoff:
            raise ValueError("This aperture controller requires a gripper_aperture policy; the pose handoff policy uses a separate close/lift program")
        if (len(schema["model_joint_map"]) != 6 or schema["gripper_joint"] != 6
                or any(m["sign"] not in (-1, 1) or not np.isfinite(m["offset_rad"]) for m in schema["model_joint_map"])):
            raise ValueError("Expected six calibrated joint mappings followed by the gripper")
        self.mapping = JointMap.from_schema(schema)
        limits = schema["limits"]
        self.lower = np.array([lim["min_position"] for lim in limits]) + .015
        self.upper = np.array([lim["max_position"] for lim in limits]) - .015
        self.max_step = np.array([lim["max_velocity"] for lim in limits]) / self.hz
        self.points = np.array([[*p, 1.] for p in [[0., 0., 0.], *schema["workspace"]["check_points_end_m"]]])
        self.floor = max(.008, schema["workspace"]["floor_z_m"])
        points = sorted(schema["gripper_policy"]["jaw_opening"]["points"], key=lambda p: p[1])
        self.motor, self.width = np.array(points).T
        self.closing_guard = schema["gripper_policy"].get("closing_guard")
        self.closing_torque_limit = closing_torque_limit(self.closing_guard)
        if len(points) < 2 or not np.isfinite(points).all() or not np.all(np.diff(self.width) > 0) or not (
                np.all(np.diff(self.motor) > 0) or np.all(np.diff(self.motor) < 0)):
            raise ValueError("Expected a monotonic jaw calibration")
        self.reset()

    def reset(self):
        self.prev = np.zeros(5)
        self.yaw = 0.
        self.opening = None
        self.hold = None
        self.contact_motor = None

    def gap(self, joint):
        return float(np.interp(joint, self.motor, self.width) if self.motor[0] < self.motor[-1]
                     else np.interp(joint, self.motor[::-1], self.width[::-1]))

    def hold_on_gap(self, joints, grip_torque):
        return self.target([0.] * 5 + [-1.], joints, grip_torque)

    def target(self, raw, joints, grip_torque, *, fixed_rotation=None):
        joints = np.asarray(joints, dtype=float)
        raw = np.asarray(raw, dtype=float)
        if raw.shape != (6,) or joints.shape != (7,) or not np.isfinite(np.r_[raw, joints, grip_torque]).all():
            raise ValueError("Invalid policy output or joint feedback")
        aperture = self.gap(joints[6])
        if raw[5] <= self.impl["visibility_control"]["enable_threshold"]:
            if self.hold is None:
                self.hold = joints.copy()
                self.opening = aperture
            if self.contact_motor is not None:
                sign = np.sign(self.motor[0] - self.motor[-1])
                self.hold[6] = sign * min(sign*self.hold[6], sign*joints[6], sign*self.contact_motor)
            self.prev = np.r_[np.zeros(4), self.opening / .04 - 1.]
            return self.hold.copy()
        self.hold = None
        cmd = np.clip(raw[:5], -1., 1.)
        q = np.array(self.mapping.to_model(joints[:6]))
        pose = grasp_pose(q)
        delta = cmd[:3] / max(1., np.linalg.norm(cmd[:3])) * self.action["translation_norm_limit_m_per_policy_step"]
        xyz = np.clip(self.origin + pose[:3, 3] + delta,
                      self.impl["tcp_workspace_min_m"], self.impl["tcp_workspace_max_m"])
        self.yaw = np.clip(self.yaw + cmd[3] * self.action["yaw_limit_rad_per_policy_step"],
                           *self.impl["yaw_range_rad"])
        low = self.impl["pitch_schedule_vertical_below_z_m"]
        high = self.impl["pitch_schedule_observation_z_m"]
        blend = np.clip((xyz[2] - low) / (high - low), 0., 1.)
        pitch = np.pi / 2 + blend * (self.impl["observation_pitch_rad"] - np.pi / 2)
        rot = Rotation.from_euler("ZYX", [self.yaw, pitch, 0]).as_matrix() if fixed_rotation is None else fixed_rotation
        error = np.r_[xyz - self.origin - pose[:3, 3], Rotation.from_matrix(rot @ pose[:3, :3].T).as_rotvec()]
        jac = np.empty((6, 6))
        for i, dq in enumerate(np.eye(6) * .0001):
            other = grasp_pose(q + dq)
            jac[:, i] = np.r_[other[:3, 3] - pose[:3, 3],
                               Rotation.from_matrix(other[:3, :3] @ pose[:3, :3].T).as_rotvec()] / .0001
        update = jac.T @ np.linalg.solve(jac @ jac.T + .05**2 * np.eye(6), error)

        desired_opening = .04 * (1 + cmd[4])
        if self.opening is None:
            self.opening = aperture
        change = self.action["max_aperture_speed_m_s"] / self.hz
        self.opening += np.clip(desired_opening - self.opening, -change, change)
        gripper = np.interp(self.opening, self.width, self.motor)
        if self.closing_torque_limit is not None:
            release = self.closing_guard["release_opening_m"]
            if desired_opening >= aperture >= release and abs(grip_torque) < self.closing_torque_limit:
                self.contact_motor = None
            elif desired_opening <= aperture and abs(grip_torque) >= self.closing_torque_limit and self.contact_motor is None:
                self.contact_motor = joints[6]
        desired = np.r_[self.mapping.to_motor(q + update), gripper]
        target = np.clip(joints + np.clip(desired - joints, -self.max_step, self.max_step), self.lower, self.upper)
        if self.contact_motor is not None:
            sign = np.sign(self.motor[0] - self.motor[-1])
            target[6] = sign * min(sign*target[6], sign*self.contact_motor, sign*joints[6])
        for sample in np.linspace(joints[:6], target[:6], 5):
            end = tcp_pose(self.mapping.to_model(sample)).matrix
            if (self.points @ end.T)[:, 2].min() < self.floor:
                raise RuntimeError("Nominal tool envelope reached the workspace floor")
        # Avoid accumulating an unreachable jaw setpoint while the physical
        # speed/position limit is active, especially when the policy reverses.
        self.opening = self.gap(target[6])
        self.prev = cmd
        return target


class HandoffTargets(GraspTargets):
    """An open-jaw policy approach followed by one latched, feedback-controlled close and lift."""

    supports_handoff = True

    def __init__(self, spec, schema, origin, preclose_descent_m=0., *,
                 request_steps=None, observe_handoff_s=None, contact_torque_nm=.32):
        if not np.isfinite(preclose_descent_m) or preclose_descent_m < 0:
            raise ValueError("Expected a finite nonnegative pre-close descent")
        if request_steps is None:
            request_steps = spec["implementation"]["pose_handoff"]["request_steps"]
        if type(request_steps) is not int or request_steps < 1:
            raise ValueError("Expected a positive integer handoff request count")
        if observe_handoff_s is not None and (not np.isfinite(observe_handoff_s) or
                                              observe_handoff_s <= 0 or preclose_descent_m != 0):
            raise ValueError("Handoff observation requires a positive duration and zero descent")
        self.request_steps = request_steps
        self.observe_handoff_s = observe_handoff_s
        self.preclose_descent_m = preclose_descent_m
        if not math.isfinite(contact_torque_nm) or contact_torque_nm <= 0:
            raise ValueError("Expected positive finite J7 contact torque in Nm")
        self.contact_torque_nm = contact_torque_nm
        policy = schema["gripper_policy"]
        self.holding_nm = max(contact_torque_nm / 2, policy.get("holding_torque_nm", .0667))
        self.holding_gap_rad = policy.get("holding_gap_rad", .30)
        super().__init__(spec, schema, origin)

    def reset(self):
        super().reset()
        self.phase = "approach"
        self.requests = 0
        self.started_macro = None
        self.lift_settled = None
        self.latched_pose = None
        self.descent_settled = None
        self.inspection_joints = None
        self.close_sign = np.sign(self.motor[0] - self.motor[-1])
        empty_width = self.gap(self.motor[0] - self.close_sign * self.holding_gap_rad)
        self.close_contact = ClosingContact(self.contact_torque_nm, self.holding_nm, empty_width)
        self.macro_action = None

    def hold_on_gap(self, joints, grip_torque):
        self.requests = 0
        self.descent_settled = None
        if self.phase == "approach":
            return super().target([0.] * 5 + [-1.], joints, grip_torque)
        return np.asarray(joints, dtype=float).copy()

    def target(self, raw, joints, grip_torque, *, feedback_stamp=None, stalled=False):
        settings = self.impl["pose_handoff"]
        now = time.monotonic()
        joints = np.asarray(joints, dtype=float)
        if joints.shape != (7,) or not np.isfinite(np.r_[joints, grip_torque]).all():
            raise ValueError("Invalid handoff joint feedback")
        stamp = now if feedback_stamp is None else feedback_stamp
        if not math.isfinite(stamp):
            raise ValueError("Invalid J7 feedback timestamp")
        self.macro_action = None
        if self.phase == "approach":
            raw = np.array(raw, dtype=float, copy=True)
            if raw.shape != (6,) or not np.isfinite(raw).all():
                raise ValueError("Invalid handoff action")
            asking = raw[5] > self.impl["visibility_control"]["enable_threshold"] and raw[4] < settings["request_threshold"]
            self.requests = self.requests + 1 if asking else 0
            if self.requests < self.request_steps:
                raw[4] = settings["open_aperture_m"] / .04 - 1.
                return super().target(raw, joints, grip_torque)
            self.latched_pose = grasp_pose(self.mapping.to_model(joints[:6]))
            self.started_macro = now
            if self.observe_handoff_s is not None:
                self.inspection_joints = np.array(joints, dtype=float, copy=True)
                self.phase = "observe_handoff"
                return self.inspection_joints.copy()
            self.phase = "descend" if self.preclose_descent_m else "close"
            if self.phase == "descend":
                end = tcp_pose(self.mapping.to_model(joints[:6])).matrix
                self.latched_pose[2, 3] -= self.preclose_descent_m
                if ((self.points @ end.T)[:, 2].min() - self.preclose_descent_m < self.floor + .002
                        or (self.origin + self.latched_pose[:3, 3])[2] < self.impl["tcp_workspace_min_m"][2]):
                    raise RuntimeError("Pre-close descent exceeds available vertical clearance")
        if self.inspection_joints is not None:
            if now - self.started_macro >= self.observe_handoff_s:
                self.phase = "handoff_observed"
            return self.inspection_joints.copy()
        goal = self.latched_pose[:3, 3].copy()
        pose = grasp_pose(self.mapping.to_model(joints[:6]))
        if self.phase == "descend":
            if np.linalg.norm(goal - pose[:3, 3]) <= .001:
                if self.descent_settled is None:
                    self.descent_settled = now
                if now - self.descent_settled >= .3:
                    self.phase = "close"
                    self.started_macro = now
            else:
                self.descent_settled = None
        if self.phase == "close":
            contact = self.close_contact
            contact.update(stamp, self.gap(joints[6]), self.close_sign * grip_torque, self.opening, stalled)
            if contact.status == "contact_estimated":
                self.phase = "lift"
                self.started_macro = now
            elif contact.status in ("empty_close", "contact_unconfirmed"):
                self.phase = contact.status
        if self.phase == "lift":
            goal[2] += settings["lift_distance_m"]
            if np.linalg.norm(goal - pose[:3, 3]) <= .004:
                if self.lift_settled is None:
                    self.lift_settled = now
                if now - self.lift_settled >= self.spec["success"]["hold_duration_s"]:
                    self.phase = "lift_height_reached"
            else:
                self.lift_settled = None
            if self.phase == "lift" and now - self.started_macro > settings["lift_timeout_s"]:
                self.phase = "lift_timeout"
        if self.phase in ("lift_height_reached", "lift_timeout", "empty_close", "contact_unconfirmed"):
            return joints.copy()
        # Ease into and out of vertical travel. Peak reference speed matches
        # the existing per-step cap, and actual feedback still gates arrival.
        if self.phase in ("descend", "lift"):
            travel = -self.preclose_descent_m if self.phase == "descend" else settings["lift_distance_m"]
            step_m = .0015 if self.phase == "descend" else self.action["translation_norm_limit_m_per_policy_step"]
            if travel:
                duration = 1.875 * abs(travel) / (step_m * self.hz)
                u = min(1., (now - self.started_macro) / duration)
                fraction = u**3 * (10 - 15 * u + 6 * u**2)
                goal[2] -= travel * (1 - fraction)
        delta = (goal - pose[:3, 3]) / self.action["translation_norm_limit_m_per_policy_step"]
        delta_limit = .0015 / self.action["translation_norm_limit_m_per_policy_step"] if self.phase == "descend" else 1.
        delta /= max(1., np.linalg.norm(delta) / delta_limit)
        jaw = settings["open_aperture_m"] / .04 - 1. if self.phase == "descend" else -1.
        if self.close_contact.hold_width is not None:
            jaw = self.close_contact.hold_width / .04 - 1.
        self.macro_action = [*delta, 0., jaw, 1.]
        return super().target(self.macro_action, joints, grip_torque, fixed_rotation=self.latched_pose[:3, :3])


@contextmanager
def actor_pipe(command):
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    def readline(timeout):
        if not select.select([proc.stdout], [], [], timeout)[0]:
            raise TimeoutError("reCamera actor did not respond")
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("reCamera actor disconnected")
        return line
    try:
        if readline(15).strip() != b"READY":
            raise RuntimeError("Unexpected reCamera actor protocol")
        def predict(previous, fraction, step):
            proc.stdin.write((json.dumps([previous.tolist(), fraction, step]) + "\n").encode())
            proc.stdin.flush()
            return json.loads(readline(.4))
        yield predict
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        proc.stdout.close()


class WristPolicy(Policy):
    name = "isaac-wrist"
    inputs = (STATE_KEY, "observation.effort")

    def __init__(self, control, predict, log, max_age_ms):
        self.control, self.predict, self.log = control, predict, log
        self.fps = control.hz
        observation = control.spec["observation"]
        width, height = observation["training_image_size_wh"]
        self.signature = dict(width=width, height=height, policy_hz=self.fps,
                              history_steps=observation["image_history_offsets"],
                              components=control.action["components"])
        self.horizon = round(control.spec["task"]["policy_timeout_s"] * self.fps)
        self.max_age_ms = max_age_ms
        self.reset()

    def reset(self):
        self.control.reset()
        self.stamp = None
        self.target = None
        self.last_fresh = None
        self.started = None
        self.pause_pose = None
        self.accepted = 0
        self.unique_frames = 0
        self.held_for_input = 0

    def wait_for_camera_history(self):
        deadline = time.monotonic() + 8.
        while time.monotonic() < deadline:
            warm = self.packet(0)
            if "raw" in warm and warm["age_upper_ms"] <= self.max_age_ms:
                return
            time.sleep(.035)
        raise RuntimeError("Camera did not provide a complete, fresh history")

    def packet(self, step):
        started = time.monotonic()
        # Keep the training time feature in range when the hardware trial runs longer.
        packet = self.predict(self.control.prev, min(step / self.horizon, 1.), step)
        now = time.monotonic()
        # Both durations use monotonic clocks. Only the part of the RPC outside
        # board processing can add transport delay after the reported frame age.
        packet["rtt_ms"] = (now - started) * 1000
        if "raw" in packet:
            extra_ms = max(0., packet["rtt_ms"] - packet.get("processing_ms", 0.))
            packet["age_upper_ms"] = packet["age_ms"] + extra_ms
            if not 0 <= packet["age_ms"] or not math.isfinite(packet["age_upper_ms"]):
                raise RuntimeError("Invalid camera capture timestamp")
            if packet.get("image_state_skew_ms") is None or not abs(packet["image_state_skew_ms"]) <= 70:
                raise RuntimeError("Missing time-aligned joint feedback")
            if packet.get("decision") != step:
                raise RuntimeError("Received a prediction for a different policy step")
            if step == 0 and packet.get("signature") != self.signature:
                raise RuntimeError("Board model and training observation/action configuration differ")
            if self.stamp is not None and packet["stamp"] < self.stamp:
                raise RuntimeError("Camera timestamps moved backwards")
        return packet

    def select(self, obs, step, t):
        phase = getattr(self.control, "phase", None)
        if phase in ("empty_close", "contact_unconfirmed"):
            raise RuntimeError(f"Gripper stopped before lift: {phase}")
        if phase in ("lift_height_reached", "lift_timeout", "handoff_observed"):
            return None
        joints = obs[STATE_KEY]
        torque = float(obs["observation.effort"][-1])
        programmed = phase is not None and phase != "approach"
        packet = {} if programmed else self.packet(step)
        now = time.monotonic()
        if self.started is None:
            self.started = now
        if programmed or ("raw" in packet and packet["age_upper_ms"] <= self.max_age_ms):
            extra = {} if phase is None else dict(feedback_stamp=obs["j7_feedback_s"], stalled=obs["j7_stalled"])
            self.target = self.control.target(packet.get("raw"), joints, torque, **extra)
            if not programmed:
                self.unique_frames += int(self.stamp != packet["stamp"])
                self.stamp = packet["stamp"]
                self.last_fresh = now
                self.accepted += 1
            self.pause_pose = None
            applied = True
        else:
            self.held_for_input += 1
            if now - (self.last_fresh or self.started) >= .4:
                print(json.dumps(dict(step=step, monotonic=now, applied=False, result=packet,
                                      stop="input_timeout")), file=self.log, flush=True)
                raise RuntimeError("No fresh camera history for 400 ms")
            if self.pause_pose is None:
                self.pause_pose = self.control.hold_on_gap(joints, torque)
            self.target = self.pause_pose
            applied = False
        gripper = dict(gripper_torque_nm=torque, jaw_opening_m=self.control.gap(joints[6]),
                       jaw_target_m=self.control.gap(self.target[6]))
        if phase is not None:
            contact = self.control.close_contact
            gripper.update(j7_feedback_s=obs["j7_feedback_s"], gripper_stalled=obs["j7_stalled"],
                           contact_state=contact.status if contact.last_stamp is not None else None)
            if self.control.phase != "approach":
                gripper["program_action"] = self.control.macro_action or [0.] * 5 + [-1.]
        print(json.dumps(dict(step=step, monotonic=now, applied=applied, result=packet, target=self.target.tolist(),
                              joints=np.asarray(joints).tolist(), phase=getattr(self.control, "phase", None),
                              **gripper)), file=self.log, flush=True)
        return self.target.copy()


def feedback_fresh(obs):
    ages = obs.feedback_age_ms
    return ages is not None and len(ages) == 7 and all(age is not None and 0 <= age <= 180 for age in ages)


def feedback_ok(obs):
    return (obs.feedback_valid and feedback_fresh(obs)
            and all(len(values) == 7 for values in (obs.positions, obs.torques, obs.temperatures))
            and not obs.fault and np.isfinite([*obs.positions, *obs.torques, *obs.temperatures]).all()
            and max(obs.temperatures) < 61 and np.all(np.abs(obs.torques) <= [20, 20, 20, 7, 7, 7, 1]))


def wait_for_initial_feedback(read):
    # Disabled motors can report more slowly than the servo loop. Wait for one
    # fresh sample before connecting the actor or requesting a control lease.
    deadline = time.monotonic() + 1.
    while True:
        obs = read()
        if feedback_ok(obs):
            return
        if obs.fault or not obs.feedback_valid or feedback_fresh(obs) or time.monotonic() >= deadline:
            raise RuntimeError(f"Invalid initial arm feedback: age_ms={obs.feedback_age_ms}, "
                               f"valid={obs.feedback_valid}, fault={obs.fault}, "
                               f"torques={obs.torques}, temperatures={obs.temperatures}")
        time.sleep(.025)


def open_empty_jaw(session, read, start, goal_m, goal_rad):
    """Open an empty jaw with the six arm axes held at their measured positions."""
    initial = np.array(start.positions, dtype=float)
    start_m = start.gripper.opening_m
    if not (0 <= start_m < goal_m and math.isfinite(goal_rad) and goal_rad != initial[6]):
        raise ValueError("Expected a wider opening and a distinct motor target")
    sign = 1 if goal_rad > initial[6] else -1
    target = sign * goal_rad
    reference = sign * initial[6]
    best_m = start_m
    last = last_progress = time.monotonic()
    deadline = last + 8 + (goal_m - start_m) / .00028
    settled_since = None
    try:
        while time.monotonic() < deadline:
            obs = read()
            now = time.monotonic()
            gap = obs.gripper.opening_m
            if (not feedback_ok(obs) or not obs.is_operational or not obs.is_torqued
                    or len(obs.feedback_age_ms) != 7 or max(obs.feedback_age_ms) > 100
                    or obs.gripper.stalled or gap is None or not math.isfinite(gap)
                    or np.max(np.abs(initial[:6] - obs.positions[:6])) > .025):
                raise RuntimeError("Lost healthy feedback during empty-jaw opening")
            if gap < best_m - .0005 or gap > goal_m + .0005:
                raise RuntimeError("Measured jaw movement outside opening path")
            if gap >= goal_m - .00014:
                if settled_since is None:
                    session.stop()
                    settled_since = obs.timestamp
                elif obs.timestamp - settled_since >= .25:
                    return obs
                continue
            if settled_since is not None:
                raise RuntimeError("Jaw did not hold the requested opening")
            if gap >= best_m + .000025:
                best_m, last_progress = gap, now
            if now - last_progress > 1.3:
                raise RuntimeError(f"No measured opening progress at {1000*gap:.2f} mm")
            # Bound the command lead by the measured motor angle on every frame.
            measured = sign * obs.positions[6]
            step = .065 * min(.055, max(0., now - last))
            reference = max(measured, min(target, measured + .006, reference + step))
            session.servo([*initial[:6], sign * reference])
            last = now
        raise RuntimeError("Empty-jaw opening timed out")
    except BaseException:
        session.stop()
        raise


def gripper_feedback(obs):
    return dict(j7_feedback_s=obs.timestamp - obs.feedback_age_ms[6] / 1000.,
                j7_stalled=bool(obs.gripper and obs.gripper.stalled))


class WristRunner(PolicyRunner):
    def _observation(self, obs):
        state = super()._observation(obs)
        if isinstance(self.policy.control, HandoffTargets):
            state.update(gripper_feedback(obs))
        return state

    def _check(self, obs, count=False):
        return super()._check(obs, count) or (None if feedback_ok(obs) else ("invalid_feedback", "B601-DM feedback guard"))

    def _prepare(self):
        # The observation pose is set by the operator or the alignment routine.
        # Refuse a restarted/disarmed device instead of implicitly torquing it on.
        obs = self.session.wait_for_observation(self.connect_timeout)
        if not feedback_ok(obs) or obs.safety_state != "Armed" or not obs.is_torqued:
            raise RuntimeError("Expected the enabled arm holding the observation pose")
        model = self.policy.control.mapping.to_model(obs.positions[:6])
        reference = self.policy.control.impl["training_start_joint_positions_rad"]
        if np.max(np.abs(np.subtract(model, reference))) > .075:
            raise RuntimeError("Run must begin at the trained observation pose")
        self.policy.wait_for_camera_history()
        super()._prepare()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True, help="Training input-config.json or experiment preset")
    parser.add_argument("--arm-url", required=True, help="REST/WS endpoint for the same reCamera as --board")
    parser.add_argument("--board", required=True, help="SSH host, e.g. root@192.168.66.14")
    parser.add_argument("--ssh-port", default=22, type=int)
    parser.add_argument("--actor-dir", required=True, help="Directory of the board-local Python actor, native library and _ws.py")
    parser.add_argument("--model", required=True, type=Path, help="Absolute .cvimodel path on board, next to policy.json")
    parser.add_argument("--origin", nargs=3, type=float, default=[-.43, .08, .772], metavar=("X", "Y", "Z"))
    parser.add_argument("--state-time", choices=["latest", "image"], default="latest")
    parser.add_argument("--preclose-descent-mm", type=float, default=0., help="Lower an open gripper this far after a pose handoff, keeping the measured orientation")
    parser.add_argument("--handoff-request-steps", type=int, help="Override the trained consecutive request count for this run")
    parser.add_argument("--contact-torque-nm", type=float, help="Sustained J7 closing load that starts contact verification (handoff default: 0.32 Nm)")
    parser.add_argument("--observe-handoff-s", type=float, help="Hold the measured open-jaw pose for this duration at handoff, then end the run")
    parser.add_argument("--max-age-ms", type=float, default=350)
    parser.add_argument("--max-arm-observation-age-ms", type=float, default=150.,
                        help="Maximum time since the host received an armd state packet during execution (default: 150 ms)")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int, help="End after this many policy steps")
    budget.add_argument("--duration-s", type=float, help="Observe for this many seconds, independent of training horizon (execution default: 240)")
    parser.add_argument("--log", type=Path, required=True, help="New JSONL file with both raw and commanded actions")
    parser.add_argument("--execute", action="store_true", help="Attended real-arm servo control from the observation pose")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from grasping.config import load_config
    spec = load_config(args.spec)
    horizon = round(spec["task"]["policy_timeout_s"] * spec["timing"]["policy_hz"])
    steps = args.steps
    duration = args.duration_s
    if steps is None and duration is None:
        if args.execute:
            duration = 240.
        else:
            steps = horizon
    if not ((steps is None or steps > 0) and (duration is None or math.isfinite(duration) and duration > 0)
            and math.isfinite(args.max_age_ms) and args.max_age_ms > 0
            and math.isfinite(args.max_arm_observation_age_ms) and args.max_arm_observation_age_ms > 0
            and np.isfinite(args.origin).all() and args.model.is_absolute()):
        parser.error("Invalid run budget, frame age, world origin or remote model path")
    if args.board.startswith("-"):
        parser.error("Invalid SSH destination")
    client = ArmdClient(args.arm_url, timeout_sec=1.)
    schema_response = client.request("GET", "/api/v1/observation/schema")
    schema_response.raise_for_status()
    if args.execute:
        check_device_gripper_guard(schema_response.json())
    if spec["implementation"].get("pose_handoff"):
        control = HandoffTargets(spec, schema_response.json(), args.origin, args.preclose_descent_mm / 1000,
                                 request_steps=args.handoff_request_steps, observe_handoff_s=args.observe_handoff_s,
                                 contact_torque_nm=.32 if args.contact_torque_nm is None else args.contact_torque_nm)
    else:
        if (args.preclose_descent_mm != 0. or args.handoff_request_steps is not None or args.observe_handoff_s is not None
                or args.contact_torque_nm is not None):
            parser.error("Handoff options require a pose handoff policy")
        control = GraspTargets(spec, schema_response.json(), args.origin)
    wait_for_initial_feedback(client.get_observation)
    remote = ["env", "LD_LIBRARY_PATH=/usr/lib:/lib:/mnt/system/lib:/mnt/system/usr/lib:/mnt/system/usr/lib/3rd:/mnt/system/lib/3rd",
              "python3", "-u", str(Path(args.actor_dir) / "local_actor.py"), str(args.model),
              str(args.model.with_name("policy.json")), "--sync-state", "--state-time", args.state_time,
              "--origin", *map(str, args.origin)]
    command = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4",
               "-p", str(args.ssh_port), args.board, shlex.join(remote)]
    with args.log.open("x", buffering=1) as log, actor_pipe(command) as predict:
        policy = WristPolicy(control, predict, log, args.max_age_ms)
        if args.execute:
            runner = WristRunner(client, policy, fps=control.hz, servo_hz=50, max_steps=steps,
                                 max_seconds=duration if duration is not None else (steps + 1) / control.hz + 1,
                                 max_obs_age_s=args.max_arm_observation_age_ms / 1000,
                                 park=False, operator_present=True,
                                 stall_s=.4, action_units="rad", state_units="rad", client_id="isaac-wrist-servo")
            signal.signal(signal.SIGTERM, runner.handle_signal)
            signal.signal(signal.SIGINT, runner.handle_signal)
            result = runner.run()
            summary = result.to_dict()
            summary["max_arm_observation_age_ms"] = runner.max_obs_age_s * 1000
        else:
            # Read-only path: no WebSocket lease, torque command or servo sender.
            policy.wait_for_camera_history()
            times = []
            due = time.monotonic()
            deadline = due + duration if duration is not None else None
            k = 0
            while steps is None or k < steps:
                if deadline is not None and max(time.monotonic(), due) >= deadline:
                    break
                time.sleep(max(0., due - time.monotonic()))
                now = time.monotonic()
                times.append(now)
                measurement = client.get_observation()
                if not feedback_ok(measurement):
                    raise RuntimeError("Stale or invalid shadow telemetry")
                obs = {STATE_KEY: measurement.positions, "observation.effort": measurement.torques}
                if isinstance(control, HandoffTargets):
                    obs.update(gripper_feedback(measurement))
                if policy.select(obs, k, k / control.hz) is None:
                    break
                k += 1
                due = max(due + 1/control.hz, time.monotonic())
            summary = {"mode": "shadow", "steps": k,
                       "median_tick_ms": 1000 * statistics.median(np.diff(times)) if len(times) > 1 else None}
        summary.update(requested_steps=steps, requested_duration_s=duration,
                       accepted_decisions=policy.accepted, distinct_camera_frames=policy.unique_frames,
                       held_for_input=policy.held_for_input)
        if isinstance(control, HandoffTargets):
            summary["preclose_descent_mm"] = args.preclose_descent_mm
            summary["handoff_request_steps"] = control.request_steps
            summary["handoff_request_threshold"] = control.impl["pose_handoff"]["request_threshold"]
            summary["observe_handoff_s"] = control.observe_handoff_s
            summary["contact_torque_nm"] = control.contact_torque_nm
            summary["final_phase"] = control.phase
        print(json.dumps({"summary": summary}), file=log)
        print(json.dumps(summary))
        if args.execute and not result.ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
