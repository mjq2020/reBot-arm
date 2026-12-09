"""Supervise the deployed wrist policy on the SG2002 using one local armd lease."""

import argparse
from collections import deque
from contextlib import closing, contextmanager
import fcntl
from http.client import HTTPConnection, HTTPException
import json
import logging
from logging.handlers import RotatingFileHandler
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

# The executable contains this module as CPython bytecode. Both entry points
# use the SDK, workers, native libraries and settings beside their release.
ARCHIVE = getattr(__loader__, "archive", None)
ENTRY = Path(ARCHIVE or __file__).resolve()
ROOT = ENTRY.parent
if ARCHIVE:
    sys.path.insert(0, str(ROOT))

from rebot.client import ArmdClient, ArmSession, ArmStatus
from rebot.errors import ArmdError, ArmConnectionError
from board_geometry import Geometry, add, sub, scale, clip
from board_watch import publish
from board_services import ensure_camera, ensure_controller
from closing_contact import ClosingContact
from launch_profile import MODELS, installed_models, load_profile, profile_summary
from policy_observation import policy_state

STATE = Path("/userdata/rebot-grasp/loop-state")
STATUS = Path("/tmp/isaac-grasp-status.json")
LOCK = Path("/tmp/isaac-grasp-loop.lock")
ACTIVE = Path("/tmp/isaac-grasp-active.json")
START_LOG = Path("/tmp/isaac-grasp-start.log")
MODEL = ROOT / "wrist.cvimodel"
CLIENT = "isaac-board-loop"
APPROACH_STALL_S = 0.4
quit_event = threading.Event()
event_lock = threading.Lock()
park_on_exit = False
hold_requested = False


def shutdown_signal(sig, frame):
    global park_on_exit, hold_requested
    if sig == signal.SIGINT:
        hold_requested = True
    elif park_on_exit or hold_requested:
        return  # A second normal stop joins the park already in progress.
    else:
        park_on_exit = True
    quit_event.set()


class Interlock(Exception):
    """Motion needs a physical check or an explicit new start."""


class VerticalDrift(Interlock):
    def __init__(self, action_id, lateral, limit):
        super().__init__(f"Vertical path drift {1000*lateral:.3f} mm exceeds {1000*limit:.1f} mm")
        self.action_id = action_id


def write_json(path, data, durable=False):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(data, f, allow_nan=False)
        f.flush()
        if durable:
            os.fsync(f.fileno())
    tmp.replace(path)
    if durable:
        sync_directory(path.parent)


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def event(phase, **data):
    record = dict(phase=phase, time=time.time(), pid=os.getpid(), **data)
    with event_lock:
        write_json(STATUS, record)
        logging.info(json.dumps(record))
        publish(record)


def wait(seconds):
    if quit_event.wait(max(0.0, seconds)):
        raise KeyboardInterrupt()


def distance(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


@contextmanager
def predictor(model=MODEL):
    proc = subprocess.Popen(
        [sys.executable, "-u", str(ROOT / "board_predict.py"), str(model)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        start_new_session=True,
    )

    def receive(timeout):
        if not select.select([proc.stdout], [], [], timeout)[0]:
            raise TimeoutError("Board inference timed out")
        line = proc.stdout.readline()
        if not line:
            raise ConnectionError("Board inference disconnected")
        return line

    def predict(state):
        proc.stdin.write(state.hex().encode() + b"\n")
        proc.stdin.flush()
        return json.loads(receive(0.4))

    try:
        if receive(10).strip() != b"READY":
            raise RuntimeError("Board inference did not initialize")
        yield predict
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        finally:
            # Also reap the camera when the inference worker itself died first.
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            proc.stdout.close()


def observation_data(o):
    return dict(
        positions=o.positions,
        velocities=o.velocities,
        feedback_valid=o.feedback_valid,
        fault=o.fault,
        feedback_age_ms=o.feedback_age_ms,
        gripper={"opening_m": o.gripper.opening_m},
        tcp={"xyz_m": o.tcp.xyz_m, "quat_wxyz": o.tcp.quat_wxyz},
    )


class CoolingDue(Exception):
    pass


class ThermalGuard:
    trip_c = 60.0
    resume_c = 55.0
    rest_s = 180.0

    def __init__(self, path, boot, clock=time.monotonic):
        self.path, self.boot, self.clock = path, boot, clock
        self.data = json.loads(path.read_text()) if path.exists() else {}
        if self.data and (
            self.data.get("mode") not in ("parking", "cooling", "ready")
            or not math.isfinite(self.data["at"])
        ):
            raise Interlock("Invalid motor duty-cycle record")

    def set(self, mode, **fields):
        self.data = dict(boot=self.boot, mode=mode, at=self.clock(), **fields)
        write_json(self.path, self.data, durable=True)

    def guard(self, temperatures=None):
        if self.data.get("mode") in ("cooling", "parking"):
            raise CoolingDue()
        if temperatures is not None:
            peak = self.peak(temperatures)
            if peak >= self.trip_c:
                self.set("parking", temperatures=temperatures)
                event("temperature_limit", motor=temperatures.index(peak) + 1, temperatures=temperatures)
                raise CoolingDue()

    @staticmethod
    def peak(temperatures):
        if len(temperatures) != 7 or not all(
            isinstance(v, (float, int)) and math.isfinite(v) for v in temperatures
        ):
            raise TimeoutError("Seven valid motor temperatures required")
        return max(temperatures)

    def can_resume(self, temperatures):
        return self.rest_remaining() == 0 and self.peak(temperatures) < self.resume_c

    def rest_remaining(self):
        if self.data.get("boot") != self.boot or self.data.get("mode") != "cooling":
            return self.rest_s
        return max(0.0, self.rest_s - (self.clock() - self.data["at"]))


def motor_feedback_valid(obs):
    ages = obs.get("feedback_age_ms") or []
    return (obs.get("feedback_valid") and len(ages) == 7 and
            all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in ages))


def parked(obs, schema):
    return (
        obs["safety_state"] == "Idle"
        and obs["enable_state"] == "Disabled"
        and not obs["is_torqued"]
        and not obs["disable_pending"]
        and not obs["fault"]
        and motor_feedback_valid(obs)
        and obs["motor_errors"] == [None] * 7
        and len(obs["positions"]) == 7
        and distance(obs["positions"][:6], schema["home_positions"][:6]) < 0.02
    )


class ApproachServo:
    """Own the servo stream until the policy relinquishes the arm for handoff."""

    period = 0.020
    stall_s = APPROACH_STALL_S

    def __init__(self, loop, read_sample):
        self.loop = loop
        self.read_sample = read_sample
        self.lock = threading.Condition()
        self.done = threading.Event()
        self.error = None
        self.sample = self.read_sample()
        self.check_sample(self.sample[1])
        self.segment = None
        self.hold = None
        self.last_frame = None
        self.last_frame_at = None
        self.max_speeds = [lim["max_velocity"] for lim in loop.schema["limits"]]
        if len(self.max_speeds) != 7 or not all(math.isfinite(v) and v > 0 for v in self.max_speeds):
            raise ValueError("Seven positive joint velocity limits required")
        self.updated = time.monotonic()
        self.frames = self.long_gaps = 0
        self.targets = self.late_targets = 0
        self.max_gap = 0.
        self.active_frames = 0
        self.active_intervals = 0
        self.active_seconds = self.read_seconds = self.send_seconds = 0.
        self.feedback_reads = 0
        self.last_sent = None
        self.thread = threading.Thread(target=self.run, name="approach-servo")
        self.receiver = threading.Thread(target=self.read_feedback, name="approach-feedback")

    def __enter__(self):
        self.thread.start()
        self.receiver.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        with self.lock:
            self.done.set()
            self.lock.notify_all()
        self.thread.join()  # No servo call may overlap stop, set-down or the next lease.
        self.receiver.join()
        if self.error is not None:
            raise self.error

    def feedback(self):
        with self.lock:
            if self.error is not None:
                raise self.error
            received, obs = self.sample
            return self.loop.s.generated_at(received, obs), obs

    def check_sample(self, o):
        if o.epoch_id != self.loop.last_epoch or not self.loop.opened(o):
            raise Interlock("Servo lost its control epoch or verified open jaw")

    def fail(self, exc):
        with self.lock:
            if self.error is None:
                self.error = exc
            self.done.set()
            self.lock.notify_all()

    def read_feedback(self):
        try:
            while not self.done.is_set():
                started = time.monotonic()
                sample = self.read_sample()
                self.check_sample(sample[1])
                with self.lock:
                    self.sample = sample
                    self.read_seconds += time.monotonic() - started
                    self.feedback_reads += 1
                    self.lock.notify_all()
                # One snapshot request at a time. Keep enough board CPU for
                # inference and the CAN loop, even when a GET returns immediately.
                self.done.wait(max(0., started + 0.060 - time.monotonic()))
        except BaseException as exc:
            self.fail(exc)

    def set_target(self, target, valid_until=None):
        with self.lock:
            if self.error is not None:
                raise self.error
            if target is None:
                self.segment = None  # Explicit model stop.
                self.updated = time.monotonic()
                return False
            commanded = self.sample[1].commanded_positions
            start = self.last_frame if self.last_frame is not None else commanded
            self.loop.geometry.check_path(commanded, target)
            if start != commanded:
                self.loop.geometry.check_path(start, target)
            now = time.monotonic()
            if now > valid_until or now - self.loop.s.generated_at(*self.sample) >= self.stall_s:
                # An expired replacement neither rewinds the arm nor extends the
                # lifetime of the previous bounded target.
                self.late_targets += 1
                return False
            duration = max(1. / self.loop.c["hz"],
                           max(abs(b - a) / speed for a, b, speed in zip(start, target, self.max_speeds)))
            began = now if self.last_frame_at is None else max(self.last_frame_at, now - self.period)
            self.segment = (start, list(target), began, duration)
            self.hold = None
            self.updated = now
            self.targets += 1
            return True

    def timing(self):
        with self.lock:
            received, obs = self.sample
            generated = self.loop.s.generated_at(received, obs)
            count = max(self.active_frames, 1)
            return dict(servo_frames=self.frames, targets_published=self.targets, targets_expired=self.late_targets,
                        servo_max_gap_ms=round(1000*self.max_gap, 1),
                        servo_gaps_over_200ms=self.long_gaps,
                        active_send_hz=round(self.active_intervals / self.active_seconds, 1) if self.active_seconds else None,
                        feedback_read_mean_ms=round(1000 * self.read_seconds / max(1, self.feedback_reads), 1),
                        socket_send_mean_ms=round(1000 * self.send_seconds / count, 1),
                        feedback_received_at=received,
                        feedback_generated_at=generated, armd_timestamp=obs.timestamp,
                        feedback_transport_ms=round(1000 * (received - generated), 1),
                        sent_at=self.last_sent[0] if self.last_sent else None,
                        sent_rad=self.last_sent[1] if self.last_sent else None,
                        commanded_rad=obs.commanded_positions, measured_rad=obs.positions,
                        motion_limit=obs.motion_limit)

    def run(self):
        next_tick = time.monotonic()
        previous_send = None
        previous_active = False
        consumed_stamp = None
        uses = 0
        try:
            while not self.done.is_set():
                with self.lock:
                    # At most two 50 Hz ticks per controller observation. Neither
                    # a blocked reader nor a slow send can build up a frame queue.
                    self.lock.wait_for(lambda: self.done.is_set() or uses < 2 or self.sample[0] != consumed_stamp)
                    if self.done.is_set():
                        break
                    stamp, o = self.sample
                    uses = uses + 1 if stamp == consumed_stamp else 1
                    consumed_stamp = stamp
                    now = time.monotonic()
                    if now - self.loop.s.generated_at(stamp, o) >= self.stall_s:
                        # Old packets can still arrive regularly on a busy board.
                        # Do not transmit their pose as a hold or extend a prior target.
                        self.segment = self.hold = self.last_frame = self.last_frame_at = None
                        previous_active = False
                        continue
                    expired = now - self.updated >= self.stall_s
                    if expired:
                        self.segment = None
                    active = self.segment is not None
                    if self.segment is None:
                        new_hold = self.hold is None
                        if new_hold:
                            self.hold = list(o.positions)
                        # On producer stall issue a measured hold once, then let armd expire the stream.
                        frame = self.hold if new_hold or not expired else None
                    else:
                        start, target, began, duration = self.segment
                        fraction = clip((now - began) / duration, 0., 1.)
                        frame = add(start, scale(sub(target, start), fraction))
                        new_hold = False
                    if frame is not None:
                        self.last_frame = frame  # Only this thread writes frames to the SDK.
                        self.last_frame_at = now
                if new_hold:
                    self.loop.geometry.check_path(o.commanded_positions, frame)
                if frame is not None and not self.done.is_set():
                    if not self.loop.s.has_lease or self.loop.s.epoch_id != o.epoch_id:
                        raise Interlock("Control lease or epoch changed before servo send")
                    sending = time.monotonic()
                    self.loop.s.servo(frame)
                    sent = time.monotonic()
                    with self.lock:
                        self.last_sent = (sent, frame)
                        if active:
                            self.active_frames += 1
                            self.send_seconds += sent - sending
                            if previous_active:
                                self.active_intervals += 1
                                self.active_seconds += sent - previous_send
                        if previous_send is not None:
                            gap = sent - previous_send
                            self.max_gap = max(self.max_gap, gap)
                            self.long_gaps += int(gap > 0.200)
                        self.frames += 1
                    previous_send = sent
                previous_active = active and frame is not None
                # If feedback or send already consumed a period, begin the next
                # iteration immediately. Never replay missed ticks in a burst.
                next_tick = max(next_tick + self.period, time.monotonic())
                self.done.wait(max(0., next_tick - time.monotonic()))
        except BaseException as exc:
            self.fail(exc)


class Loop:
    last_snapshot_timestamp = -math.inf

    def __init__(self, schema, config, manifest):
        self.schema, self.c, self.manifest = schema, config, manifest
        self.geometry = Geometry(config, schema)
        self.observation = [
            (v - off) / s
            for v, off, s in zip(config["observation"], self.geometry.offset, self.geometry.sign)
        ]
        policy = schema["gripper_policy"]
        self.guard = policy["closing_guard"]
        self.jaw = sorted(policy["jaw_opening"]["points"], key=lambda p: p[1])
        if (
            len(self.jaw) != 2
            or not self.jaw[0][1] == 0 < config["open_m"] <= self.jaw[1][1]
            or not 0 < self.guard["release_opening_m"] <= config["open_m"]
            or self.guard["trip_torque_nm"] <= 0
        ):
            raise ValueError("Unexpected B601-DM gripper calibration")
        self.open_angle = self.angle(config["open_m"])
        self.close_sign = math.copysign(1.0, self.jaw[0][0] - self.jaw[1][0])
        self.s = None
        self.last_read_stamp = None
        self.sample_reused = False
        self.boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        self.marker = STATE / "support.json"
        self.owned = False
        self.last_epoch = None
        self.thermal = ThermalGuard(STATE / "duty.json", self.boot)
        self.parking = False

    def angle(self, width):
        (a, x), (b, y) = self.jaw
        return a + (b - a) * clip((width - x) / (y - x), 0.0, 1.0)

    def mark(self, point):
        write_json(self.marker, dict(boot=self.boot, xyz=point, model=self.c["model_sha256"]), durable=True)

    def recorded_support(self):
        mark = json.loads(self.marker.read_text())
        xyz = mark.get("xyz") if isinstance(mark, dict) else None
        if (not isinstance(xyz, list) or len(xyz) != 3
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in xyz)
                or mark.get("boot") != self.boot or mark.get("model") != self.c["model_sha256"]):
            raise Interlock("Invalid set-down record for this boot and model")
        return xyz

    def read(self, operational=True):
        return self.read_timed(operational)[1]

    def read_snapshot(self, connection):
        wait(0)
        self.thermal.guard()
        received, record = self.s.snapshot(connection)
        if not self.s.has_lease or record.get("lease_holder") != self.s.client_id:
            raise Interlock("Snapshot no longer confirms the active control lease")
        obs = ArmStatus.from_dict(record)
        self.validate_feedback(obs, record.get("motor_errors"), operational=True)
        if obs.epoch_id != self.last_epoch:
            raise Interlock("Control epoch changed during approach")
        if obs.timestamp <= self.last_snapshot_timestamp:
            raise TimeoutError("armd snapshot clock did not advance")
        self.s.accept_snapshot(received, obs, record["motor_errors"])
        self.last_snapshot_timestamp = obs.timestamp
        return received, obs

    def read_timed(self, operational=True, *, allow_repeat=False):
        wait(0)
        if not self.parking:
            self.thermal.guard()
        pair = self.s.latest_observation_timed()
        # Two servo frames can share one observation. When the
        # reader stops delivering packets, wait on the SDK instead of sending on
        # its cached value. Motor feedback validity comes from armd.
        if not pair or (pair[0] == self.last_read_stamp and (not allow_repeat or self.sample_reused)):
            self.s.wait_for_observation()
            pair = self.s.latest_observation_timed()
        # After switching back to the command socket, queued observations
        # from before the last direct snapshot cannot authorize the next action.
        deadline = time.monotonic() + 1.5
        while pair and self.last_snapshot_timestamp != -math.inf and pair[1].timestamp <= self.last_snapshot_timestamp:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Waiting for post-approach telemetry")
            self.s.wait_for_observation(timeout=remaining)
            pair = self.s.latest_observation_timed()
        if not self.s.has_lease or not pair:
            raise ArmConnectionError("Control lease or telemetry unavailable")
        self.sample_reused = pair[0] == self.last_read_stamp
        self.last_read_stamp = pair[0]
        self.validate_feedback(pair[1], self.s.motor_errors, operational)
        return pair

    def validate_feedback(self, o, motor_errors, operational):
        if (o.gripper_zero or {}).get("state") == "index_unresolved":
            if not operational and not self.owned and not o.is_torqued and not o.fault:
                raise TimeoutError("Waiting for armd to verify the J7 encoder reference")
            raise Interlock(f"J7 encoder index unresolved; enable={o.enable_state}, fault={o.fault}")
        arrays = (
            o.positions,
            o.commanded_positions,
            o.velocities,
            o.torques,
            o.temperatures,
            o.feedback_age_ms,
        )
        if (
            not o.feedback_valid
            or any(
                len(a) != 7 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in a)
                for a in arrays
            )
            or min(o.feedback_age_ms) < 0
        ):
            raise TimeoutError("armd reports invalid or incomplete motor feedback")
        if (
            o.e_stopped
            and o.fault_code != "WATCHDOG_TIMEOUT"
            or (o.fault and o.fault_code != "WATCHDOG_TIMEOUT")
            or (o.collision or {}).get("active")
            or motor_errors != [None] * 7
            or o.disable_pending
            or (o.gripper_zero or {}).get("state") != "ok"
            or (self.parking and max(o.temperatures) > 62)
            or any(abs(v) > cap for v, cap in zip(o.torques, [20, 20, 20, 7, 7, 7, 1.0]))
            # Before the first enable/adoption armd's remembered targets may be cold defaults.
            or (not (not operational and not self.owned and o.safety_state == "Idle" and not o.is_torqued
                     and o.enable_state in ("Disabled", "Unknown"))
                and distance(o.positions, o.commanded_positions) > 0.14)
        ):
            raise Interlock(f"Arm interlock: {o.safety_state}, {o.fault}, enable={o.enable_state}, "
                            f"J7={(o.gripper_zero or {}).get('state')}, temperatures={o.temperatures}")
        if not self.parking:
            self.thermal.guard(o.temperatures)
        if (
            not o.tcp
            or not o.gripper
            or o.gripper.opening_m is None
            or not math.isfinite(o.gripper.opening_m)
        ):
            raise ValueError("Missing TCP or gripper feedback")
        if operational and (
            o.fault or not o.is_operational or not o.is_torqued or o.enable_state != "Enabled"
        ):
            if o.fault_code == "WATCHDOG_TIMEOUT":
                raise ConnectionError("Communication watchdog")
            raise Interlock("Arm was disabled or stopped")

    def opened(self, o):
        return (
            o.gripper.opening_m >= self.guard["release_opening_m"]
            and not o.gripper.stalled
            and abs(o.torques[6]) < self.guard["trip_torque_nm"]
        )

    def settle(self, predicate, timeout=3.0, duration=0.25):
        deadline = time.monotonic() + timeout
        first = None
        while time.monotonic() < deadline:
            o = self.read()
            first = (first if first is not None else o.timestamp) if predicate(o) else None
            if first is not None and o.timestamp - first >= duration:
                return o
            wait(0.025)
        raise TimeoutError("Measured pose or aperture did not settle")

    def jog(self, target, open_required=False, support=None, startup_leg=None):
        o = self.read()
        delta = [abs(x - y) for x, y in zip(o.positions, target)]
        opening = support is not None and at_surface(o, support) and max(delta[:6]) < 0.012 and target[6] == self.open_angle
        returning = open_required and target == self.observation + [self.open_angle] and self.opened(o)
        to_support = startup_leg == "support"
        if startup_leg and not (to_support or (startup_leg == "observation" and returning)):
            raise Interlock("Invalid startup destination or aperture")
        if to_support and (target[:6] != self.schema["home_positions"][:6]
                           or abs(target[6] - o.commanded_positions[6]) > 0.012 or delta[6] > 0.035
                           or not self.starting_aperture(o) or self.marker.exists()):
            raise Interlock("Return to support requires an unchanged unloaded jaw")
        if not (opening or returning or to_support) and (max(delta[:6]) > 0.18 or delta[6] > 0.60):
            raise Interlock("Unexpected waypoint distance")
        for q in (o.positions, o.commanded_positions):
            if startup_leg:
                try:
                    self.geometry.check_transfer(q, target)
                except ValueError as exc:
                    raise Interlock(f"Joint transfer rejected: {exc}") from exc
            else:
                self.geometry.check_path(q, target, 101)
                if returning and self.return_clearance(q, target) < 0.040:
                    raise Interlock("Insufficient clearance on the return path")
        if startup_leg:
            fresh = self.read()
            if (fresh.epoch_id != o.epoch_id or fresh.safety_state != "Armed"
                    or max(map(abs, fresh.velocities)) >= 0.04
                    or distance(fresh.positions, o.positions) >= 0.012
                    or distance(fresh.commanded_positions, o.commanded_positions) >= 0.012
                    or (returning and not self.opened(fresh))
                    or (to_support and self.starting_aperture(fresh) != self.starting_aperture(o))):
                raise Interlock("Starting hold changed while checking joint transfer")
        duration = max(0.7, 2 * max(delta[:6]) / 0.15, 2 * delta[6] / 0.4)
        self.s.move_to(target, duration=duration, wait=False)

        def arrived(obs):
            if open_required and not self.opened(obs):
                raise Interlock("Lost verified open jaw during return")
            if startup_leg:
                try:
                    self.geometry.check_transfer_pose(obs.positions)
                except ValueError as exc:
                    raise Interlock(f"Left transfer workspace: {exc}") from exc
            elif returning and self.geometry.clearance(obs.positions) < 0.040:
                raise Interlock("Lost return path clearance")
            if to_support and (not self.starting_aperture(obs) or abs(obs.positions[6] - target[6]) > 0.035
                               or obs.gripper_zero.get("encoder_turns") != o.gripper_zero.get("encoder_turns")):
                raise Interlock("Gripper feedback changed during the return to support")
            if support is not None and (
                not at_surface(obs, support) or abs(obs.torques[6]) > 0.55 or obs.gripper.stalled
            ):
                raise Interlock("Unexpected contact or motion during release")
            return (
                obs.safety_state == "Armed"
                and distance(obs.positions[:6], target[:6]) < 0.012
                and abs(obs.positions[6] - target[6]) < 0.035
            )

        self.settle(arrived, duration + 4, 0.12)

    def open_at(self, xyz, *, from_closed=False):
        o = self.settle(lambda o: at_surface(o, xyz) and max(map(abs, o.velocities[:6])) < 0.04)
        if from_closed and (self.starting_aperture(o) != "closed" or self.marker.exists()):
            raise Interlock("Closed reference lost before opening")
        self.jog(o.positions[:6] + [self.open_angle], support=xyz)
        self.settle(lambda o: at_surface(o, xyz) and self.opened(o))

    def vertical(self, xyz, *, open_required=False, retreat=False, settle_s=0.30, tolerance=0.0015):
        initial = self.read()
        start, rot = self.geometry.fk(initial.positions)
        # armd follows one Cartesian path at its control rate and holds its J7 setpoint.
        # On B601-DM the upward setpoint can outrun measured joint motion,
        # particularly during the low, open-jaw retreat.
        speed = 0.015 if xyz[2] < start[2] else 0.010
        if retreat:
            if not open_required or not self.opened(initial):
                raise Interlock("Open jaw required before vertical retreat")
            speed = 0.005
        lateral_limit = 0.005 if retreat else 0.008

        def arrived(o):
            nonlocal terminal_at
            if open_required and not self.opened(o):
                raise Interlock("Gripper changed during open-jaw motion")
            if self.geometry.clearance(o.positions) < self.geometry.floor:
                raise Interlock("Lost vertical path floor clearance")
            action = o.action
            lateral = math.dist(o.tcp.xyz_m[:2], xyz[:2])
            if lateral > lateral_limit:
                drift = VerticalDrift(action_id, lateral, lateral_limit)
                if action and action.id == action_id and action.state == "running":
                    raise drift
                raise Interlock(str(drift))
            if not action or action.id < action_id:
                return False
            if action.id != action_id:
                raise Interlock("Cartesian action was replaced")
            if action.state == "cancelled":
                raise Interlock(f"Cartesian action cancelled: {action.code} {action.message}")
            if action.state == "failed":
                raise RuntimeError(f"Cartesian action {action.state}: {action.code} {action.message}")
            if action.state != "done":
                return False
            if terminal_at is None:
                terminal_at = o.timestamp
            error = math.dist(o.tcp.xyz_m, xyz)
            if error >= tolerance and o.timestamp - terminal_at > 1.5:
                raise TimeoutError(f"Cartesian endpoint error {1000 * error:.1f} mm: measured={o.tcp.xyz_m}, target={xyz}")
            return o.safety_state == "Armed" and error < tolerance and max(map(abs, o.velocities[:6])) < 0.04

        o = initial
        for attempt in range(2):
            pos, _ = self.geometry.fk(o.positions)
            if math.dist(pos[:2], xyz[:2]) > 0.006 or abs(pos[2] - xyz[2]) > 0.085:
                raise Interlock("Position outside the recorded vertical path")
            if self.geometry.clearance(o.positions) + min(0.0, xyz[2] - pos[2]) < self.geometry.floor + 0.001:
                raise Interlock("Vertical trajectory would reach workspace floor")
            ack = self.s.command("/api/v1/action/move_to", dict(
                position=xyz, orientation={"quat": rot}, speed={"linear": speed, "angular": 0.5},
            ))
            action_id = ack.get("action_id")
            if type(action_id) is not int:
                raise RuntimeError("Missing Cartesian action acknowledgement")
            if attempt:
                event("vertical_retry", stopped_action=o.action.id, action_id=action_id, target=xyz)
            terminal_at = None
            try:
                self.settle(arrived, 2 * ack["expected_duration_s"] + 5, settle_s)
                return
            except VerticalDrift as drift:
                try:
                    self.s.stop()
                    if attempt or self.parking:
                        raise
                    o = self.wait_vertical_retry(drift, initial, xyz, open_required, lateral_limit, tolerance)
                except (ArmdError, OSError, RuntimeError, ValueError) as exc:
                    raise Interlock(f"Could not verify stopped vertical motion: {exc}") from exc

    def wait_vertical_retry(self, drift, initial, xyz, open_required, lateral_limit, tolerance):
        # Keep the lease and the original XY, height interval and jaw reference during the pause.
        resume_at = time.monotonic() + 5
        event("vertical_retry_wait", action_id=drift.action_id, seconds=5, error=str(drift), target=xyz)
        low, high = sorted((initial.tcp.xyz_m[2], xyz[2]))
        loaded_lift = not open_required and xyz[2] > initial.tcp.xyz_m[2]
        if not open_required:
            support = self.recorded_support()
            if (math.dist(support[:2], xyz[:2]) > 0.006
                    or not support[2] - 0.003 <= low <= high <= support[2] + self.c["lift"] + 0.009):
                raise Interlock("Cannot verify saved set-down path after drift")

        def ready(o):
            if o.epoch_id != initial.epoch_id or not o.action or o.action.id != drift.action_id:
                raise Interlock("Control epoch or action changed during vertical hold")
            if o.action.state == "failed" or (o.action.state == "cancelled" and o.action.code != "STOPPED"):
                raise Interlock("Vertical action interrupted by another cause")
            if (self.geometry.clearance(o.positions) < self.geometry.floor
                    or not low - tolerance <= o.tcp.xyz_m[2] <= high + tolerance):
                raise Interlock("Arm left the recorded height interval or workspace during vertical hold")
            if open_required:
                if not self.opened(o):
                    raise Interlock("Lost open jaw during vertical hold")
            elif abs(o.gripper.opening_m - initial.gripper.opening_m) > 0.0005:
                raise Interlock("Gripper aperture changed during loaded vertical hold")
            holding = not loaded_lift or self.close_sign * o.torques[6] >= max(
                0.16, self.schema["gripper_policy"]["holding_torque_nm"]
            )
            return (time.monotonic() >= resume_at and holding and o.safety_state == "Armed"
                    and o.action.state in ("cancelled", "done") and max(map(abs, o.velocities)) < 0.04
                    and math.dist(o.tcp.xyz_m[:2], xyz[:2]) <= min(lateral_limit, 0.006))

        return self.settle(ready, timeout=8.0, duration=0.25)

    def await_enable(self):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            o = self.read(operational=False)
            if o.is_operational and o.is_torqued and o.enable_state == "Enabled":
                return
            wait(0.025)
        raise TimeoutError("Enable not confirmed")

    def move_reference_width(self, parked, width):
        """Measure an unloaded J7 stroke while the arm holds its supported pose."""
        if (distance(parked.positions[:6], self.schema["home_positions"][:6]) >= 0.02
                or self.marker.exists() or abs(parked.torques[6]) >= self.guard["trip_torque_nm"]):
            raise Interlock("J7 reference motion requires unloaded jaws at support")
        initial = self.read()
        policy = self.schema["gripper_policy"]
        origin = initial.gripper.opening_m
        best = origin
        direction = 1 if width > origin else -1
        fraction = (self.angle(width) - policy["closed_rad"]) / (policy["open_rad"] - policy["closed_rad"])
        ack = self.s.command("/api/v1/action/gripper", {"command": "move", "fraction": fraction, "speed": 0.08})
        began = time.monotonic()
        end = began + ack["expected_duration_s"] + 5
        settled_since = None
        while True:
            o = self.read()
            now = time.monotonic()
            gap = o.gripper.opening_m
            slip = distance(o.positions[:6], parked.positions[:6])
            retreat = -direction * (gap - best)
            overshoot = direction * (gap - width)
            violations = [name for name, tripped in (
                ("arm_joint_drift", slip > 0.012),
                ("tcp_drift", not at_surface(o, parked.tcp.xyz_m)),
                ("encoder_index_changed", o.gripper_zero.get("encoder_turns") != parked.gripper_zero["encoder_turns"]),
                ("jaw_torque", abs(o.torques[6]) > 0.45),
                ("reverse_travel", retreat > 0.0006),
                ("overshoot", overshoot > 0.0008),
                ("stall", o.gripper.stalled and (not initial.gripper.stalled or now - began > 0.8)),
            ) if tripped]
            if violations:
                event("gripper_reference_trip", reasons=violations, target_mm=width * 1000,
                      opening_mm=gap * 1000, torque_nm=o.torques[6], arm_drift_rad=slip,
                      reverse_mm=retreat * 1000, overshoot_mm=overshoot * 1000,
                      support_xyz=parked.tcp.xyz_m, actual_xyz=o.tcp.xyz_m)
                raise Interlock(f"Unexpected load or displacement during J7 free travel: {', '.join(violations)}")
            if direction * (gap - best) > 0:
                best = gap
            a = o.action
            if a and a.id >= ack["action_id"]:
                if a.id != ack["action_id"] or a.state in ("cancelled", "failed"):
                    raise Interlock(f"J7 verification action interrupted: {a.state}, {a.code}")
                if a.state == "done":
                    if abs(gap - width) >= 0.0006 or o.gripper.stalled:
                        raise Interlock("J7 did not reach the measured verification aperture")
                    if max(map(abs, o.velocities)) < 0.04:
                        if settled_since is None:
                            settled_since = o.timestamp
                        if o.timestamp - settled_since >= 0.20:
                            event("gripper_reference_at_width", target_mm=width * 1000, opening_mm=gap * 1000)
                            return
                    else:
                        settled_since = None
            if now >= end:
                raise Interlock("J7 free travel verification timed out")
            wait(0.025)

    def verify_parked_gripper(self, parked):
        """Verify the indexed aperture with measured free travel at the supported pose."""
        axes = list(parked.positions[:6])
        policy = self.schema["gripper_policy"]
        start = parked.gripper.opening_m
        turns = parked.gripper_zero["encoder_turns"]
        from_open = abs(parked.positions[6] - self.open_angle) < 0.02 and self.opened(parked)
        from_closed = abs(parked.positions[6] - policy["closed_rad"]) < 0.10 and start <= 0.002
        if (distance(axes, self.schema["home_positions"][:6]) >= 0.02 or self.marker.exists()
                or not (from_open or from_closed) or abs(parked.torques[6]) >= self.guard["trip_torque_nm"]):
            raise Interlock("Indexed J7 requires an unloaded, verified supported starting aperture")
        # Both starts open away from the closed stop. At the usual open park the entire
        # check stays at or above the working aperture; leave room below the open stop.
        first = self.c["open_m"] + 0.003 if from_open else 0.010
        if first > self.jaw[-1][1] - 0.003:
            raise Interlock("Insufficient open-side calibration margin for J7 verification")
        event("gripper_reference_check", encoder_turns=turns, opening_mm=1000 * start)
        try:
            for width in (first, self.c["open_m"]):
                self.move_reference_width(parked, width)
            o = self.settle(lambda o: self.opened(o) and abs(o.positions[6] - self.open_angle) < 0.035
                            and distance(o.positions[:6], axes) < 0.012)
        except BaseException as exc:
            # motion/stop may keep pushing a deflected finger. The firmware checks the
            # support pose before it will remove torque; never continue the grasp here.
            try:
                self.s.stop()
            except ArmdError:
                pass
            for attempt in range(6):
                try:
                    self.s.torque(False)
                    break
                except ArmdError:
                    if attempt == 5:
                        raise Interlock("J7 verification stopped; torque-off was not confirmed") from exc
                    time.sleep(0.1)
            if isinstance(exc, (KeyboardInterrupt, CoolingDue)):
                raise
            raise Interlock(f"J7 verification stopped at support: {exc}") from exc
        event("gripper_reference_verified", encoder_turns=turns, intermediate_mm=1000 * first,
              opening_mm=1000 * o.gripper.opening_m)

    def starting_aperture(self, o):
        closed = self.schema["gripper_policy"]["closed_rad"]
        if self.opened(o):
            return "open"
        if (not o.gripper.stalled and 0 <= o.gripper.opening_m <= 0.002
                and abs(o.positions[6] - closed) < 0.10
                and abs(o.torques[6]) < self.guard["trip_torque_nm"]):
            return "closed"
        return None

    def startup_route(self, o, indexed, *, for_park=False):
        """Plan support and observation transfers, or a vertical exit from a low open hold."""
        aperture = self.starting_aperture(o)
        if self.marker.exists() or not aperture:
            raise Interlock("Startup requires a released jaw or unloaded closed reference and no saved load")
        if indexed and aperture == "open" and abs(o.positions[6] - self.open_angle) >= 0.02:
            raise Interlock("Indexed J7 is outside its verified starting aperture")
        starts = [o.positions]
        if o.is_torqued:
            starts.append(o.commanded_positions)
        home = self.schema["home_positions"][:6] + [starts[-1][6]]
        goal = self.observation + [self.open_angle]
        try:
            if not for_park:
                self.geometry.check_transfer(home[:6] + [self.open_angle], goal)
            # An open jaw interrupted near the table first retreats straight up. The
            # actual six-axis pose at the end of that Cartesian leg is replanned below.
            clearance = min(self.geometry.check_transfer_pose(q, min_height=self.geometry.floor) for q in starts)
            if clearance < 0.040 and aperture == "open":
                rise = 0.065 - clearance
                for q in starts:
                    self.geometry.check_transfer_joints(q)
                    self.geometry.check_transfer_pose(q, rise=rise, min_height=self.geometry.floor)
                return "vertical_retreat", rise
            for q in starts:
                self.geometry.check_transfer(q, home)
        except ValueError as exc:
            raise Interlock(f"No startup route via support: {exc}") from exc
        return "via_support", 0.0

    def start_from_pose(self, initial, *, for_park=False):
        def stationary(o):
            return (not o.fault and max(map(abs, o.velocities)) < 0.04
                    and ((o.is_torqued and (o.safety_state, o.enable_state) == ("Armed", "Enabled"))
                         or (not o.is_torqued and o.safety_state == "Idle" and
                             (o.enable_state == "Disabled" or (o.enable_state == "Unknown" and self.opened(o))))))

        if not stationary(initial):
            raise Interlock("Startup requires confirmed stationary motor feedback and an open jaw for a powered hold")
        turns = initial.gripper_zero["encoder_turns"]
        indexed = bool(turns)
        if not initial.is_torqued:
            self.startup_route(initial, indexed, for_park=for_park)
            adopting = initial.enable_state == "Unknown"
            began = time.monotonic()
            while True:
                fresh = self.read(operational=False)
                if (not stationary(fresh) or fresh.is_torqued or fresh.enable_state != initial.enable_state
                        or fresh.epoch_id != initial.epoch_id or fresh.gripper_zero["encoder_turns"] != turns
                        or self.marker.exists() or self.starting_aperture(fresh) != self.starting_aperture(initial)
                        or distance(fresh.positions, initial.positions) >= 0.012):
                    raise Interlock("Starting pose or power state changed before takeover")
                if not adopting:
                    self.s.torque(True)
                    break
                # Require another actual CAN sample on every joint, including the slowly polled idle drives.
                elapsed = time.monotonic() - began
                if elapsed >= 0.25 and max(fresh.feedback_age_ms) / 1000 < elapsed:
                    try:
                        self.s.command("/api/v1/motion/adopt_powered_hold",
                                       {"measured_positions": fresh.positions}, epoch_id=fresh.epoch_id)
                    except ArmdError as exc:
                        raise Interlock(f"armd refused powered hold adoption: {exc}") from exc
                    event("powered_hold_adopted", positions=fresh.positions)
                    break
                if elapsed > 2:
                    raise TimeoutError("Waiting for a new stationary CAN sample from all seven motors")
                wait(0.025)
            self.await_enable()
        o = self.settle(stationary, duration=0.10)
        if (distance(o.positions, initial.positions) >= 0.02 or o.gripper_zero["encoder_turns"] != turns
                or self.starting_aperture(o) != self.starting_aperture(initial)):
            raise Interlock("Starting pose or aperture changed while establishing a hold")
        route, rise = self.startup_route(o, indexed, for_park=for_park)
        home = self.schema["home_positions"][:6]
        event("startup_route", route=route, positions=o.positions, home_error_rad=distance(o.positions[:6], home))
        if rise:
            self.vertical(add(o.tcp.xyz_m, [0, 0, rise]), open_required=True, retreat=True, tolerance=0.003)
            o = self.settle(stationary)
            if self.startup_route(o, indexed, for_park=for_park)[0] != "via_support":
                raise Interlock("Vertical retreat did not establish clearance for the support transfer")
        if distance(o.positions[:6], home) >= 0.012:
            self.jog(home + [o.commanded_positions[6]], startup_leg="support")
        o = self.settle(lambda a: stationary(a) and distance(a.positions[:6], home) < 0.02)
        event("startup_at_support", home_error_rad=distance(o.positions[:6], home))
        if indexed:
            self.verify_parked_gripper(o)
        elif not self.opened(o):
            self.open_at(o.tcp.xyz_m, from_closed=True)
        self.owned = True
        self.last_epoch = o.epoch_id
        if not for_park:
            self.return_open(startup=True)

    def reset(self, for_unload=False):
        deadline = time.monotonic() + 2.0
        while True:
            try:
                o = self.read(operational=False)
                break
            except TimeoutError:
                if time.monotonic() >= deadline:
                    raise
                wait(0.025)
        home = self.schema["home_positions"]
        at_home = distance(o.positions[:6], home[:6]) < 0.02 and max(map(abs, o.velocities)) < 0.04
        if o.fault_code == "WATCHDOG_TIMEOUT":
            if not (
                self.owned
                and self.last_epoch is not None
                and o.fault
                and o.fault.get("recoverable")
                and o.is_torqued
                and max(map(abs, o.velocities)) < 0.04
                and (self.opened(o) or self.marker.exists())
            ):
                raise Interlock("Watchdog stop cannot be attributed to this running cycle")
            self.s.clear_fault(o, attempts=1)
            self.s.torque(True)
            self.await_enable()
        elif not o.is_torqued:
            if self.owned or self.marker.exists() or for_unload:
                raise Interlock("Unexpected torque-off or saved load; cannot start a transfer")
            self.start_from_pose(o)
            return
        elif not self.owned and not for_unload and not self.marker.exists():
            self.start_from_pose(o)
            return
        startup = not self.owned and not for_unload
        self.owned = True
        o = self.settle(lambda a: a.safety_state == "Armed", duration=0.10)
        self.last_epoch = o.epoch_id
        if self.marker.exists():
            xyz = self.recorded_support()
            if (
                math.dist(o.tcp.xyz_m[:2], xyz[:2]) > 0.006
                or not -0.003 <= o.tcp.xyz_m[2] - xyz[2] <= self.c["lift"] + 0.009
            ):
                raise Interlock("Loaded endpoint differs from saved set-down path")
            if not at_surface(o, xyz):
                self.vertical(xyz)
            self.open_at(xyz)
            self.mark_released()
            if startup:
                self.start_from_pose(self.read())
                return
        elif not self.opened(o):
            if (
                not at_home
                or o.gripper.opening_m > 0.005
                or abs(o.torques[6]) >= self.guard["trip_torque_nm"]
            ):
                raise Interlock("Unknown load and no recorded support position")
            self.open_at(o.tcp.xyz_m)
        if for_unload:
            o = self.read()
            home_open = list(home[:6]) + [o.positions[6]]
            # A clear, high direct path avoids an extra trip to observation when hot.
            if all(
                self.geometry.clearance(add(o.positions, scale(sub(home_open, o.positions), i / 100)))
                >= 0.040
                for i in range(101)
            ):
                return
        self.return_open()

    def mark_released(self):
        self.marker.unlink(missing_ok=True)
        sync_directory(self.marker.parent)

    def return_clearance(self, start, goal):
        return min(self.geometry.clearance(add(start, scale(sub(goal, start), i / 100))) for i in range(101))

    def return_open(self, *, startup=False):
        o = self.read()
        if not self.opened(o):
            raise Interlock("Opening must be verified before retracting")
        goal = self.observation + [self.open_angle]
        if not startup and min(self.return_clearance(q, goal) for q in (o.positions, o.commanded_positions)) < 0.040:
            rise = clip(0.065 - self.geometry.clearance(o.positions), 0.0, 0.065)
            if rise:
                self.vertical(add(o.tcp.xyz_m, [0, 0, rise]), open_required=True, retreat=True, tolerance=0.003)
            o = self.read()
        if distance(o.positions[:6], self.observation) >= 0.008:
            self.jog(goal, open_required=True, startup_leg="observation" if startup else None)
        o = self.settle(
            lambda a: (
                self.opened(a)
                and a.safety_state == "Armed"
                and distance(a.positions[:6], self.observation) < 0.02
            )
        )
        event("observation", opening_mm=1000 * o.gripper.opening_m, xyz=o.tcp.xyz_m)
        self.observed_at = time.monotonic()

    def approach(self, predict):
        with closing(self.s.snapshot_connection()) as connection, ApproachServo(
            self, lambda: self.read_snapshot(connection)
        ) as servo:
            step, score = self.policy_steps(predict, servo)
        event("handoff_requested", step=step, request=score, **servo.timing())
        started = time.monotonic()
        try:
            self.s.stop()
        except ArmConnectionError as exc:
            event("handoff_stop_error", elapsed_ms=round(1000 * (time.monotonic() - started)), error=str(exc))
            if not exc.message.startswith("No reply to command within "):
                raise
            # A missing acknowledgement leaves the outcome unknown. Only repeat the
            # idempotent stop, on the same lease and epoch, over an unchanged open grasp.
            before = servo.sample[1]  # Sender has joined.
            o = self.read()
            if (o.timestamp <= before.timestamp or o.epoch_id != before.epoch_id
                    or o.epoch_id != self.last_epoch or not self.opened(o)
                    or distance(o.positions[:6], before.positions[:6]) >= 0.020
                    or not at_surface(o, before.tcp.xyz_m)):
                raise
            self.s.command("/api/v1/motion/stop", epoch_id=self.last_epoch)
        event("handoff", step=step, request=score, stop_ms=round(1000 * (time.monotonic() - started)))

    def policy_steps(self, predict, servo):
        prev = [0.0] * 5
        yaw = 0.0
        requests = 0
        step = 0
        last_good = None
        warm = time.monotonic()
        prev_stamp = None
        event("model")
        while True:
            began = time.monotonic()
            received, o = servo.feedback()
            state_stamp = received - max(o.feedback_age_ms) / 1000
            state, _ = policy_state(
                self.manifest,
                self.schema,
                observation_data(o),
                self.c["origin"],
                prev,
                min(1.0, step / self.c["horizon"]),
            )
            packet = predict(state)
            now = time.monotonic()
            stamp = packet.get("stamp")
            history = list(self.s.feedback_times)
            skew = (
                min((abs(t - stamp) for t in history), default=math.inf) if stamp is not None else math.inf
            )
            valid = (
                stamp is not None
                and packet.get("oldest_stamp", -math.inf) >= self.observed_at
                and 0 <= now - stamp <= 0.35
                and skew <= 0.070
                and state_stamp <= now
                and (prev_stamp is None or stamp >= prev_stamp)
            )
            target_stamp, o = servo.feedback()
            valid = valid and time.monotonic() - target_stamp < APPROACH_STALL_S
            raw = packet.get("raw")
            if raw is not None and (len(raw) != 6 or not all(math.isfinite(v) for v in raw)):
                raise ValueError("Invalid TPU output")
            enabled = valid and raw is not None and raw[5] > self.c["enable_threshold"]
            requests = requests + 1 if enabled and raw[4] < self.c["request_threshold"] else 0
            if not valid:
                decision = "image_wait"
                # The sender finishes at most its last validated endpoint. Its
                # independent stall guard stops the stream after 400 ms of silence.
                if now - (warm if last_good is None else last_good) > 5.0:
                    raise TimeoutError(
                        f"Image history unavailable: {packet.get('input_status')}, "
                        f"image_age={None if stamp is None else round(now - stamp, 3)}, "
                        f"state_age={now - state_stamp:.3f}, nearest_skew={skew:.3f}"
                    )
            else:
                last_good, prev_stamp = now, stamp
                if raw is None:
                    raise ValueError("Missing TPU output")
                if requests >= self.c["request_steps"]:
                    decision = "handoff"
                elif enabled:
                    next_yaw = clip(yaw + clip(raw[3], -1, 1) * self.c["yaw_step"], *self.c["yaw_range"])
                    target = self.geometry.approach(o.positions, [clip(v, -1, 1) for v in raw], next_yaw)
                    target[6] = self.open_angle
                    if servo.set_target(target, stamp + .35):
                        decision = "published"
                        yaw = next_yaw
                        prev = [*raw[:4], self.c["open_m"] / 0.04 - 1]
                    else:
                        decision = "expired"
                        requests = 0
                        prev = [0.0] * 4 + [self.c["open_m"] / 0.04 - 1]
                else:
                    decision = "model_hold"
                    servo.set_target(None)
                    prev = [0.0] * 4 + [self.c["open_m"] / 0.04 - 1]
            if raw is not None:
                publish(dict(phase="prediction", time=time.time(), step=step, raw=raw, xyz=o.tcp.xyz_m,
                             valid=valid, state_age_ms=round(1000 * (now - state_stamp), 1),
                             armd_timestamp=o.timestamp, feedback_generated_at=target_stamp,
                             decision=decision, threshold=self.c["request_threshold"], hits=requests,
                             needed=self.c["request_steps"]))
            if valid and (step == 20 or step % 100 == 0):
                event("model", step=step, enable_motion=raw[5], motion_enabled=enabled,
                      request_handoff=raw[4], decision=decision, **servo.timing())
            if decision == "handoff":
                return step, raw[4]
            wait(max(0., began + 1 / self.c["hz"] - time.monotonic()))
            if valid:
                step += 1

    def close(self):
        o = self.read()
        axes = o.positions[:6]
        support = list(o.tcp.xyz_m)
        (a, x), (b, y) = self.jaw
        empty = (y - x) * self.schema["gripper_policy"].get("holding_gap_rad", 0.30) / abs(b - a)
        contact = ClosingContact(0.32, max(0.16, self.schema["gripper_policy"]["holding_torque_nm"]), empty)
        last = None
        started = time.monotonic()
        previous = started
        limit = self.schema["limits"][6]
        reference = self.close_sign * o.positions[6]
        while time.monotonic() - started < 52:
            began = time.monotonic()
            o = self.read()
            if not at_surface(o, support):
                raise Interlock("Arm moved during jaw closure")
            gap = o.gripper.opening_m
            torque = self.close_sign * o.torques[6]
            contact.update(
                o.timestamp - o.feedback_age_ms[6] / 1000,
                gap,
                torque,
                last,
                o.gripper.stalled,
            )
            if contact.status in ("empty_close", "contact_unconfirmed", "contact_estimated"):
                self.s.stop()
                event(contact.status, opening_mm=gap * 1000, j7_nm=o.torques[6])
                return contact.status
            # Ramp from rest; keep the same maximum lead over the measured finger as before.
            if contact.hold_width is not None:
                reference = self.close_sign * self.angle(contact.hold_width)
            elif last is None or (torque < contact.trip_nm and not o.gripper.stalled):
                speed = min(limit["max_velocity"], limit["max_acceleration"] * (began - started))
                lead = limit["max_velocity"] / self.c["hz"]
                reference = min(reference + speed * min(began - previous, 0.05),
                                self.close_sign * o.positions[6] + lead)
            angle = self.close_sign * reference
            angle = clip(angle, min(a, b), max(a, b))
            last = x + (angle - a) * (y - x) / (b - a)
            target = axes + [angle]
            self.geometry.check_path(o.commanded_positions, target)
            self.s.servo(target)
            previous = began
            wait(max(0, began + 0.025 - time.monotonic()))
        raise TimeoutError("Closing timed out")

    def warm_camera(self, predict, obs):
        state, _ = policy_state(self.manifest, self.schema, observation_data(obs), self.c["origin"], [0.] * 5, 0.)
        deadline = time.monotonic() + 15
        last, samples = None, 0
        while time.monotonic() < deadline:
            packet = predict(state)
            stamp = packet.get("stamp")
            if (stamp is not None and stamp != last and packet.get("raw")
                    and packet.get("oldest_stamp", -math.inf) >= self.observed_at
                    and 0 <= time.monotonic() - stamp < 0.35):
                last, samples = stamp, samples + 1
                if samples == 8:
                    event("camera_warm_observation", samples=samples)
                    return
            wait(0.07)
        raise TimeoutError("Fresh image history unavailable at observation")

    def cycle(self, model=MODEL):
        o = self.read()
        if (o.epoch_id != self.last_epoch or o.safety_state != "Armed" or not self.opened(o)
                or distance(o.positions[:6], self.observation) >= 0.020 or self.marker.exists()):
            raise Interlock("Observation pose or control epoch changed before inference")
        ensure_camera(wait, event)
        with predictor(model) as predict:
            self.warm_camera(predict, o)
            self.approach(predict)
        o = self.settle(lambda a: a.safety_state == "Armed" and self.opened(a), duration=0.15)
        xyz = list(o.tcp.xyz_m)
        if self.c["descent"] > 0:
            xyz[2] -= self.c["descent"]
            self.vertical(xyz, open_required=True)
        support = list(self.read().tcp.xyz_m)
        self.mark(support)  # Persist before the first command that can take a load.
        event("closing", support=support)
        outcome = self.close()
        if outcome == "contact_estimated":
            elevated = add(support, [0, 0, self.c["lift"]])
            self.vertical(elevated, tolerance=0.003, settle_s=0.4)
            event("lifted", xyz=self.read().tcp.xyz_m)
            self.vertical(support)
        elif outcome != "empty_close":
            raise RuntimeError(outcome)
        self.open_at(support)
        self.mark_released()
        event("released", outcome=outcome)
        self.return_open()
        event("cycle_complete", outcome=outcome)


def at_surface(o, xyz):
    return math.dist(o.tcp.xyz_m[:2], xyz[:2]) <= 0.004 and abs(o.tcp.xyz_m[2] - xyz[2]) <= 0.003


def supervise(connect, cycle, reset, stop, report, sleep=wait):
    """A retry includes reconnecting, restoring the measured pose, and a fresh policy."""
    retry = False
    reset_pending = False
    while True:
        try:
            connect()
            if reset_pending:
                reset()
                report("cooldown", seconds=60)
                sleep(60)
                reset_pending = retry = False
            cycle()
            retry = False
        except (KeyboardInterrupt, Interlock):
            raise
        except (ArmdError, OSError, TimeoutError, RuntimeError, ValueError) as exc:
            stop()
            if reset_pending:
                report("reset_pending", error=str(exc), seconds=60)
                sleep(60)
            elif retry:
                report("reset_required", error=str(exc))
                reset_pending = True
            else:
                report("retry_wait", error=str(exc), seconds=5)
                retry = True
                sleep(5)


def raw_api(client, path):
    response = client.request("GET", "/api/v1/" + path, timeout=0.8)
    response.raise_for_status()
    return response.json()


class MotorSession(ArmSession):
    # The base SDK omits motor_errors from ArmStatus. Keep the device's raw flags.
    def __init__(self, *args, clock_offset=math.inf, **kwargs):
        super().__init__(*args, **kwargs)
        self.clock_offset = clock_offset
        self.motor_errors = None
        self.feedback_times = deque(maxlen=64)
        self.snapshot_timestamp = -math.inf

    def generated_at(self, received, obs):
        return min(received, self.clock_offset + obs.timestamp)

    def _wait_until(self, frames_at_ack, predicate, timeout, what, check_stopped=True):
        # Preserve the SDK's acknowledgement, lease and fault checks. A stop
        # request can also interrupt its blocking unload on the next observation.
        def check(obs):
            wait(0)
            return predicate(obs)
        return super()._wait_until(frames_at_ack, check, timeout, what, check_stopped)

    def snapshot_connection(self):
        endpoint = urlsplit(self.client.base_url)
        return HTTPConnection(endpoint.hostname, endpoint.port, timeout=APPROACH_STALL_S)

    def snapshot(self, connection):
        try:
            connection.request("GET", "/api/v1/observation")
            response = connection.getresponse()
            if response.status != 200:
                raise ConnectionError(f"armd snapshot returned HTTP {response.status}")
            record = json.loads(response.read())
        except HTTPException as exc:
            raise ConnectionError(f"armd snapshot unavailable: {exc}") from exc
        received = time.monotonic()
        self.note_sample(received, record)
        return received, record

    def note_sample(self, received, msg):
        # armd stamps observations with elapsed time since daemon startup.
        # Queueing can only increase a receipt-based estimate of the offset.
        timestamp = msg.get("timestamp")
        if not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("Invalid armd observation timestamp")
        with self._state:
            self.clock_offset = min(self.clock_offset, received - timestamp)
            if motor_feedback_valid(msg):
                self.feedback_times.append(self.clock_offset + timestamp - max(msg["feedback_age_ms"]) / 1000)

    def accept_snapshot(self, received, obs, motor_errors):
        # Make the SDK's servo jump check and action waits see the same
        # validated pose as the planner. The lease remains WebSocket-owned.
        with self._state:
            if not self.has_lease or self._epoch != obs.epoch_id:
                raise Interlock("Control lease or epoch changed during snapshot validation")
            self.snapshot_timestamp = obs.timestamp
            if self._obs is None or self._obs.timestamp < obs.timestamp:
                self._obs, self._obs_rx = obs, received
                self.motor_errors = motor_errors
                self._frames += 1
                self._state.notify_all()

    def _dispatch(self, msg):
        if "positions" in msg and "safety_state" in msg and "type" not in msg:
            with self._state:
                # On the SG2002, decoding every superseded pose can leave a
                # stop acknowledgement behind several seconds of telemetry.
                # Only discard older healthy observations from the same lease.
                if (msg.get("timestamp", math.inf) <= self.snapshot_timestamp
                        and msg.get("lease_holder") == self.client_id and msg.get("epoch_id") == self._epoch
                        and msg["safety_state"] in ("Armed", "Moving") and msg.get("enable_state") == "Enabled"
                        and not msg.get("fault") and not msg.get("disable_pending") and msg.get("feedback_valid")
                        and msg.get("motor_errors") == [None] * 7 and not (msg.get("collision") or {}).get("active")
                        and (msg.get("gripper_zero") or {}).get("state") == "ok"):
                    return
                self.note_sample(time.monotonic(), msg)
                self.motor_errors = msg.get("motor_errors")
                super()._dispatch(msg)
                return
        super()._dispatch(msg)


def run_service(loop, client, handover, model=MODEL, *, park_only=False):
    needs_reset = True

    def cycle():
        nonlocal needs_reset
        if needs_reset:
            loop.reset()
            needs_reset = False
        loop.cycle(model)

    def acquire():
        nonlocal handover
        if loop.s and loop.s.lease_lost:
            # Only reconnect after expiration attributable to a communications watchdog.
            sample = raw_api(client, "observation")
            if (
                sample.get("lease_holder")
                or not loop.owned
                or (sample.get("fault") or {}).get("code") != "WATCHDOG_TIMEOUT"
            ):
                raise Interlock("Control taken or released by another client")
        if loop.s and loop.s.has_lease and not loop.s.closed_reason:
            return
        if loop.s:
            loop.s.close()
            loop.s = None
        record = raw_api(client, "observation")
        clock_offset = time.monotonic() - record["timestamp"]
        owner = record["lease_holder"]
        force = False
        if owner == CLIENT and loop.owned:
            raise ConnectionError("Waiting for the previous control socket to expire")
        if owner:
            if (
                not handover
                or owner != handover
                or not (
                    record["safety_state"] == "Armed"
                    and record["feedback_valid"]
                    and not record["fault"]
                    and record["gripper"]["opening_m"] >= loop.guard["release_opening_m"]
                    and distance(record["positions"][:6], loop.observation) < 0.020
                    and max(map(abs, record["velocities"])) < 0.04
                )
            ):
                raise Interlock(f"Control already held by {owner}")
            force = True
        # A named handover is valid exactly once, and only for the verified observation hold.
        handover = None
        loop.last_snapshot_timestamp = -math.inf
        loop.s = MotorSession(
            client,
            clock_offset=clock_offset,
            client_id=CLIENT,
            force=force,
            safe_exit="off",
            # Full seven-axis telemetry competes with TPU input preparation on
            # the single-core board. At 50 controller ticks/s this gives about
            # one snapshot every three ticks. Faults and limits still run on every tick.
            obs_hz=16,
            command_timeout=1.5,
            connect_timeout=2.0,
            send_timeout=0.4,
        )
        loop.s.open()

    checked_session = None

    def connect():
        nonlocal checked_session
        acquire()
        if loop.s is checked_session or loop.owned:
            return
        rec = raw_api(client, "observation")
        ranges = rec.get("driver_range_check") or {}
        joints = ranges.get("joints", [])
        if (not rec["is_torqued"] and rec["safety_state"] == "Idle" and not rec.get("fault")
                and (ranges.get("status") == "unverified" or any(j.get("ctrl_mode") is None for j in joints))):
            # Drive power may arrive after armd. Retry the read-only register queries under this lease.
            loop.s.command("/api/v1/motion/refresh_startup_ranges", {}, epoch_id=rec["epoch_id"])
        checked_session = loop.s

    def stop():
        nonlocal needs_reset
        needs_reset = True
        if loop.s and loop.s.has_lease and not loop.s.closed_reason:
            try:
                pair = loop.s.latest_observation_timed()
                if loop.owned or (pair and pair[1].is_torqued):
                    loop.s.stop()
            except ArmdError:
                loop.s.close()
                loop.s = None

    try:
        if park_only:
            return park_and_exit(loop, client, connect, standalone=True)
        while True:
            try:
                loop.thermal.guard()

                def delay(seconds):
                    end = time.monotonic() + seconds
                    while time.monotonic() < end:
                        if loop.s and loop.s.has_lease and not loop.s.closed_reason:
                            pair = loop.s.latest_observation_timed()
                            if pair and pair[1].feedback_valid:
                                loop.thermal.guard(pair[1].temperatures)
                        wait(min(0.25, end - time.monotonic()))

                supervise(connect, cycle, loop.reset, stop, event, delay)
            except CoolingDue:
                stop()
                loop.parking = True
                try:
                    while True:
                        try:
                            cool_motors(loop, client, connect)
                            break
                        except (ArmdError, OSError, TimeoutError, RuntimeError, ValueError) as exc:
                            stop()
                            event("cooling_recovery", error=str(exc))
                            wait(5)
                finally:
                    loop.parking = False
    except Interlock as exc:
        if park_only:
            raise
        stop()
        event("operator_required", error=str(exc))
        # Keep the lease and the measured pose until the operator stops this service.
        while not quit_event.wait(1.0):
            pass
        if park_on_exit and not hold_requested:
            quit_event.clear()
            if not hold_requested:
                try:
                    # A guard may already have disabled the arm at support.
                    # Only confirm that end state, never resume guarded motion.
                    return confirm_parked_exit(loop, client)
                except (Interlock, ArmdError, OSError, RuntimeError, ValueError):
                    pass
            event("park_failed", error=str(exc))
            while not hold_requested:
                time.sleep(0.2)
    except KeyboardInterrupt:
        if park_only or not park_on_exit or hold_requested:
            raise
        handover = None
        quit_event.clear()
        if hold_requested:
            raise KeyboardInterrupt
        try:
            return park_and_exit(loop, client, connect)
        except (Interlock, ArmdError, OSError, RuntimeError, ValueError, CoolingDue) as exc:
            stop()
            event("park_failed", error=str(exc))
            # Keep the lease and the stopped pose for operator takeover.
            while not hold_requested:
                time.sleep(0.2)
    finally:
        stop()
        if loop.s:
            loop.s.close()


def thermal_observation(client):
    # armd polls disabled motors more slowly. Wait for a fresh received sample.
    end = time.monotonic() + 2.0
    while time.monotonic() < end:
        obs = raw_api(client, "observation")
        if motor_feedback_valid(obs):
            ThermalGuard.peak(obs["temperatures"])
            return obs
        wait(0.03)
    raise TimeoutError("No recent motor sample for thermal check")


def unload_at_support(loop, client, *, check_transfer=False):
    o = loop.read()
    if not loop.opened(o):
        raise Interlock("Parking requires a verified open jaw")
    end = list(loop.schema["home_positions"][:6]) + [o.positions[6]]
    if check_transfer:
        loop.geometry.check_transfer(o.positions, end)
    loop.geometry.check_path(o.positions, end, 301)
    loop.s.unload(wait=True, timeout=60)
    obs = thermal_observation(client)
    if not parked(obs, loop.schema):
        raise TimeoutError("Parked and torque-off feedback not yet confirmed")
    return obs


def park_and_exit(loop, client, connect, *, standalone=False):
    event("parking")
    obs = thermal_observation(client)
    if obs.get("lease_holder") and not (loop.s and loop.s.has_lease and obs["lease_holder"] == CLIENT):
        raise Interlock("Another client owns the arm")
    try:
        loop.thermal.guard(obs["temperatures"])
        if not parked(obs, loop.schema):
            connect()
            o = loop.read(False)
            # A standalone command may only adopt a stationary, unowned hold.
            if o.is_torqued and not o.fault:
                if standalone and (o.safety_state != "Armed" or max(map(abs, o.velocities)) >= 0.04):
                    raise Interlock("Standalone park requires a stationary hold")
                loop.s.stop()
                loop.settle(lambda a: a.timestamp > o.timestamp and a.safety_state == "Armed"
                            and max(map(abs, a.velocities)) < 0.04)
            if not o.is_torqued and not loop.owned and not loop.marker.exists() and not o.fault:
                loop.start_from_pose(o, for_park=True)
            else:
                loop.reset(for_unload=True)
            unload_at_support(loop, client, check_transfer=True)
    except CoolingDue:
        loop.parking = True
        try:
            if standalone and obs["is_torqued"] and (obs["safety_state"] != "Armed"
                                                      or max(map(abs, obs["velocities"])) >= 0.04):
                raise Interlock("Standalone park requires a stationary hold")
            if loop.s and loop.s.has_lease:
                hot = loop.read(False)
                if hot.is_torqued and not hot.fault:
                    loop.s.stop()
            cool_motors(loop, client, connect, exit_after_park=True)
        finally:
            loop.parking = False
    return confirm_parked_exit(loop, client)


def confirm_parked_exit(loop, client):
    if loop.marker.exists():
        raise Interlock("Set-down record still present; release not confirmed")
    obs = thermal_observation(client)
    if not parked(obs, loop.schema):
        raise Interlock("Supported torque-off not confirmed")
    if loop.s:
        loop.s.close()
        loop.s = None
        obs = thermal_observation(client)
    if not parked(obs, loop.schema) or obs.get("lease_holder"):
        raise Interlock("Supported torque-off and lease release not confirmed")
    return dict(parked=True, enable_state=obs["enable_state"], lease_holder=obs.get("lease_holder"))


def cool_motors(loop, client, connect, *, exit_after_park=False):
    duty = loop.thermal
    obs = thermal_observation(client)
    if not parked(obs, loop.schema):
        if duty.data.get("mode") == "cooling" and obs["is_torqued"] and not loop.s:
            # An external enable invalidates previously counted off time.
            duty.set("parking")
            raise Interlock("Motor re-enabled externally during thermal rest")
        if duty.data.get("mode") != "parking":
            duty.set("parking")
        if not obs["is_torqued"] and obs["enable_state"] == "Disabled":
            raise Interlock("Disabled away from supported home; cannot confirm cooling park")
        event("thermal_parking")
        connect()
        loop.reset(for_unload=True)  # Set down any recorded load before parking.
        obs = unload_at_support(loop, client)
    if loop.s:
        loop.s.close()
        loop.s = None
    loop.owned = False
    loop.last_epoch = None
    action = (obs.get("action") or {}).get("id")
    if (
        duty.data.get("mode") != "cooling"
        or duty.data.get("boot") != duty.boot
        or duty.data.get("action", action) != action
    ):
        duty.set("cooling", action=action)
    event("thermal_rest", remaining_s=round(duty.rest_remaining()), temperatures=obs["temperatures"])
    if exit_after_park:
        return
    last_report = time.monotonic()
    while not duty.can_resume(obs["temperatures"]):
        wait(min(2.0, duty.rest_remaining()) if duty.rest_remaining() > 0 else 2.0)
        obs = thermal_observation(client)
        if not parked(obs, loop.schema) or (obs.get("action") or {}).get("id") != action:
            # Require a complete fresh cool interval if the verified off state was lost.
            duty.set("parking")
            raise Interlock("Thermal rest interrupted; inspect the arm before restarting")
        if time.monotonic() - last_report >= 15:
            event(
                "thermal_rest", remaining_s=round(duty.rest_remaining()), temperatures=obs["temperatures"]
            )
            last_report = time.monotonic()
    duty.set("ready")
    event("thermal_rest_complete")


def verify_model():
    c, manifest, _ = load_profile(ROOT)
    return c, manifest


def board_check(client, loop, model=MODEL):
    """Uses only REST observation and camera frames. Never opens a control session."""
    with predictor(model) as predict:
        end = time.monotonic() + 15
        ages = []
        last = None
        reason = "no samples yet"
        while time.monotonic() < end and len(ages) < 12:
            start = time.monotonic()
            obs = raw_api(client, "observation")
            if any(obs["motor_errors"]) or not motor_feedback_valid(obs):
                if any(obs["motor_errors"]):
                    raise ValueError("Driver reports motor errors")
                reason = f"motor feedback valid={obs['feedback_valid']}, ages_ms={obs['feedback_age_ms']}"
                wait(0.025)
                continue
            state_time = (time.monotonic() + start) / 2 - max(obs["feedback_age_ms"]) / 1000
            state, _ = policy_state(loop.manifest, loop.schema, obs, loop.c["origin"], [0.0] * 5, 0.0)
            packet = predict(state)
            now = time.monotonic()
            stamp = packet.get("stamp")
            if (
                stamp is not None
                and stamp != last
                and 0 <= now - stamp <= 0.35
                and state_time <= now
                and abs(state_time - stamp) <= 0.070
            ):
                if len(packet["raw"]) != 6 or not all(math.isfinite(v) for v in packet["raw"]):
                    raise ValueError("Invalid model outputs")
                ages.append(round(1000 * (time.monotonic() - stamp), 1))
                last = stamp
            else:
                reason = (f"camera={packet.get('input_status')}, "
                          f"image_age={None if stamp is None else round(now - stamp, 3)}, "
                          f"state_age={now - state_time:.3f}")
            wait(0.025)
        if len(ages) != 12:
            raise TimeoutError(f"Only {len(ages)} fresh predictions: {reason}")
    print(
        json.dumps(
            dict(
                mode="read_only",
                fresh_predictions=len(ages),
                image_age_ms=ages,
                fk_error_mm=1000 * math.dist(loop.geometry.fk(obs["positions"])[0], obs["tcp"]["xyz_m"]),
                request_threshold=loop.c["request_threshold"],
                max_inference_state_age_ms=None,
                preclose_descent_mm=1000 * loop.c["descent"],
            )
        )
    )
    if math.dist(loop.geometry.fk(obs["positions"])[0], obs["tcp"]["xyz_m"]) > 0.001:
        raise ValueError("Calibrated geometry mismatch")


def running_pid():
    if not LOCK.exists():
        return None
    with LOCK.open() as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return None
        except BlockingIOError:
            value = f.read().strip()
            if not value.isdigit():  # The new owner may still be writing its PID.
                return None
            pid = int(value)
    # The owner may have exited after our lock check.
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        return (
            pid
            if any(Path(os.fsdecode(v)).name in ("board_loop.py", "grasp") for v in cmd)
            and any(mode in cmd for mode in (b"--execute", b"--park", b"park"))
            else None
        )
    except FileNotFoundError:
        return None


def startup_status(pid):
    last = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    if last.get("pid") != pid:
        return {"phase": "initializing"}
    if last["phase"] in ("operator_required", "park_failed"):
        raise SystemExit(f"抓取进程 {pid} 已暂停运动，等待现场处理。停机原因：{last.get('error')}。"
                         "可用 grasp-loop status 查看控制器和夹爪状态。")
    return last


def stop_running(pid, *, hold=False):
    profile = json.loads(ACTIVE.read_text()) if ACTIVE.exists() else {}
    modern = profile.get("pid") == pid and profile.get("park_on_stop") is True
    if not modern and not hold:
        raise SystemExit("当前进程尚未登记复位停机能力。旧版原地停止可用 grasp stop --hold。")
    current = running_pid()
    if current is not None and current != pid:
        raise SystemExit("抓取进程已变化，请查看 grasp status。")
    sig = signal.SIGINT if hold else signal.SIGTERM
    if current and (hold or not profile.get("park_only")):
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass  # The worker can finish a concurrent park before this signal.
    print("正在停止并释放控制权…" if hold else "正在停放，等待支撑位、失能和控制权反馈…",
          file=sys.stderr, flush=True)
    while running_pid() == pid:
        if not hold and STATUS.exists():
            last = json.loads(STATUS.read_text())
            if last.get("pid") == pid and last["phase"] == "park_failed":
                raise SystemExit("停放未完成：" + last["error"])
        time.sleep(0.25)
    if not hold:
        last = json.loads(STATUS.read_text())
        if last.get("pid") != pid or not last.get("parked"):
            raise SystemExit("进程已退出，未收到本次停放完成回执。请查看 grasp status。")


def start_background():
    pid = running_pid()
    if pid:
        phase = startup_status(pid)["phase"]
        raise SystemExit(f"Grasp service already running (pid={pid}, phase={phase}). Use status to inspect it.")
    args = sys.argv[1:]
    args[args.index("--start")] = "--execute"
    with START_LOG.open("ab") as stream:
        offset = stream.tell()
        proc = subprocess.Popen([sys.executable, "-u", str(ENTRY), *args],
                                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True)
    print(f"正在启动抓取进程 PID {proc.pid}，等待板端状态…", file=sys.stderr, flush=True)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            with START_LOG.open("rb") as stream:
                stream.seek(offset)
                detail = stream.read().decode(errors="replace").strip().splitlines()
            raise SystemExit(detail[-1] if detail else f"Startup failed. See {START_LOG}")
        if ACTIVE.exists():
            profile = json.loads(ACTIVE.read_text())
            if profile["pid"] == proc.pid and running_pid() == proc.pid:
                last = startup_status(proc.pid)
                if last["phase"] == "waiting_for_services":
                    raise SystemExit(f"进程 {proc.pid} 正在等待板端服务，{last.get('error')}，"
                                     f"{last.get('seconds')} 秒后自动重试。")
                if last["phase"] not in ("initializing", "configured", "starting", "starting_board_service"):
                    print(json.dumps(dict(running=True, **profile, phase=last["phase"], last=last)))
                    return
        time.sleep(0.1)
    if running_pid() == proc.pid:
        phase = startup_status(proc.pid)["phase"]
        raise SystemExit(f"进程 {proc.pid} 仍在运行，最近阶段为 {phase}。"
                         "请用 grasp-loop status 查看进展，无需再次 start。")
    raise SystemExit(f"Startup not yet confirmed (pid={proc.pid}). Check grasp-loop status and {START_LOG}")


def main():
    parser = argparse.ArgumentParser(description="B601-DM 连续抓取程序",
                                     epilog="grasp stop 复位失能后退出；grasp park 可独立停放；grasp stop --hold 原地停止。")
    mode = parser.add_mutually_exclusive_group(required=True)
    for opt in ("execute", "start", "models", "preview", "check", "status", "watch", "stop", "park"):
        mode.add_argument("--" + opt, action="store_true")
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--model", choices=MODELS, help="Installed model ID (default: packaged model)")
    models.add_argument("--model-path", type=Path, help="Board .cvimodel file or directory, with its policy.json")
    parser.add_argument("--handoff-threshold", type=float, help="Request must be strictly below this score")
    parser.add_argument("--handoff-steps", type=int, help="Consecutive valid, motion-enabled requests")
    parser.add_argument("--descent-mm", type=float, help="Pre-close descent in mm (0 skips descent)")
    parser.add_argument("--hold", action="store_true", help="With stop, cancel motion and release control at the current pose")
    parser.add_argument(
        "--handover", help="One-time takeover from this known client at the verified observation pose"
    )
    args = parser.parse_args()
    if args.hold and not args.stop:
        parser.error("--hold applies to stop")
    if args.park and args.handover:
        parser.error("park uses an unclaimed arm or the existing grasp process")
    overrides = (args.model, args.handoff_threshold, args.handoff_steps, args.descent_mm, args.model_path)
    if (args.models or args.status or args.watch or args.stop or args.park) and any(v is not None for v in overrides):
        parser.error("Model parameters apply to start, check and preview")
    if args.watch:
        from board_watch import watch
        watch()
        return
    if args.models:
        default = json.loads((ROOT / "settings.json").read_text())["model_sha256"]
        for name in sorted(installed_models(ROOT)):
            stage, iteration, digest, _ = MODELS[name]
            print(f"{name:10}  {stage}  iter={iteration}" + ("  (default)" if digest == default else ""))
        return
    pid = running_pid() if args.park or args.stop else None
    if args.stop or args.status or (args.park and pid):
        if pid:
            stop_running(pid, hold=args.hold)
        pid = running_pid()
        report = dict(running=bool(pid), pid=pid, last=json.loads(STATUS.read_text()) if STATUS.exists() else None)
        if pid and ACTIVE.exists():
            profile = json.loads(ACTIVE.read_text())
            if profile["pid"] == pid:
                report["profile"] = profile
        try:
            obs = raw_api(ArmdClient("http://127.0.0.1:8765", timeout_sec=0.8), "observation")
            report.update(
                temperatures_c=obs["temperatures"],
                enable_state=obs["enable_state"],
                fault=obs.get("fault"),
                gripper_zero=obs.get("gripper_zero"),
                lease_holder=obs.get("lease_holder"),
                threshold_c=ThermalGuard.trip_c,
                resume_below_c=ThermalGuard.resume_c,
                minimum_rest_s=ThermalGuard.rest_s,
            )
        except (ArmdError, OSError, ValueError) as exc:
            report["feedback_error"] = str(exc)
        print(json.dumps(report))
        return
    if args.start:
        start_background()
        return
    try:
        if args.park and (STATE / "support.json").exists() and ACTIVE.exists():
            previous = json.loads(ACTIVE.read_text())
            overrides = (None, None, None, None, previous.get("model_path"))
        c, man, model = load_profile(ROOT, *overrides)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    summary = profile_summary(c, man)
    if args.preview:
        print(json.dumps(summary))
        return
    signal.signal(signal.SIGTERM, shutdown_signal if args.execute else lambda sig, frame: quit_event.set())
    signal.signal(signal.SIGINT, shutdown_signal)
    with LOCK.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "Another grasp service or board check owns the lock. Use grasp-loop status.\n")
        lock.seek(0)
        lock.truncate()
        lock.write(str(os.getpid()))
        lock.flush()
        client = ArmdClient("http://127.0.0.1:8765", timeout_sec=0.6)
        if args.check:
            board_check(client, Loop(raw_api(client, "observation/schema"), c, man), model)
            return
        STATE.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(STATE / "events.log", maxBytes=512 * 1024, backupCount=2)
        logging.basicConfig(level=logging.INFO, handlers=[handler])
        result = {}
        try:
            write_json(ACTIVE, dict(pid=os.getpid(), park_on_stop=True, park_only=args.park, **summary))
            event("configured", **summary)
            delays = iter([5])
            while True:
                try:
                    ensure_controller(wait, event)
                    schema = raw_api(client, "observation/schema")
                    break
                except (OSError, ArmdError, RuntimeError) as exc:
                    if args.park:
                        raise
                    delay = next(delays, 60)
                    event("waiting_for_services", error=str(exc), seconds=delay)
                    wait(delay)
            if not args.park:
                event(
                    "starting", stage=c.get("source_stage"), iteration=man.get("source_iteration"),
                    model_sha256=c["model_sha256"],
                    max_inference_state_age_ms=None,
                    request_threshold=c["request_threshold"], request_steps=c["request_steps"],
                    preclose_descent_mm=1000 * c["descent"],
                )
            result = run_service(Loop(schema, c, man), client, args.handover, model, park_only=args.park) or {}
        except KeyboardInterrupt:
            if args.park:
                raise SystemExit("停放已中断。")
        except (Interlock, ArmdError, OSError, RuntimeError, ValueError) as exc:
            result = dict(parked=False, error=str(exc))
            raise SystemExit(str(exc)) from exc
        finally:
            event("stopped", **result)
        if args.park:
            print(json.dumps(result))


if __name__ == "__main__":
    if ARCHIVE:
        commands = ("start", "models", "preview", "check", "status", "watch", "stop", "park")
        if sys.argv[1:2] == ["help"]:
            sys.argv[1] = "--help"
        elif sys.argv[1:2] and sys.argv[1] in commands:
            sys.argv[1] = "--" + sys.argv[1]
        elif len(sys.argv) == 1 or sys.argv[1].split("=")[0] in (
                "--model", "--model-path", "--handoff-threshold", "--handoff-steps", "--descent-mm", "--handover"):
            sys.argv.insert(1, "--start")
    main()
