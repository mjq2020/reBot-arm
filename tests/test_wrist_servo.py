import io
import json
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from grasping.config import load_config
try:
    from deployment.sg2002.wrist_servo import (ClosingContact, GraspTargets, HandoffTargets, WristPolicy, STATE_KEY,
                                               check_device_gripper_guard, open_empty_jaw, wait_for_initial_feedback)
    from deployment.sg2002.set_down import can_request_guarded_park, parked_after_release, release_at_surface
except ModuleNotFoundError as exc:
    if exc.name not in ("rebot", "rebot_companion"):
        raise
    raise unittest.SkipTest("Install rebot-companion to run servo tests") from exc


class WristServoTests(unittest.TestCase):
    def test_empty_jaw_can_open_through_recorded_torque_and_stops_on_loss_of_travel(self):
        for jammed in (False, True):
            with self.subTest(jammed=jammed):
                q = [0.] * 7
                t = 0.
                stops = []
                def read():
                    nonlocal t
                    t += .02
                    return SimpleNamespace(
                        positions=q.copy(), torques=[0.] * 6 + [-.23687458], temperatures=[25.] * 7,
                        feedback_age_ms=[1] * 7, feedback_valid=True, fault=None,
                        is_operational=True, is_torqued=True, timestamp=t,
                        gripper=SimpleNamespace(opening_m=.0034 - .015*q[6], stalled=False))
                def send(command):
                    self.assertTrue(q[6] - .006001 <= command[6] <= q[6])
                    self.assertEqual(command[:6], q[:6])
                    if not jammed:
                        q[:] = command
                session = SimpleNamespace(stop=lambda: stops.append(t), servo=send)
                with patch("time.monotonic", side_effect=lambda: t):
                    if jammed:
                        with self.assertRaisesRegex(RuntimeError, "No measured opening progress"):
                            open_empty_jaw(session, read, read(), .0049, -.1)
                    else:
                        obs = open_empty_jaw(session, read, read(), .0049, -.1)
                        self.assertAlmostEqual(obs.gripper.opening_m, .0049, delta=.00014)
                self.assertEqual(len(stops), 1)

    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        spec = load_config(root / "configs/experiments/c1_actor2x_224x126_300ms_v8_observation.json")
        schema = {"model_joint_map": [{"sign": 1, "offset_rad": 0}] * 6, "gripper_joint": 6,
                  "limits": [{"min_position": -6.3, "max_position": 6.3, "max_velocity": .25}] * 6 +
                            [{"min_position": -5.7, "max_position": .5, "max_velocity": .55}],
                  "gripper_policy": {"jaw_opening": {"points": [[0, 0], [-5.7, .085]]}},
                  "workspace": {"floor_z_m": .006, "check_points_end_m": [[0, .092, .035]]}}
        self.control = GraspTargets(spec, schema, [-.43, .08, .772])
        self.schema = schema
        self.q = np.r_[spec["implementation"]["training_start_joint_positions_rad"], -2.95]
        self.obs = {STATE_KEY: self.q, "observation.effort": np.zeros(7)}

    def test_retargets_before_mechanism_reaches_previous_command(self):
        # The joint positions remain measured at the initial pose for both ticks.
        a = self.control.target([1, 0, 0, .6, -1, 1], self.q, 0)
        b = self.control.target([-1, 0, 0, -.6, 1, 1], self.q, 0)
        self.assertGreater(a[-1], self.q[-1])
        self.assertLess(b[-1], self.q[-1])
        self.assertFalse(np.allclose(a[:6], b[:6]))
        self.assertTrue(np.all(np.abs(b-self.q) <= self.control.max_step + 1e-9))
        hold = self.control.target([1]*5 + [-1], self.q, 0)
        drift = self.q + .004
        self.assertTrue(np.array_equal(self.control.target([1]*5 + [-1], drift, 0), hold))

    def test_handoff_debounces_then_ignores_policy_during_close_and_lift(self):
        folder = Path(__file__).resolve().parents[1] / "configs/experiments"
        spec = load_config(folder / "c1_v8_i_guided_handoff.json")
        schema = {"model_joint_map": [{"sign": 1, "offset_rad": 0}] * 6, "gripper_joint": 6,
                  "limits": [{"min_position": -6.3, "max_position": 6.3, "max_velocity": .25}] * 7,
                  "gripper_policy": {"jaw_opening": {"points": [[0, 0], [-5.7, .085]]}},
                  "workspace": {"floor_z_m": .006, "check_points_end_m": [[0, .092, .035]]}}
        control = HandoffTargets(spec, schema, [-.43, .08, .772])
        request = [0, 0, 0, 0, -.8, 1]
        for _ in range(2):
            control.target(request, self.q, 0)
        self.assertEqual(control.phase, "approach")
        self.assertGreater(control.prev[4], 0)
        control.hold_on_gap(self.q, 0)
        for _ in range(3):
            control.target(request, self.q, 0)
        self.assertEqual(control.phase, "close")
        cmd = control.target([1, 1, 1, 1, 1, -1], self.q, 0)
        self.assertEqual(control.prev[4], -1)
        self.assertLess(np.linalg.norm(cmd[:6] - self.q[:6]), 1e-6)
        self.assertTrue(np.array_equal(control.hold_on_gap(self.q, 0), self.q))
        with patch("time.monotonic", return_value=control.started_macro + 53.):
            hold = control.target([-1] * 6, self.q, 0)
        self.assertEqual(control.phase, "contact_unconfirmed")
        np.testing.assert_array_equal(hold, self.q)

    def test_local_handoff_uses_fresh_effort_and_holds_one_jaw_target_through_lift(self):
        spec = load_config(Path(__file__).resolve().parents[1] / "configs/experiments/c1_v8_i_guided_handoff.json")
        control = HandoffTargets(spec, self.schema, [-.43, .08, .772], request_steps=1)
        calls = []
        def predict(prev, fraction, step):
            calls.append(step)
            return dict(raw=[0, 0, 0, 0, -1, 1], stamp=10, age_ms=1, image_state_skew_ms=0,
                        decision=step, signature=policy.signature)
        log = io.StringIO()
        policy = WristPolicy(control, predict, log, 350)
        held_targets = []
        for i in range(15):
            stamp = 100. + .1*i
            obs = dict(self.obs, j7_feedback_s=stamp, j7_stalled=False)
            obs["observation.effort"] = [0.] * 6 + ([0.] if i == 0 else [.38])
            with patch("time.monotonic", return_value=stamp):
                q = policy.select(obs, i, .1*i)
            if control.close_contact.hold_width is not None:
                held_targets.append(q[-1])
        self.assertEqual(calls, [0])
        self.assertEqual(control.phase, "lift")
        self.assertEqual(control.close_contact.status, "contact_estimated")
        np.testing.assert_allclose(held_targets, held_targets[0])
        self.assertGreater(control.prev[2], 0)
        rows = [json.loads(s) for s in log.getvalue().splitlines()]
        self.assertTrue(all("raw" not in r["result"] for r in rows[1:]))
        self.assertEqual(rows[-1]["gripper_torque_nm"], .38)
        self.assertEqual(rows[-1]["contact_state"], "contact_estimated")
        self.assertTrue(rows[-1]["program_action"][2] > 0)

    def test_current_spike_duplicate_feedback_end_stop_and_load_loss(self):
        c = ClosingContact(.32, .16, .0045)
        c.update(0., .030, .1, None, False)
        c.update(.1, .0298, .50, .029, False)
        for _ in range(12):
            c.update(.1, .0298, .50, .029, False)
        c.update(.2, .0296, .10, .029, False)
        self.assertEqual(c.status, "closing")
        c.update(.3, .0294, .50, .029, False)
        c.update(.8, .029, .50, .0285, False)
        self.assertEqual(c.status, "closing")  # a gap broke the load window
        c.update(.9, .0288, .20, .0285, True)
        self.assertEqual(c.status, "checking_contact")
        self.assertEqual(c.hold_width, .0285)
        for stamp in np.arange(1., 2.4, .1):
            c.update(stamp, .0285, .04, .0285, False)
        self.assertEqual(c.status, "contact_unconfirmed")
        end = ClosingContact(.32, .16, .0045)
        end.update(0., .0034, .6, .002, True)
        self.assertEqual(end.status, "empty_close")

    def test_loaded_jaw_moving_past_held_target_does_not_trigger_lift(self):
        c = ClosingContact(.32, .16, .0045)
        for i in range(5):
            c.update(i * .1, .021 - .0001*i, .41, .020, False)
        self.assertEqual(c.status, "checking_contact")
        c.update(.5, .0194, .48, .020, False)
        self.assertEqual(c.status, "contact_unconfirmed")

    def test_fresh_decision_on_repeated_image_and_expired_stream(self):
        def predict(prev, fraction, step):
            if step > 1:
                return {"gap": []}
            return {"stamp": 500, "age_ms": 8, "image_state_skew_ms": -4, "decision": step,
                    "raw": [1-step, step, 0, 0, -1, 1], "signature": policy.signature}
        policy = WristPolicy(self.control, predict, io.StringIO(), 350)
        a = policy.select(self.obs, 0, 0)
        b = policy.select(self.obs, 1, .1)
        self.assertFalse(np.allclose(a, b))
        self.assertEqual(policy.accepted, 2)
        self.assertTrue(np.array_equal(self.q, policy.select(self.obs, 2, .2)))
        policy.last_fresh = time.monotonic() - 1
        with self.assertRaisesRegex(RuntimeError, "fresh"):
            policy.select(self.obs, 3, .3)

    def test_closing_torque_removes_preload_and_stays_latched_after_hold(self):
        with self.assertRaisesRegex(RuntimeError, "device-side"):
            check_device_gripper_guard(self.schema)
        self.schema["gripper_policy"]["closing_guard"] = {"trip_torque_nm": .23, "release_opening_m": .063}
        control = GraspTargets(self.control.spec, self.schema, self.control.origin)
        q = self.q.copy()
        q[-1] = -.16  # Includes apertures below the old 4 mm exemption.
        close = [0., 0., 0., 0., -1., 1.]
        self.assertEqual(control.target(close, q, -.23)[-1], q[-1])
        control.hold_on_gap(q, 0.)
        self.assertEqual(control.target(close, q, 0.)[-1], q[-1])
        self.assertLess(control.target([0, 0, 0, 0, 1, 1], q, 0)[-1], q[-1])

    def test_empty_jaw_can_close_through_recorded_load_in_both_policy_modes(self):
        self.schema["gripper_policy"]["closing_guard"] = dict(
            trip_torque_nm=.23, release_opening_m=.063, limit_closing_on_torque=False)
        check_device_gripper_guard(self.schema)
        handoff = load_config(Path(__file__).resolve().parents[1] / "configs/experiments/c1_v8_i_guided_handoff.json")
        for control in (GraspTargets(self.control.spec, self.schema, self.control.origin),
                        HandoffTargets(handoff, self.schema, self.control.origin, request_steps=1)):
            with self.subTest(mode=type(control).__name__):
                q = self.q.copy()
                for torque in (-.23687458, -.27594662, .24):
                    target = control.target([0., 0., 0., 0., -1., 1.], q, torque)
                    self.assertGreater(target[6], q[6])
                    self.assertLessEqual(target[6] - q[6], control.max_step[6] + 1e-9)
                    q = target
                np.testing.assert_array_equal(control.hold_on_gap(q, -.27594662), q)

    def test_startup_waits_for_fresh_idle_feedback_and_rejects_fault(self):
        obs = dict(positions=self.q, torques=[0.] * 7, temperatures=[25.] * 7,
                   feedback_valid=True, fault=None, feedback_age_ms=[217] * 7)
        stale = SimpleNamespace(**obs)
        fresh = SimpleNamespace(**{**obs, "feedback_age_ms": [1] * 7})
        with patch("time.sleep"):
            wait_for_initial_feedback(iter([stale, fresh]).__next__)
            with patch("time.monotonic", side_effect=[0., 2.]), self.assertRaisesRegex(RuntimeError, "age_ms"):
                wait_for_initial_feedback(lambda: stale)
            stale.fault = "collision"
            with self.assertRaisesRegex(RuntimeError, "collision"):
                wait_for_initial_feedback(iter([stale]).__next__)

    def test_parked_requires_open_measured_jaw_independent_of_gripper_home_angle(self):
        schema = {"home_positions": [0.] * 7, "gripper_joint": 6,
                  "gripper_policy": {"closing_guard": {"trip_torque_nm": .23, "release_opening_m": .063}}}
        parked = dict(safety_state="Idle", enable_state="Disabled", is_torqued=False, disable_pending=False,
                      fault=None, feedback_valid=True, motor_errors=[None] * 7, feedback_age_ms=[15] * 7,
                      positions=[0.] * 6 + [-4.], gripper={"opening_m": .065}, torques=[0.] * 7)
        self.assertTrue(parked_after_release(parked, schema))
        for change in ({"gripper": {"opening_m": .028}}, {"positions": [.1] + [0.] * 5 + [-4.]},
                       {"disable_pending": True}, {"feedback_age_ms": [0] * 6 + [110]}):
            with self.subTest(change=change):
                self.assertFalse(parked_after_release({**parked, **change}, schema))

    def test_interrupted_preparation_only_requests_device_park_when_released(self):
        guard = {"trip_torque_nm": .23, "release_opening_m": .063}
        opened = dict(safety_state="Armed", is_torqued=True, enable_state="Enabled", disable_pending=False,
                      fault=None, collision=None, feedback_valid=True, motor_errors=[None] * 7,
                      feedback_age_ms=[20] * 7, gripper={"opening_m": .065, "stalled": False}, torques=[0.] * 7)
        self.assertTrue(can_request_guarded_park(opened, guard))
        for change in ({"safety_state": "Moving"}, {"feedback_age_ms": [0] * 6 + [None]},
                       {"gripper": {"opening_m": .002, "stalled": False}}, {"torques": [0.] * 6 + [.23]},
                       {"collision": {"active": True}}):
            with self.subTest(change=change):
                self.assertFalse(can_request_guarded_park({**opened, **change}, guard))

    def test_set_down_requires_supported_pose_then_measured_opening_and_low_load(self):
        cfg = dict(self.schema["gripper_policy"], closing_guard={"trip_torque_nm": .23, "release_opening_m": .063})
        for height, opening, load, success in ((.028, .065, .01, True), (.038, .065, .01, False),
                                               (.028, .027, .01, False), (.028, .065, .25, False)):
            with self.subTest(height=height, opening=opening, load=load):
                moves = []
                clock = iter(np.arange(0., 20., .05))
                stamp = iter(np.arange(50., 90., .05))
                def read():
                    return dict(tcp={"xyz_m": [0., 0., height]}, timestamp=next(stamp), feedback_valid=True,
                                feedback_age_ms=[20]*7, gripper={"opening_m": opening if moves else .027},
                                torques=[0.]*6+[load], positions=self.q)
                with patch("time.monotonic", side_effect=lambda: next(clock)), patch("time.sleep"):
                    if success:
                        release_at_surface(read, lambda obs: None, lambda q, j: moves.append(j),
                                           np.array([0., 0., .028]), cfg)
                        self.assertTrue(moves)
                    else:
                        with self.assertRaises(RuntimeError):
                            release_at_surface(read, lambda obs: None, lambda q, j: moves.append(j),
                                               np.array([0., 0., .028]), cfg)
                        if height > .031:
                            self.assertFalse(moves)

    def test_two_request_inspection_latches_measured_joints_and_ends_open(self):
        spec = load_config(Path(__file__).resolve().parents[1] / "configs/experiments/c1_v8_i_guided_handoff.json")
        control = HandoffTargets(spec, self.schema, [-.43, .08, .772], request_steps=2, observe_handoff_s=20.)
        request = [0, 0, 0, 0, -.9, 1]
        control.target(request, self.q, 0)
        control.hold_on_gap(self.q, 0)
        control.target(request, self.q, 0)
        self.assertEqual(control.phase, "approach")
        np.testing.assert_array_equal(control.target(request, self.q, 0), self.q)
        self.assertEqual(control.phase, "observe_handoff")
        with patch("time.monotonic", return_value=control.started_macro + 21.):
            np.testing.assert_array_equal(control.target([-1]*6, self.q + .002, 0), self.q)
        self.assertEqual(control.phase, "handoff_observed")
        control.reset()
        self.assertEqual(control.phase, "approach")
        self.assertIsNone(control.inspection_joints)

    def test_preclose_descent_keeps_jaw_open_until_measured_arrival(self):
        spec = load_config(Path(__file__).resolve().parents[1] / "configs/experiments/c1_v8_i_guided_handoff.json")
        schema = {"model_joint_map": [{"sign": 1, "offset_rad": 0}] * 6, "gripper_joint": 6,
                  "limits": [{"min_position": -6.3, "max_position": 6.3, "max_velocity": .25}] * 7,
                  "gripper_policy": {"jaw_opening": {"points": [[0, 0], [-5.7, .085]]}},
                  "workspace": {"floor_z_m": .008, "check_points_end_m": []}}
        control = HandoffTargets(spec, schema, [-.43, .08, .772], preclose_descent_m=.01)
        q = self.q.copy()
        request = [0, 0, 0, 0, -1, 1]
        for _ in range(4):
            control.target(request, q, 0.)
        self.assertEqual(control.phase, "descend")
        self.assertGreater(control.prev[4], 0.)
        start = control.started_macro
        with patch("time.monotonic", return_value=start + .1):
            control.target(request, q, 0.)
        self.assertLess(control.prev[2], 0.)
        # A slow descent must not enter the lift on the close/lift clock.
        delay = spec["implementation"]["pose_handoff"]["close_duration_s"] + 60.
        with patch("time.monotonic", return_value=start + delay):
            control.target(request, q, 0.)
        self.assertEqual(control.phase, "descend")
        self.assertGreater(control.prev[4], 0.)
        for i in range(80):
            with patch("time.monotonic", return_value=start + delay + i * .1):
                q = control.target(request, q, 0.)
            if control.phase == "close":
                break
        self.assertEqual(control.phase, "close")
        self.assertGreater(control.started_macro, start)
        self.assertEqual(control.prev[4], -1.)

    def test_extended_run_keeps_trained_time_scale(self):
        requests = []
        def predict(prev, fraction, step):
            requests.append((step, fraction))
            return {"warming": True}
        policy = WristPolicy(self.control, predict, io.StringIO(), 350)
        for step in (policy.horizon // 2, policy.horizon, policy.horizon + 17):
            policy.packet(step)
        self.assertEqual([v for _, v in requests], [.5, 1., 1.])
        self.assertEqual(requests[-1][0], policy.horizon + 17)
