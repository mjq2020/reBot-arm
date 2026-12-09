"""Regression tests for the board duty cycle and unattended retry ordering."""

import sys
import hashlib
import json
import tempfile
import threading
import time
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deployment" / "sg2002"))
try:
    from board_loop import CoolingDue, ThermalGuard, Interlock, parked, supervise
except ModuleNotFoundError as exc:
    if exc.name == "rebot":
        raise unittest.SkipTest("Requires the reBot SDK")
    raise


class BoardServiceTests(unittest.TestCase):
    def test_existing_services_are_reused(self):
        import board_services as b
        with patch.object(b, "listening", return_value=True), patch.object(b.subprocess, "Popen") as launch:
            b.ensure_controller(Mock(), Mock())
            b.ensure_camera(Mock(), Mock())
        launch.assert_not_called()

    def test_cold_controller_and_camera_are_started_once_in_order(self):
        import board_services as b
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            (cwd / "assets").mkdir()
            (cwd / "assets/reBot-DevArm_gripper.urdf").touch()
            live = set()
            def launch(args, **kwargs):
                if args[0] == str(cwd / "armd"):
                    self.assertEqual(kwargs["cwd"], cwd)
                    self.assertIn(str(cwd / "encoder-profile.json"), args)
                    live.add(8765)
                elif args[0] == str(b.VIDEO):
                    self.assertIn(8765, live)
                    live.add(8001)
                return Mock()
            with (patch.object(b, "CONTROL", cwd), patch.object(b, "listening", side_effect=live.__contains__),
                  patch.object(b, "service_exists", return_value=False),
                  patch.object(b, "prepare_can") as can, patch.object(b.subprocess, "Popen", side_effect=launch) as run):
                b.ensure_controller(Mock(), Mock())
                b.ensure_camera(Mock(), Mock())
                b.ensure_controller(Mock(), Mock())
                b.ensure_camera(Mock(), Mock())
            can.assert_called_once()
            self.assertEqual(run.call_count, 4)  # two daemons and their syslog pipes

    def test_service_resets_before_first_cycle_only(self):
        import board_loop as b
        calls = []
        loop = Mock()
        loop.s = None
        loop.reset.side_effect = lambda: calls.append("reset")
        loop.cycle.side_effect = lambda model: calls.append("cycle")
        def two_cycles(connect, cycle, *args):
            cycle()
            cycle()
            raise KeyboardInterrupt()
        with patch.object(b, "supervise", side_effect=two_cycles), self.assertRaises(KeyboardInterrupt):
            b.run_service(loop, Mock(), None)
        self.assertEqual(calls, ["reset", "cycle", "cycle"])

    def test_inference_worker_exits_at_handoff_before_descent(self):
        import board_loop as b
        from contextlib import contextmanager
        loop = Mock()
        loop.observation = [0.] * 6
        loop.marker.exists.return_value = False
        loop.read.return_value = SimpleNamespace(safety_state="Armed", epoch_id=3, positions=[0.] * 7)
        loop.last_epoch = 3
        calls = []
        @contextmanager
        def predictor(path):
            self.assertEqual(path, Path("/selected.cvimodel"))
            calls.append("worker")
            try:
                yield Mock()
            finally:
                calls.append("worker_exit")
        loop.warm_camera.side_effect = lambda *a: calls.append("warm")
        loop.approach.side_effect = lambda p: calls.append("approach")
        loop.settle.side_effect = RuntimeError("begin descent")
        with (patch.object(b, "ensure_camera", side_effect=lambda *a: calls.append("video")),
              patch.object(b, "predictor", predictor), self.assertRaisesRegex(RuntimeError, "begin descent")):
            b.Loop.cycle(loop, Path("/selected.cvimodel"))
        self.assertEqual(calls, ["video", "worker", "warm", "approach", "worker_exit"])

    def test_existing_unready_controller_is_never_duplicated_or_restarted(self):
        import board_services as b
        with (patch.object(b, "service_exists", return_value=True), patch.object(b, "listening", return_value=False),
              patch.object(b.time, "monotonic", side_effect=[0, 11]), patch.object(b.subprocess, "Popen") as launch,
              self.assertRaisesRegex(RuntimeError, "armd exists but port")):
            b.ensure_controller(Mock(), Mock())
        launch.assert_not_called()


class BoardLoopTests(unittest.TestCase):
    def test_superseded_socket_poses_cannot_rewind_sdk_reference_or_hide_replies(self):
        from board_loop import ArmSession, MotorSession
        session = MotorSession(Mock(), client_id="trial")
        session._generation, session._epoch = 1, 3
        obs = SimpleNamespace(timestamp=20., epoch_id=3)
        session.accept_snapshot(120., obs, [None]*7)
        previous = dict(positions=[0.]*7, timestamp=18., safety_state="Armed", enable_state="Enabled",
                        epoch_id=3, lease_holder="trial", feedback_valid=True, motor_errors=[None]*7,
                        gripper_zero={"state": "ok"})
        with patch.object(ArmSession, "_dispatch") as dispatch:
            session._dispatch(previous)
            dispatch.assert_not_called()
            self.assertEqual(session.latest_observation_timed(), (120., obs))
            for update in (dict(timestamp=21.), dict(fault={"code":"WATCHDOG_TIMEOUT"}), dict(epoch_id=4),
                           dict(lease_holder=None), dict(motor_errors=[1]*7), dict(disable_pending=True)):
                changed = dict(previous, **update)
                session._dispatch(changed)
                dispatch.assert_called_with(changed)
            for kind in ("command_ack", "command_reject", "lease_lost", "servo_reject"):
                session._dispatch({"type": kind})
                dispatch.assert_called_with({"type": kind})
        session._generation = None
        with self.assertRaises(Interlock):
            session.accept_snapshot(122., obs, [None]*7)

    def test_buffered_observations_keep_controller_time_after_late_delivery(self):
        from board_loop import ArmSession, MotorSession
        session = MotorSession(Mock(), clock_offset=100.)
        obs = SimpleNamespace(timestamp=2.)
        packet = dict(timestamp=2., positions=[0.]*7, safety_state="Armed", feedback_age_ms=[10]*7,
                      feedback_valid=True, motor_errors=[None]*7)
        with patch.object(ArmSession, "_dispatch"), patch("board_loop.time.monotonic", return_value=108.):
            session._dispatch(packet)
        self.assertEqual(session.generated_at(108., obs), 102.)
        self.assertAlmostEqual(session.feedback_times[-1], 101.99)

    def test_limited_approach_keeps_coupled_joint_motion_towards_target(self):
        from board_geometry import Geometry
        g = Geometry.__new__(Geometry)
        g.limits = [dict(min_position=-2., max_position=2., max_velocity=.25)] * 7
        g.config = {"hz": 10, "translation": .01, "yaw_step": .087}
        g.sign, g.check_path = [1., -1.], Mock()
        pivots = [([0., .1, .2], [0., 0., 1.]), ([0., -.4, .2], [0., 0., 1.])]
        args = ([0.]*7, pivots, [0., 0., .2], [1., 0., 0., 0.], [.006, 0., .2], [1., 0., 0., 0.])
        with patch("board_geometry.solve", return_value=[1.8, 0., 0., 0., 0., .82]):
            clipped = g.step(*args)
            target = g.step(*args, preserve_translation=True)
        self.assertLess(.1*clipped[0] + .4*clipped[1], 0.)
        self.assertGreater(.1*target[0] + .4*target[1], 0.)
        self.assertLessEqual(max(map(abs, target)), .025)
        self.assertEqual(target[2:], [0.]*5)
        g.check_path.assert_called_with(args[0], target)

    def test_lagging_wrist_requests_one_orientation_step_during_approach(self):
        import math
        from board_geometry import Geometry
        g = Geometry.__new__(Geometry)
        g.limits = [dict(min_position=-2., max_position=2., max_velocity=.25)] * 7
        g.config, g.sign, g.check_path = {"hz": 10, "translation": .01, "yaw_step": .087}, [1.], Mock()
        point = [0., 0., .2]
        rot = [1., 0., 0., 0.]
        for yaw in (.02, -1.3):
            wanted = [math.cos(yaw/2), 0., 0., math.sin(yaw/2)]
            with self.subTest(yaw=yaw), patch("board_geometry.solve", return_value=[0.]*6) as solve:
                g.step([0.]*7, [(point, [0., 0., 1.])], point, rot, point, wanted, preserve_translation=True)
                self.assertAlmostEqual(solve.call_args.args[1][-1], max(-.087, yaw))

    def test_native_path_checks_intermediate_clearance_in_both_directions(self):
        import shutil
        import subprocess
        from board_geometry import Geometry

        compiler = shutil.which("cc")
        if not compiler:
            self.skipTest("C compiler unavailable")
        config = {"chain": [([0, 0, 1], [1, 0, 0, 0], [1, 0, 0])]}
        schema = dict(model_joint_map=[dict(sign=-1., offset_rad=.1)],
                      limits=[dict(min_position=-4., max_position=4.)] * 7,
                      workspace=dict(check_points_end_m=[[0., 0., -1.]], floor_z_m=.2))
        g = Geometry(config, schema)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(__file__).resolve().parents[1] / "deployment/sg2002/grasp_path.c"
            lib = Path(tmp) / "libgrasp_path.so"
            subprocess.run([compiler, "-O2", "-shared", "-fPIC", str(source), "-lm", "-o", str(lib)], check=True)
            g.load_path_kernel(lib)
            for start, end in [(-1., 1.), (1., -1.)]:
                a, b = [start] + [0.] * 6, [end] + [0.] * 6
                g.check_path(a, b, 2)
                with self.assertRaisesRegex(ValueError, "Workspace floor"):
                    g.check_path(a, b, 5)
            # Exercise the production six-axis native IK and the portable
            # fallback on the same coupled, velocity-limited target.
            g.config.update(hz=10, translation=.01, yaw_step=.08)
            g.sign = [1., -1., 1., -1., 1., -1.]
            g.limits = [dict(min_position=-2., max_position=2., max_velocity=.25)] * 7
            g.check_path = Mock()
            pivots = [([.04*i, .02*i, .1], axis) for i, axis in enumerate(
                ([0, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0]))]
            q = [1.98, .5, -.3, .1, 0., -.01, 0.]
            args = q, pivots, [.3, .07, .2], [1., 0., 0., 0.], [.31, .05, .19], [.8, 0., .6, 0.]
            self.assertIsNotNone(g.approach_kernel)
            native = g.step(*args, preserve_translation=True)
            g.approach_kernel = None
            portable = g.step(*args, preserve_translation=True)
            self.assertLess(max(abs(a-b) for a, b in zip(native, portable)), 1e-12)

    def test_first_start_reports_interlock_after_profile_is_written(self):
        import board_loop

        pid = 23
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            active, status = root / "active.json", root / "status.json"
            active.write_text(json.dumps(dict(pid=pid, model="i-1200")))
            status.write_text(json.dumps(dict(pid=pid, phase="starting")))
            def publish_fault(_):
                status.write_text(json.dumps(dict(pid=pid, phase="operator_required", error="BUS_LOSS")))

            with (
                patch.multiple(board_loop, ACTIVE=active, STATUS=status, START_LOG=root / "start.log"),
                patch.object(board_loop, "running_pid", side_effect=[None, pid, pid]),
                patch.object(board_loop.subprocess, "Popen", return_value=Mock(pid=pid, poll=lambda: None)),
                patch.object(sys, "argv", ["board_loop.py", "--start"]),
                patch.object(board_loop.time, "sleep", side_effect=publish_fault),
                self.assertRaisesRegex(SystemExit, "BUS_LOSS"),
            ):
                board_loop.start_background()

    def test_selected_weights_and_normalization_reach_the_worker_with_current_motion_settings(self):
        import launch_profile
        from board_loop import predictor

        with tempfile.TemporaryDirectory() as tmp:
            releases = Path(tmp)
            root, alternate = releases / "current", releases / "old"
            root.mkdir()
            alternate.mkdir()
            binary = alternate / "wrist.cvimodel"
            binary.write_bytes(b"test export")
            digest = hashlib.sha256(binary.read_bytes()).hexdigest()
            policy = alternate / "policy.json"
            policy.write_text(json.dumps(dict(source_iteration=42, state_mean=[4.2])))
            (alternate / "settings.json").write_text(json.dumps(dict(model_sha256=digest, lift=0.5)))
            original = dict(model_sha256="original", request_threshold=-0.1, request_steps=2, descent=0.005, lift=0.065)
            (root / "settings.json").write_text(json.dumps(original))
            model = ("stage", 42, digest, hashlib.sha256(policy.read_bytes()).hexdigest())
            with patch.object(launch_profile, "RELEASES", releases), patch.dict(launch_profile.MODELS, test=model):
                c, man, path = launch_profile.load_profile(root, "test", -0.15, 3, 7)
                self.assertEqual((c["request_threshold"], c["request_steps"], c["descent"], c["lift"]),
                                 (-0.15, 3, 0.007, original["lift"]))
                self.assertEqual((path, man["state_mean"]), (binary, [4.2]))
                with patch("board_loop.subprocess.Popen", side_effect=RuntimeError("test worker")) as popen:
                    with self.assertRaisesRegex(RuntimeError, "test worker"), predictor(path):
                        pass
                    self.assertEqual(popen.call_args.args[0][-1], str(binary))
                for args in [(float("nan"), 2, 5), (-0.1, 0, 5), (-0.1, 2, -5)]:
                    with self.assertRaises(ValueError):
                        launch_profile.load_profile(root, "test", *args)
                policy.write_text("{}")
                with self.assertRaisesRegex(ValueError, "normalization"):
                    launch_profile.load_profile(root, "test")
                self.assertEqual(json.loads((root / "settings.json").read_text()), original)

    def test_arbitrary_model_file_uses_its_sibling_manifest_and_current_motion_settings(self):
        import launch_profile as p
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "settings.json").write_text(json.dumps(dict(hz=10, lift=.065, model_sha256="default",
                        request_threshold=-.1, request_steps=2, descent=.005)))
            export = root / "new model"
            export.mkdir()
            weights = export / "trained.cvimodel"
            weights.write_bytes(b"custom")
            manifest = dict(width=224, height=126, history_steps=[9, 6, 3, 0], policy_hz=10,
                            components=["delta_x", "delta_y", "delta_z", "delta_yaw", "request_handoff", "enable_motion"],
                            state_mean=[0.]*27, state_scale=[1.]*27, source_iteration=987)
            policy = export / "policy.json"
            policy.write_text(json.dumps(manifest))
            c, m, actual = p.load_profile(root, model_path=weights, threshold=0., steps=3, descent_mm=4)
            self.assertEqual((actual, m, c["lift"]), (weights, manifest, .065))
            profile = p.profile_summary(c, m)
            self.assertEqual((profile["model"], profile["model_path"], profile["iteration"],
                              profile["handoff_threshold"], profile["handoff_steps"], profile["descent_mm"]),
                             ("custom", str(weights), 987, 0., 3, 4.))
            weights.rename(export / "wrist.cvimodel")
            self.assertEqual(p.load_profile(root, model_path=export)[2], export / "wrist.cvimodel")
            policy.write_text(json.dumps(dict(manifest, state_scale=[0.]*27)))
            with self.assertRaisesRegex(ValueError, "state_scale"):
                p.load_profile(root, model_path=export)
            with self.assertRaisesRegex(ValueError, "Choose either"):
                p.load_profile(root, model="i-1200", model_path=export)

    def test_second_failure_resets_before_long_wait(self):
        actions = []
        trials = iter([False, False, True])

        def cycle():
            actions.append("cycle")
            if next(trials):
                raise KeyboardInterrupt()
            raise TimeoutError()

        with self.assertRaises(KeyboardInterrupt):
            supervise(
                lambda: None,
                cycle,
                lambda: actions.append("reset"),
                lambda: actions.append("stop"),
                lambda *args, **kwargs: None,
                actions.append,
            )
        self.assertEqual(actions, ["cycle", "stop", 5, "cycle", "stop", "reset", 60, "cycle"])

    def test_failed_reset_never_runs_a_grasp(self):
        cycle = Mock(side_effect=ConnectionError)
        reset = Mock(side_effect=[TimeoutError(), KeyboardInterrupt()])
        delay = Mock()
        with self.assertRaises(KeyboardInterrupt):
            supervise(lambda: None, cycle, reset, lambda: None, lambda *a, **k: None, delay)
        self.assertEqual(cycle.call_count, 2)
        self.assertEqual([v.args[0] for v in delay.call_args_list], [5, 60])

    def test_external_stop_is_not_retried(self):
        sleep = Mock()
        with self.assertRaises(Interlock):
            supervise(lambda: None, Mock(side_effect=Interlock()), Mock(), Mock(), Mock(), sleep)
        sleep.assert_not_called()

    def test_temperature_trip_on_any_motor_and_persistent_three_minute_rest(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp, patch("board_loop.event"):
            path = Path(tmp) / "thermal.json"
            t = [3.0]

            def clock():
                return t[0]

            for index in range(7):
                d = ThermalGuard(path, "boot", clock)
                d.set("ready")
                d.guard([59.9] * 7)
                temps = [30] * 7
                temps[index] = 60.0
                with self.assertRaises(CoolingDue):
                    d.guard(temps)
            t[0] += 40  # Returning to the support is not cooling time.
            d.set("cooling")
            t[0] += 179
            d = ThermalGuard(path, "boot", clock)
            self.assertFalse(d.can_resume([54.0] * 7))
            t[0] += 1
            self.assertFalse(d.can_resume([30.0] * 6 + [55.0]))
            self.assertTrue(d.can_resume([54.9] * 7))
            self.assertEqual(ThermalGuard(path, "new boot", clock).rest_remaining(), 180)
            with self.assertRaises(TimeoutError):
                d.can_resume([54.0] * 6)
            with self.assertRaises(TimeoutError):
                d.can_resume([float("nan")] * 7)

    def test_rest_requires_disabled_supported_arm_and_valid_feedback(self):
        obs = dict(
            safety_state="Idle",
            enable_state="Disabled",
            is_torqued=False,
            disable_pending=False,
            fault=None,
            feedback_valid=True,
            motor_errors=[None] * 7,
            feedback_age_ms=[12] * 7,
            positions=[0] * 7,
        )
        schema = {"home_positions": [0] * 7}
        self.assertTrue(parked(obs, schema))
        self.assertTrue(parked(dict(obs, feedback_age_ms=[240] * 7), schema))
        for field in (
            {"enable_state": "Unknown"},
            {"positions": [1] * 7},
            {"is_torqued": True},
            {"feedback_valid": False},
            {"feedback_age_ms": [None] * 7},
        ):
            self.assertFalse(parked(dict(obs, **field), schema))


class CoolingSequenceTests(unittest.TestCase):
    def test_put_down_unload_and_release_before_counting_off_time(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from board_loop import cool_motors

        with tempfile.TemporaryDirectory() as tmp:
            t = [0.0]
            duty = ThermalGuard(Path(tmp) / "duty.json", "boot", lambda: t[0])
            duty.set("parking")
            calls = []
            q = [0.0] * 7

            def sample(client):
                off = "unload" in calls
                return dict(
                    safety_state="Idle" if off else "Armed",
                    enable_state="Disabled" if off else "Enabled",
                    is_torqued=not off,
                    disable_pending=False,
                    feedback_valid=True,
                    fault=None,
                    motor_errors=[None] * 7,
                    feedback_age_ms=[2] * 7,
                    positions=q,
                    action={"id": 1},
                    temperatures=[55.0 if t[0] < 191 else 54.0] * 7,
                )

            def unload(**kwargs):
                calls.append("unload")
                t[0] += 10

            loop = SimpleNamespace(
                thermal=duty,
                schema={"home_positions": q},
                s=SimpleNamespace(unload=unload, close=lambda: calls.append("disconnect")),
                reset=lambda **kwargs: calls.append("set_down_and_reset"),
                opened=lambda obs: True,
                read=lambda: SimpleNamespace(positions=q),
                geometry=SimpleNamespace(check_path=lambda *args: None),
            )

            def sleep(dt):
                self.assertIn("disconnect", calls)
                self.assertEqual(duty.data["at"], 10)
                t[0] += dt

            with (
                patch("board_loop.thermal_observation", side_effect=sample),
                patch("board_loop.event"),
                patch("board_loop.wait", side_effect=sleep),
            ):
                cool_motors(loop, None, lambda: calls.append("connect"))
            self.assertEqual(calls, ["connect", "set_down_and_reset", "unload", "disconnect"])
            self.assertGreaterEqual(t[0], 191)
            self.assertEqual(duty.data["mode"], "ready")


class ParkCommandTests(unittest.TestCase):
    def setUp(self):
        import board_loop as b
        self.b = b
        self.home = [0.] * 7
        self.idle = dict(positions=self.home, temperatures=[32.]*7, safety_state="Idle", enable_state="Disabled",
                         is_torqued=False, disable_pending=False, fault=None, feedback_valid=True,
                         feedback_age_ms=[5]*7, motor_errors=[None]*7, lease_holder=None)
        self.loop = Mock(schema={"home_positions": self.home}, s=None)
        self.loop.marker.exists.return_value = False
        self.events = patch.object(b, "event").start()
        self.addCleanup(patch.stopall)

    def test_already_parked_never_acquires_or_enables(self):
        connect = Mock()
        with patch.object(self.b, "thermal_observation", return_value=self.idle):
            result = self.b.park_and_exit(self.loop, None, connect, standalone=True)
        self.assertTrue(result["parked"])
        connect.assert_not_called()
        self.loop.start_from_pose.assert_not_called()

    def test_loaded_stop_holds_then_sets_down_before_unload_and_releases_last(self):
        b, l = self.b, self.loop
        arm = Mock(has_lease=True)
        l.s = arm
        on = dict(self.idle, safety_state="Moving", enable_state="Enabled", is_torqued=True, lease_holder=b.CLIENT)
        o = SimpleNamespace(positions=self.home, is_torqued=True, fault=None, timestamp=12.)
        l.read.return_value = o
        trace = []
        arm.stop.side_effect = lambda: trace.append("hold")
        l.settle.side_effect = lambda *a, **kw: trace.append("settled")
        l.reset.side_effect = lambda *, for_unload: trace.append(("set_down_and_open", for_unload))
        arm.unload.side_effect = lambda **kw: trace.append("unload")
        arm.close.side_effect = lambda: trace.append("release_lease")
        off = dict(self.idle, lease_holder=b.CLIENT)
        with patch.object(b, "thermal_observation", side_effect=[on, off, off, self.idle]):
            self.assertTrue(b.park_and_exit(l, None, Mock())["parked"])
        self.assertEqual(trace, ["hold", "settled", ("set_down_and_open", True), "unload", "release_lease"])

    def test_saved_load_or_foreign_control_cannot_be_reported_parked(self):
        l, b = self.loop, self.b
        l.marker.exists.return_value = True
        connect = Mock()
        for obs, message in ((self.idle, "Set-down record"), (dict(self.idle, lease_holder="web"), "Another client")):
            with patch.object(b, "thermal_observation", return_value=obs), self.assertRaisesRegex(Interlock, message):
                b.park_and_exit(l, None, connect, standalone=True)
        connect.assert_not_called()

    def test_stop_waits_for_park_and_does_not_signal_a_legacy_grasp(self):
        import signal
        b = self.b
        with tempfile.TemporaryDirectory() as tmp:
            active, status = Path(tmp)/"active", Path(tmp)/"status"
            active.write_text(json.dumps(dict(pid=20)))
            with patch.multiple(b, ACTIVE=active, STATUS=status), patch.object(b.os, "kill") as send:
                with self.assertRaisesRegex(SystemExit, "旧版"):
                    b.stop_running(20)
                send.assert_not_called()
                active.write_text(json.dumps(dict(pid=20, park_on_stop=True)))
                status.write_text(json.dumps(dict(pid=20, phase="stopped", parked=True)))
                with patch.object(b, "running_pid", side_effect=[20, 20, None]), patch.object(b.time, "sleep") as pause:
                    b.stop_running(20)
                send.assert_called_once_with(20, signal.SIGTERM)
                pause.assert_called_once()
                status.write_text(json.dumps(dict(pid=20, phase="park_failed", error="unknown load")))
                with patch.object(b, "running_pid", return_value=20), self.assertRaisesRegex(SystemExit, "unknown load"):
                    b.stop_running(20)

    def test_graceful_signal_parks_after_supervisor_unwinds_but_hold_cancels_it(self):
        import signal
        b = self.b
        for hold in (False, True):
            with (self.subTest(hold=hold), patch.multiple(b, quit_event=threading.Event(),
                  park_on_exit=False, hold_requested=False), patch.object(b, "park_and_exit") as park):
                def cycle_interrupted(*args):
                    b.shutdown_signal(signal.SIGTERM, None)
                    b.shutdown_signal(signal.SIGTERM, None)
                    if hold:
                        b.shutdown_signal(signal.SIGINT, None)
                    b.wait(0)
                def do_park(*args):
                    b.wait(0)  # The normal stop must not interrupt its own park.
                    return {"parked": True}
                park.side_effect = do_park
                with patch.object(b, "supervise", side_effect=cycle_interrupted):
                    if hold:
                        with self.assertRaises(KeyboardInterrupt):
                            b.run_service(self.loop, None, None)
                        park.assert_not_called()
                    else:
                        self.assertEqual(b.run_service(self.loop, None, None), {"parked": True})
                        park.assert_called_once()


class StartupRouteTests(unittest.TestCase):
    def setUp(self):
        from board_geometry import Geometry
        from board_loop import Loop

        self.loop = l = Loop.__new__(Loop)
        l.schema = dict(home_positions=[0.] * 6 + [0.93], gripper_policy={"closed_rad": 0.93})
        l.observation = [0.4, 0.4, 0., 0., 0., 0.]
        l.open_angle = -3.42
        l.guard = dict(release_opening_m=0.063, trip_torque_nm=0.23)
        l.owned, l.parking = False, False
        l.last_read_stamp, l.sample_reused = None, False
        l.marker, l.s, l.thermal = Mock(), Mock(), Mock()
        l.marker.exists.return_value = False
        l.geometry = g = Geometry.__new__(Geometry)
        g.floor, g.points, g.transfer_points = 0.008, [[0, 0, 0]], [[0, 0, 0]]
        g.workspace = dict(box_min_m=[-1.]*3, box_max_m=[1.]*3, keepout_boxes=[])
        g.limits = [dict(min_position=-6., max_position=6.)]*7
        g.fk = lambda q: ([q[0], q[1], 0.15], [1., 0., 0., 0.])
        q = [0.0, 0.4, 0., 0., 0., 0.13, 0.93]
        self.o = o = SimpleNamespace(
            positions=q, commanded_positions=[0.]*7, velocities=[0.]*7, torques=[0.]*7, temperatures=[25.]*7,
            feedback_valid=True, feedback_age_ms=[2]*7, e_stopped=False, fault=None, fault_code=None,
            collision=None, disable_pending=False, is_operational=False, is_torqued=False, safety_state="Idle",
            enable_state="Disabled", gripper_zero={"encoder_turns": 0, "state": "ok"}, epoch_id=1,
            gripper=SimpleNamespace(opening_m=0., stalled=False), tcp=SimpleNamespace(xyz_m=g.fk(q)[0]),
        )
        l.s.motor_errors = [None]*7
        l.s.latest_observation_timed.side_effect = lambda: (time.monotonic(), deepcopy(o))
        def enable(on):
            self.assertTrue(on)
            o.is_operational = o.is_torqued = True
            o.safety_state, o.enable_state = "Armed", "Enabled"
            o.commanded_positions = list(o.positions)

        def move(q, **kwargs):
            o.positions, o.commanded_positions = list(q), list(q)
            o.tcp.xyz_m = g.fk(q)[0]
            if q[6] == l.open_angle:
                o.gripper.opening_m = .065

        def settle(predicate, *args, **kwargs):
            sample = l.read()
            self.assertTrue(predicate(sample))
            return sample

        l.s.torque.side_effect, l.s.move_to.side_effect = enable, move
        l.settle = settle
        self.events = self.enterContext(patch("board_loop.event"))

    def path(self):
        return [call.args[0] for call in self.loop.s.move_to.call_args_list]

    def test_direct_snapshot_uses_its_own_faults_lease_epoch_and_timestamp(self):
        l, o = self.loop, self.o
        l.last_epoch, l.s.client_id, l.s.has_lease = o.epoch_id, "trial", True
        l.s.torque(True)
        record = dict(lease_holder="trial", motor_errors=[None]*7)
        o.timestamp = 11.
        l.s.snapshot.side_effect = lambda conn: (20., record)
        with patch("board_loop.ArmStatus.from_dict", return_value=o):
            self.assertEqual(l.read_snapshot(Mock()), (20., o))
            with self.assertRaisesRegex(TimeoutError, "clock did not advance"):
                l.read_snapshot(Mock())
            o.timestamp += 1
            record["motor_errors"][2] = "Overload"
            with self.assertRaises(Interlock):
                l.read_snapshot(Mock())
            record["motor_errors"][2] = None
            o.epoch_id += 1
            with self.assertRaisesRegex(Interlock, "epoch"):
                l.read_snapshot(Mock())
            record["lease_holder"] = None
            with self.assertRaisesRegex(Interlock, "lease"):
                l.read_snapshot(Mock())

    def test_post_approach_checks_skip_queued_pre_handoff_telemetry(self):
        l, o = self.loop, self.o
        l.last_snapshot_timestamp = 10.
        o.timestamp = 9.
        fresh = deepcopy(o)
        fresh.timestamp = 11.
        last_direct = deepcopy(o)
        last_direct.timestamp = 10.
        l.s.latest_observation_timed.side_effect = [(20., o), (20.5, last_direct), (21., fresh)]
        self.assertIs(l.read_timed(False)[1], fresh)
        self.assertEqual(l.s.wait_for_observation.call_count, 2)

    def test_servo_consumes_live_sdk_packets_and_uses_armd_validity(self):
        l, o = self.loop, self.o
        stamp = time.monotonic() - 1
        o.feedback_age_ms = [240] * 7
        l.s.latest_observation_timed.side_effect = lambda: (stamp, o)
        def next_packet():
            nonlocal stamp
            stamp = time.monotonic()

        l.s.wait_for_observation.side_effect = next_packet
        for _ in range(3):
            self.assertIs(l.read_timed(False, allow_repeat=True)[1], o)
        l.s.wait_for_observation.assert_called_once()
        o.feedback_valid = False
        with self.assertRaisesRegex(TimeoutError, "armd reports invalid"):
            l.read_timed(False)

    def test_manual_offset_and_stale_disabled_setpoint_reset_before_opening(self):
        l, o = self.loop, self.o
        l.reset()
        self.assertEqual(self.path(), [l.schema["home_positions"], [0.] * 6 + [l.open_angle],
                                       l.observation + [l.open_angle]])
        self.assertEqual(self.events.call_args_list[0].kwargs["route"], "via_support")
        self.assertEqual(self.events.call_args.args[0], "observation")
        self.assertEqual(l.last_epoch, o.epoch_id)
        self.assertTrue(l.owned)
        o.commanded_positions[0] += 0.2
        with self.assertRaisesRegex(Interlock, "Arm interlock"):
            l.read()

    def test_blocked_direct_segment_routes_via_support_without_moving_jaw(self):
        l = self.loop
        l.geometry.workspace["keepout_boxes"] = [dict(min_m=[.18, .38, 0.], max_m=[.22, .42, 1.])]
        l.reset()
        self.assertEqual(self.path(), [l.schema["home_positions"], [0.]*6 + [l.open_angle],
                                       l.observation + [l.open_angle]])
        self.assertEqual(self.events.call_args_list[0].kwargs["route"], "via_support")

    def test_second_leg_blocked_or_unknown_load_prevents_enable(self):
        l, o = self.loop, self.o
        l.geometry.workspace["keepout_boxes"] = [dict(min_m=[.38, .38, 0.], max_m=[.42, .42, 1.])]
        with self.assertRaisesRegex(Interlock, "No startup route"):
            l.reset()
        l.geometry.workspace["keepout_boxes"].clear()
        o.gripper.opening_m = 0.018
        with self.assertRaisesRegex(Interlock, "unloaded closed reference"):
            l.reset()
        o.gripper.opening_m = 0.
        l.marker.exists.return_value = True
        with self.assertRaisesRegex(Interlock, "saved load"):
            l.reset()
        l.s.torque.assert_not_called()
        self.assertEqual(self.path(), [])

    def test_indexed_jaw_is_verified_only_after_measured_arrival_at_support(self):
        l, o = self.loop, self.o
        o.gripper_zero["encoder_turns"] = 1
        def verify(parked):
            self.assertTrue(parked.is_torqued)
            self.assertEqual(parked.positions, l.schema["home_positions"])
            l.s.move_to(parked.positions[:6] + [l.open_angle])
        l.verify_parked_gripper = Mock(side_effect=verify)
        l.reset()
        l.verify_parked_gripper.assert_called_once()
        l.s.torque.assert_called_once_with(True)
        self.assertEqual(self.path()[0], l.schema["home_positions"])

    def test_enable_displacement_prevents_first_waypoint(self):
        enable = self.loop.s.torque.side_effect
        def shifted(on):
            enable(on)
            self.o.positions = list(self.o.positions)
            self.o.positions[1] += 0.03
        self.loop.s.torque.side_effect = shifted
        with self.assertRaisesRegex(Interlock, "while establishing a hold"):
            self.loop.reset()
        self.assertEqual(self.path(), [])

    def test_new_process_at_observation_resets_once_then_keeps_observation(self):
        l, o = self.loop, self.o
        l.s.torque.side_effect(True)
        o.positions = l.observation + [l.open_angle]
        o.commanded_positions = list(o.positions)
        o.gripper.opening_m = .065
        l.reset()
        self.assertEqual(self.path(), [[0.] * 6 + [l.open_angle], l.observation + [l.open_angle]])
        l.s.move_to.reset_mock()
        l.reset()
        self.assertEqual(self.path(), [])
        l.s.torque.assert_not_called()
        self.assertEqual(self.events.call_args.args[0], "observation")

    def test_powered_hold_uses_measured_jaw_then_resets_without_torque_toggle(self):
        l, o = self.loop, self.o
        o.enable_state = "Unknown"
        o.positions[6], o.gripper.opening_m = l.open_angle, .065
        before = o.positions[:]
        def adopt(path, body, epoch_id):
            self.assertEqual(epoch_id, o.epoch_id)
            self.assertEqual(path, "/api/v1/motion/adopt_powered_hold")
            self.assertEqual(body["measured_positions"], before)
            l.s.torque.side_effect(True)
        l.s.command.side_effect = adopt
        l.reset()
        l.s.torque.assert_not_called()
        l.s.command.assert_called_once()
        self.assertEqual(self.path(), [[0.] * 6 + [l.open_angle], l.observation + [l.open_angle]])

    def test_powered_hold_refusal_or_saved_load_never_falls_back_to_enable(self):
        from board_loop import ArmdError
        l, o = self.loop, self.o
        o.enable_state = "Unknown"
        o.positions[6], o.gripper.opening_m = l.open_angle, .065
        l.marker.exists.return_value = True
        with self.assertRaisesRegex(Interlock, "saved load"):
            l.reset()
        l.s.command.assert_not_called()
        l.marker.exists.return_value = False
        l.s.command.side_effect = ArmdError("mixed motor states")
        with self.assertRaisesRegex(Interlock, "refused.*mixed"):
            l.reset()
        l.s.torque.assert_not_called()
        self.assertEqual(self.path(), [])

    def test_supported_start_skips_redundant_support_motion(self):
        l, o = self.loop, self.o
        o.positions = [0.] * 6 + [l.open_angle]
        o.gripper.opening_m = .065
        l.reset()
        self.assertEqual(self.path(), [l.observation + [l.open_angle]])

    def test_independent_park_from_offset_stops_at_support_and_opens_there(self):
        l = self.loop
        l.start_from_pose(self.o, for_park=True)
        self.assertEqual(self.path(), [l.schema["home_positions"], [0.]*6 + [l.open_angle]])
        self.assertNotIn("observation", [call.args[0] for call in self.events.call_args_list])

    def test_interrupted_lift_sets_down_before_opening_and_retains_record_on_path_error(self):
        l, o = self.loop, self.o
        l.s.torque.side_effect(True)
        l.owned, l.last_epoch = True, o.epoch_id
        l.c = {"lift": .065}
        l.marker.exists.return_value = True
        support = list(o.tcp.xyz_m)
        l.recorded_support = Mock(return_value=support)
        o.tcp.xyz_m = [support[0]+.015, support[1], support[2]+.030]
        l.open_at = Mock()
        l.mark_released = Mock()
        with self.assertRaisesRegex(Interlock, "differs from saved"):
            l.reset(for_unload=True)
        l.open_at.assert_not_called()
        l.mark_released.assert_not_called()
        moves = []
        o.tcp.xyz_m[0] = support[0]
        def lower(xyz):
            moves.append("lower")
            o.tcp.xyz_m = list(xyz)
        def release(xyz):
            self.assertEqual(o.tcp.xyz_m, support)
            moves.append("open")
            o.gripper.opening_m = .065
        l.vertical, l.open_at = lower, release
        l.mark_released.side_effect = lambda: moves.append("clear_record")
        l.reset(for_unload=True)
        self.assertEqual(moves, ["lower", "open", "clear_record"])

    def test_interrupted_low_approach_retracts_only_with_clear_vertical_path(self):
        l, o = self.loop, self.o
        o.gripper.opening_m, o.positions[6] = .065, l.open_angle
        l.geometry.fk = lambda q: ([q[0], q[1], .15 - q[1] / 3 + q[0] / 3], [1., 0., 0., 0.])
        # Both joints change during the transfer to observation; its diagonal is clear.
        o.tcp.xyz_m = l.geometry.fk(o.positions)[0]
        l.geometry.workspace["keepout_boxes"] = [dict(min_m=[-.01,.39,.043], max_m=[.01,.41,.053])]
        with self.assertRaisesRegex(Interlock, "keep-out"):
            l.reset()
        l.s.torque.assert_not_called()
        l.geometry.workspace["keepout_boxes"].clear()
        def retract(xyz, **kwargs):
            self.assertEqual(kwargs, dict(open_required=True, retreat=True, tolerance=.003))
            o.positions[1] -= (xyz[2] - o.tcp.xyz_m[2]) * 3
            o.commanded_positions = o.positions[:]
            o.tcp.xyz_m = l.geometry.fk(o.positions)[0]
        l.vertical = Mock(side_effect=retract)
        l.reset()
        l.vertical.assert_called_once()
        self.assertEqual(self.path(), [[0.] * 6 + [l.open_angle], l.observation + [l.open_angle]])

    def test_unconfirmed_enable_state_or_motion_cannot_start(self):
        l, o = self.loop, self.o
        o.commanded_positions = list(o.positions)
        o.enable_state = "Unknown"
        with self.assertRaisesRegex(Interlock, "stationary motor feedback"):
            l.reset()
        o.enable_state, o.velocities[0] = "Disabled", 0.1
        with self.assertRaisesRegex(Interlock, "stationary motor feedback"):
            l.reset()
        l.s.torque.assert_not_called()


class ContinuousMotionTests(unittest.TestCase):
    def servo_loop(self, epoch):
        loop = Mock(last_epoch=epoch, c={"hz": 10}, schema={"limits": [{"max_velocity": .25}]*7})
        loop.s.epoch_id = epoch
        loop.s.generated_at.side_effect = lambda received, obs: received
        return loop

    def test_supported_j7_verification_uses_free_travel_and_disables_on_contact(self):
        from board_loop import Loop

        loop = Loop.__new__(Loop)
        loop.jaw = [[0.934, 0.], [-4.766, .085]]
        loop.c = {"open_m": .065}
        loop.open_angle = loop.angle(.065)
        loop.guard = {"trip_torque_nm": .23}
        loop.schema = {"home_positions": [0]*7, "gripper_policy": {"open_rad": -4.766, "closed_rad": .934}}
        loop.marker = Mock()
        loop.marker.exists.return_value = False
        def sample(gap, torque):
            return SimpleNamespace(positions=[0]*6+[loop.angle(gap)], tcp=SimpleNamespace(xyz_m=[0, 0, .15]),
                                   gripper=SimpleNamespace(opening_m=gap, stalled=False),
                                   gripper_zero={"encoder_turns": 1}, torques=[0]*6+[torque])
        loop.opened = lambda o: o.gripper.opening_m >= .063
        loop.await_enable = Mock()
        loop.s = Mock()
        loop.s.command.return_value = {"action_id": 1, "expected_duration_s": 20}
        for start, first in ((.065, .068), (0, .010)):
            with self.subTest(start=start):
                loop.s.reset_mock()
                loop.read = Mock(side_effect=[sample(start, 0), sample(start, .46)])
                with patch("board_loop.event") as logs, self.assertRaisesRegex(Interlock, "jaw_torque"):
                    loop.verify_parked_gripper(sample(start, 0))
                path, body = loop.s.command.call_args.args
                self.assertEqual(path, "/api/v1/action/gripper")
                self.assertAlmostEqual(body["fraction"], first / .085)
                self.assertEqual(logs.call_args.kwargs["reasons"], ["jaw_torque"])
                self.assertEqual(logs.call_args.kwargs["torque_nm"], .46)
                self.assertEqual(body["speed"], .08)
                loop.s.torque.assert_called_once_with(False)
                loop.s.stop.assert_called_once()

    def test_gripper_reference_requires_measured_settle_before_reversal(self):
        from board_loop import Loop
        loop = Loop.__new__(Loop)
        loop.schema = {"home_positions": [0.] * 7, "gripper_policy": {"closed_rad": .9, "open_rad": -4.8}}
        loop.jaw = [[.9, 0.], [-4.8, .085]]
        loop.guard = {"trip_torque_nm": .23}
        loop.marker = Mock()
        loop.marker.exists.return_value = False
        loop.s = Mock()
        loop.s.command.return_value = {"action_id": 9, "expected_duration_s": 1.}
        def sample(stamp, gap, velocity):
            return SimpleNamespace(positions=[0.] * 6 + [loop.angle(gap)], torques=[0.] * 7,
                                   gripper=SimpleNamespace(opening_m=gap, stalled=False),
                                   gripper_zero={"encoder_turns": 1}, tcp=SimpleNamespace(xyz_m=[0., 0., .19]),
                                   action=SimpleNamespace(id=9, state="done"), timestamp=stamp,
                                   velocities=[0.] * 6 + [velocity])
        parked = sample(0, .065, 0.)
        samples = [parked, sample(1., .068, 0.), sample(1.17, .068, .06),
                   sample(1.21, .068, 0.), sample(1.35, .068, 0.), sample(1.43, .068, 0.)]
        loop.read = Mock(side_effect=samples)
        with patch("board_loop.wait"), patch("board_loop.event"):
            loop.move_reference_width(parked, .068)
        self.assertEqual(loop.read.call_count, len(samples))

    def test_vertical_requires_its_own_finished_action_and_measured_arrival(self):
        from board_loop import Loop

        loop = Loop.__new__(Loop)
        start, goal = [0.3, 0., 0.05], [0.3, 0., 0.115]
        o = SimpleNamespace(positions=[0.] * 7, tcp=SimpleNamespace(xyz_m=start),
                            velocities=[0.] * 7, safety_state="Armed", timestamp=1.)
        loop.read = Mock(return_value=o)
        loop.opened = Mock(return_value=True)
        loop.geometry = Mock(floor=0.008)
        loop.geometry.fk.return_value = (start, [1, 0, 0, 0])
        loop.geometry.clearance.return_value = 0.04
        loop.s = Mock()
        loop.s.command.return_value = {"action_id": 42, "expected_duration_s": 5}

        def verify(predicate, timeout, duration):
            o.action = SimpleNamespace(id=41, state="done")
            self.assertFalse(predicate(o))
            o.action.id = 42
            o.action.state = "running"
            self.assertFalse(predicate(o))
            o.action.state = "done"
            self.assertFalse(predicate(o))
            o.timestamp += 2
            with self.assertRaisesRegex(TimeoutError, "65.0 mm"):
                predicate(o)
            o.tcp.xyz_m = list(goal)
            self.assertTrue(predicate(o))
            loop.opened.return_value = False
            with self.assertRaises(Interlock):
                predicate(o)

        loop.settle = verify
        loop.vertical(goal, open_required=True)
        loop.s.command.assert_called_once()
        self.assertEqual(loop.s.command.call_args.args[1]["position"], goal)
        self.assertEqual(loop.s.command.call_args.args[1]["speed"]["linear"], 0.010)
        o.action = SimpleNamespace(id=42, state="running")
        loop.opened.return_value = True

        def verify_retreat(predicate, *_):
            o.tcp.xyz_m = [start[0], 0.005, start[2]]
            self.assertFalse(predicate(o))
            o.tcp.xyz_m[1] = 0.0051
            with self.assertRaisesRegex(Interlock, "5.100 mm exceeds 5.0 mm"):
                predicate(o)

        loop.settle = verify_retreat
        loop.vertical(goal, open_required=True, retreat=True)
        self.assertEqual(loop.s.command.call_args.args[1]["speed"]["linear"], 0.005)
        loop.opened.return_value = False
        loop.s.command.reset_mock()
        with self.assertRaisesRegex(Interlock, "Open jaw required before"):
            loop.vertical(goal, open_required=True, retreat=True)
        loop.s.command.assert_not_called()
        loop.s.servo.assert_not_called()

    def test_warm_camera_uses_only_new_observation_history_for_handoff_and_viewer(self):
        from board_loop import Loop
        import time

        loop = Loop.__new__(Loop)
        t = time.monotonic()
        loop.observed_at = t - 1
        observation = SimpleNamespace(timestamp=12., positions=[0.] * 7, feedback_age_ms=[1] * 7,
                                      tcp=SimpleNamespace(xyz_m=[0.3, 0., 0.1]))
        sender = Mock()
        # Reproduce the 413 ms policy-input age seen on the arm. The independent
        # servo still supplies current feedback when constructing the motion target.
        sender.feedback.side_effect = [(t - .412, observation), (t, observation)] * 5
        sender.timing.return_value = {}
        loop.s = Mock(feedback_times=[t])
        loop.c = dict(hz=10, origin=[0]*3, horizon=100, request_steps=2, request_threshold=-.1,
                      enable_threshold=0, yaw_step=.01, yaw_range=[-1, 1], open_m=.065)
        loop.manifest = loop.schema = {}
        loop.geometry = Mock()
        loop.geometry.approach.return_value = [0.] * 7
        loop.open_angle = 0
        packets = [
            dict(stamp=t, oldest_stamp=old, raw=[0, 0, 0, 0, -.2, enable])
            for old, enable in [(t-1.1, 1), (t-.9, 1), (t-.9, -1), (t-.9, 1), (t-.9, 1)]
        ]
        with (patch("board_loop.observation_data"), patch("board_loop.policy_state", return_value=(b"", {})),
              patch("board_loop.wait"), patch("board_loop.ApproachServo") as servo,
              patch("board_loop.event"), patch("board_loop.publish") as watch):
            servo.return_value.__enter__.return_value = sender
            servo.return_value.timing.return_value = {}
            loop.s.stop.side_effect = lambda: servo.return_value.__exit__.assert_called_once()
            loop.approach(Mock(side_effect=packets))
        rows = [call.args[0] for call in watch.call_args_list]
        self.assertEqual([r["hits"] for r in rows], [0, 1, 0, 1, 2])
        self.assertEqual([r["valid"] for r in rows], [False, True, True, True, True])
        self.assertEqual([r["decision"] for r in rows],
                         ["image_wait", "published", "model_hold", "published", "handoff"])
        self.assertGreaterEqual(rows[-1]["state_age_ms"], 413)
        deadlines = [c.args[1] for c in sender.set_target.call_args_list if c.args[0] is not None]
        self.assertEqual(deadlines, [t + .35, t + .35])
        self.assertEqual(rows[-1]["raw"], packets[-1]["raw"])
        loop.s.stop.assert_called_once()

    def test_servo_interpolates_independently_then_holds_once_on_stall(self):
        from board_loop import ApproachServo
        loop = self.servo_loop(7)
        obs = SimpleNamespace(positions=[0.]*7, commanded_positions=[0.]*7, epoch_id=7)
        loop.read_timed.side_effect = lambda **kwargs: (time.monotonic(), obs)
        loop.opened.return_value = True
        frames, arrived, expired = [], threading.Event(), threading.Event()
        goal = [.02]*6+[0.]
        def send(frame):
            frames.append(list(frame))
            if frame == goal:
                arrived.set()
            if arrived.is_set() and frame == obs.positions:
                expired.set()
        loop.s.servo.side_effect = send
        with ApproachServo(loop, loop.read_timed) as servo:
            self.assertTrue(servo.set_target(goal, time.monotonic()+.3))
            self.assertTrue(arrived.wait(.35))
            self.assertTrue(expired.wait(.6))
            count = len(frames)
            time.sleep(.065)
            self.assertEqual(len(frames), count)
            self.assertFalse(servo.set_target(goal, time.monotonic()-1))
        self.assertTrue(any(0 < f[0] < .02 for f in frames))
        self.assertGreater(frames.count(goal), 1)
        self.assertFalse(servo.thread.is_alive())

    def test_old_controller_samples_cannot_drive_or_send_an_old_hold(self):
        from board_loop import ApproachServo
        loop = self.servo_loop(7)
        loop.s.generated_at.side_effect = lambda received, obs: received - 2.
        obs = SimpleNamespace(timestamp=1., positions=[.1]*7, commanded_positions=[.1]*7, epoch_id=7)
        loop.read_timed.side_effect = lambda: (time.monotonic(), obs)
        with ApproachServo(loop, loop.read_timed) as servo:
            self.assertFalse(servo.set_target([.11]*7, time.monotonic()+1))
            self.assertFalse(servo.done.wait(.06))
        loop.s.servo.assert_not_called()

    def test_sender_feedback_failure_survives_policy_error_and_ends_writes(self):
        from board_loop import ApproachServo
        loop = self.servo_loop(3)
        obs = SimpleNamespace(positions=[0.]*7, commanded_positions=[0.]*7, epoch_id=3)
        loop.read_timed.side_effect = [(time.monotonic(), obs), (time.monotonic(), obs),
                                      TimeoutError("stale motor sample")]
        loop.opened.return_value = True
        with self.assertRaisesRegex(TimeoutError, "stale motor sample"):
            with ApproachServo(loop, loop.read_timed) as servo:
                self.assertTrue(servo.done.wait(.5))
                raise RuntimeError("inference also failed")
        self.assertGreaterEqual(loop.s.servo.call_count, 1)
        self.assertLessEqual(loop.s.servo.call_count, 4)  # Two usable observations.
        self.assertFalse(servo.thread.is_alive())
        self.assertFalse(servo.receiver.is_alive())

    def test_slow_feedback_supplies_two_frames_then_blocks_until_a_new_sample(self):
        from board_loop import ApproachServo
        loop = self.servo_loop(3)
        obs = SimpleNamespace(positions=[0.]*7, commanded_positions=[0.]*7, epoch_id=3)
        entered, resume, pair_sent, third_sent = (threading.Event() for _ in range(4))
        def read():
            if loop.read_timed.call_count > 1:
                entered.set()
                if not resume.wait(1):
                    raise TimeoutError("test feedback stalled")
            return time.monotonic(), obs
        def send(frame):
            if loop.s.servo.call_count == 2:
                pair_sent.set()
            if loop.s.servo.call_count == 3:
                third_sent.set()
        loop.read_timed.side_effect, loop.s.servo.side_effect = read, send
        with ApproachServo(loop, loop.read_timed):
            try:
                self.assertTrue(entered.wait(.5) and pair_sent.wait(.5))
                self.assertFalse(third_sent.wait(.08))
            finally:
                resume.set()
            self.assertTrue(third_sent.wait(.5))

    def test_late_replacement_preserves_bounded_target_and_deadman(self):
        from board_loop import ApproachServo

        loop = self.servo_loop(1)
        obs = SimpleNamespace(timestamp=1., commanded_positions=[0.] * 7, positions=[0.] * 7, motion_limit=None, epoch_id=1)
        loop.read_timed.return_value = time.monotonic(), obs
        servo = ApproachServo(loop, loop.read_timed)
        goal = [.02] * 7
        servo.last_frame = [.005] * 7
        self.assertTrue(servo.set_target(goal, time.monotonic() + 1))
        previous = servo.segment
        self.assertEqual(previous[0], servo.last_frame)
        loop.geometry.check_path.assert_any_call(obs.commanded_positions, goal)
        loop.geometry.check_path.assert_any_call(servo.last_frame, goal)
        updated = servo.updated
        self.assertFalse(servo.set_target([.03] * 7, time.monotonic() - 1))
        self.assertIs(servo.segment, previous)
        self.assertEqual(servo.updated, updated)
        self.assertEqual(servo.timing()["targets_expired"], 1)
        servo.set_target(None)
        self.assertIsNone(servo.segment)
        # When the encoder-based target reverses, replan from the issued frame
        # and stretch the segment to the configured joint speed.
        servo.last_frame = [.025]*7
        self.assertTrue(servo.set_target([-.025]*7, time.monotonic()+1))
        self.assertAlmostEqual(servo.segment[3], .2)

    def test_overrun_does_not_add_another_wait_period(self):
        from board_loop import ApproachServo

        now = [0.]
        obs = SimpleNamespace(timestamp=1., commanded_positions=[0.] * 7, positions=[0.] * 7, motion_limit=None, epoch_id=1)
        loop = self.servo_loop(1)
        loop.read_timed.return_value = (now[0], obs)
        sent = []
        def send(frame):
            now[0] += .024
            sent.append(now[0])
            servo.sample = (now[0], obs)  # Concurrent receiver's next validated sample.
            if len(sent) == 6:
                servo.done.set()
        loop.s.servo.side_effect = send
        with patch("board_loop.time.monotonic", side_effect=lambda: now[0]):
            servo = ApproachServo(loop, loop.read_timed)
            servo.set_target([.01] * 7, 1.)
            servo.done.wait = lambda seconds: now.__setitem__(0, now[0] + seconds)
            servo.run()
            self.assertIsNone(servo.error)
            self.assertEqual(servo.timing()["active_send_hz"], 41.7)
            self.assertEqual(servo.timing()["socket_send_mean_ms"], 24.)
            self.assertEqual(servo.timing()["sent_rad"], [.01] * 7)

    def test_handoff_stop_retry_needs_fresh_unchanged_pose_and_a_reply(self):
        from board_loop import ArmConnectionError, Loop

        timeout = ArmConnectionError("No reply to command within 1.5s")
        before = SimpleNamespace(timestamp=1., epoch_id=7, positions=[0.] * 7,
                                 tcp=SimpleNamespace(xyz_m=[.25, 0., .1]))
        for stamp, epoch, dz, opened, retry, ack in [
            (2., 7, 0., True, True, True), (2., 7, 0., True, True, False),
            (1., 7, 0., True, False, False), (2., 8, 0., True, False, False),
            (2., 7, .01, True, False, False), (2., 7, 0., False, False, False),
        ]:
            with self.subTest(stamp=stamp, epoch=epoch, dz=dz, opened=opened, ack=ack):
                loop = Mock(last_epoch=7)
                loop.policy_steps.return_value = (32, .75)
                loop.s.stop.side_effect = timeout
                loop.s.command.side_effect = None if ack else timeout
                loop.opened.return_value = opened
                loop.read.return_value = SimpleNamespace(timestamp=stamp, epoch_id=epoch, positions=[0.] * 7,
                                                         tcp=SimpleNamespace(xyz_m=[.25, 0., .1 + dz]))
                with patch("board_loop.ApproachServo") as cls, patch("board_loop.event") as log:
                    sender = cls.return_value.__enter__.return_value
                    sender.timing.return_value = {}
                    sender.sample = (0., before)
                    if ack:
                        Loop.approach(loop, Mock())
                    else:
                        with self.assertRaises(ArmConnectionError):
                            Loop.approach(loop, Mock())
                if retry:
                    loop.s.command.assert_called_once_with("/api/v1/motion/stop", epoch_id=7)
                else:
                    loop.s.command.assert_not_called()
                self.assertEqual(any(c.args[0] == "handoff" for c in log.call_args_list), ack)

    def test_policy_uses_controller_validated_sample_without_local_age_cutoff(self):
        from board_loop import ApproachServo

        loop = self.servo_loop(1)
        obs = SimpleNamespace(positions=[0.]*7, commanded_positions=[0.]*7, epoch_id=1)
        loop.read_timed.return_value = (time.monotonic()-1, obs)
        servo = ApproachServo(loop, loop.read_timed)
        self.assertEqual(servo.feedback(), loop.read_timed.return_value)


class VerticalRetryTests(unittest.TestCase):
    def setUp(self):
        from board_loop import Loop

        self.loop = Loop.__new__(Loop)
        self.loop.parking = False
        self.loop.boot = "boot"
        self.loop.c = dict(model_sha256="model", lift=0.065)
        self.loop.guard = dict(release_opening_m=0.060, trip_torque_nm=0.32)
        self.loop.close_sign = 1
        self.loop.schema = {"gripper_policy": {"holding_torque_nm": 0.16}}
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.loop.marker = Path(directory.name) / "support.json"
        self.start = [0.30, 0.0, 0.032]
        self.target = [0.30, 0.0, 0.065]
        self.quat = [1.0, 0.0, 0.0, 0.0]
        self.loop.geometry = Mock(floor=0.008)
        self.loop.geometry.fk.side_effect = lambda q: (q[:3], self.quat)
        self.loop.geometry.clearance.side_effect = lambda q: q[2]
        self.clock = 0.0
        self.commands = []
        self.stops = []
        self.gap = 0.065
        self.drift_again = False
        self.during_hold = lambda o: None
        self.loop.s = Mock()
        self.loop.s.command.side_effect = self.move
        self.loop.s.stop.side_effect = lambda: self.stops.append(self.clock)
        self.loop.read = self.feedback
        for p in (patch("board_loop.time.monotonic", lambda: self.clock),
                  patch("board_loop.wait", self.advance), patch("board_loop.event")):
            p.start()
            self.addCleanup(p.stop)

    def advance(self, seconds):
        self.clock += seconds

    def move(self, path, body):
        self.assertEqual(path, "/api/v1/action/move_to")
        self.commands.append((self.clock, body))
        return dict(action_id=len(self.commands), expected_duration_s=5)

    def feedback(self):
        count = len(self.commands)
        xyz = self.start.copy()
        action = None
        held = count > 0 and len(self.stops) == count
        if held:
            xyz = [0.301, 0.0, 0.045]
            action = SimpleNamespace(id=count, state="cancelled", code="STOPPED")
        elif count:
            drifting = count == 1 or self.drift_again
            xyz = [0.309, 0.0, 0.045] if drifting else self.target.copy()
            action = SimpleNamespace(id=count, state="running" if drifting else "done")
        o = SimpleNamespace(timestamp=self.clock, positions=xyz + [0.0]*4, tcp=SimpleNamespace(xyz_m=xyz),
                            action=action, epoch_id=1, safety_state="Armed", velocities=[0.0]*7,
                            gripper=SimpleNamespace(opening_m=self.gap, stalled=False), torques=[0.0]*6 + [0.2])
        if held:
            self.during_hold(o)
        return o

    def run_open(self):
        self.loop.vertical(self.target, open_required=True, retreat=True)

    def test_stop_wait_and_resume_same_target(self):
        self.run_open()
        self.assertEqual(len(self.stops), 1)
        self.assertEqual(len(self.commands), 2)
        self.assertGreaterEqual(self.commands[1][0] - self.stops[0], 5.0)
        self.assertEqual(self.commands[0][1], self.commands[1][1])
        self.assertEqual(self.commands[1][1]["position"], self.target)

    def test_second_drift_latches(self):
        self.drift_again = True
        with self.assertRaisesRegex(Interlock, "Vertical path drift"):
            self.run_open()
        self.assertEqual(len(self.commands), 2)
        self.assertEqual(len(self.stops), 2)

    def test_persistent_drift_does_not_move_again(self):
        def still_outside(o):
            o.tcp.xyz_m[1] = 0.006

        self.during_hold = still_outside
        with self.assertRaisesRegex(Interlock, "Could not verify stopped vertical motion"):
            self.run_open()
        self.assertEqual(len(self.commands), 1)

    def test_external_interruptions_prevent_retry(self):
        for problem in ("epoch", "action", "jaw", "disconnect", "cooling"):
            with self.subTest(problem=problem):
                self.commands.clear()
                self.stops.clear()

                def interrupt(o):
                    if problem == "epoch":
                        o.epoch_id += 1
                    elif problem == "action":
                        o.action.code = "LEASE_LOST"
                    elif problem == "jaw":
                        o.gripper.opening_m = 0.02
                    elif problem == "cooling":
                        raise CoolingDue()
                    else:
                        raise ConnectionError("disconnected")

                self.during_hold = interrupt
                with self.assertRaises(CoolingDue if problem == "cooling" else Interlock):
                    self.run_open()
                self.assertEqual(len(self.commands), 1)

    def test_loaded_upward_retry_requires_support_and_maintained_contact(self):
        self.gap = 0.015
        for condition in ("missing_marker", "wrong_model", "lost_contact", "changed_gap", "healthy"):
            with self.subTest(condition=condition):
                self.commands.clear()
                self.stops.clear()
                if condition != "missing_marker":
                    model = "other" if condition == "wrong_model" else "model"
                    self.loop.marker.write_text(json.dumps(dict(boot="boot", model=model, xyz=self.start)))

                def load_feedback(o):
                    if condition == "lost_contact":
                        o.torques[6] = 0.01
                    elif condition == "changed_gap":
                        o.gripper.opening_m += 0.001

                self.during_hold = load_feedback
                if condition == "healthy":
                    self.loop.vertical(self.target)
                    self.assertEqual(len(self.commands), 2)
                else:
                    with self.assertRaises(Interlock):
                        self.loop.vertical(self.target)
                    self.assertEqual(len(self.commands), 1)

    def test_interrupted_set_down_resumes_downward_without_releasing_jaw(self):
        self.start, self.target = self.target, self.start
        self.gap = 0.015
        self.loop.marker.write_text(json.dumps(dict(boot="boot", model="model", xyz=self.target)))
        self.loop.vertical(self.target)
        self.assertEqual(len(self.commands), 2)
        self.assertTrue(all(body["position"] == self.target for _, body in self.commands))
        self.assertTrue(self.loop.marker.exists())
