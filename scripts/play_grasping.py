"""Run the learned RGB grasp policy, then physically transfer each grasped cube."""

import argparse
import json
import os
from pathlib import Path
import signal
import shutil
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--outdir", required=True)
parser.add_argument("--objects", type=int, choices=range(9))
parser.add_argument("--cycles", type=int, default=1, help="0 repeats until stopped")
parser.add_argument("--stream", action="store_true")
parser.add_argument("--realtime", action="store_true")
parser.add_argument("--server-ip", default=os.environ.get("PUBLIC_IP", "127.0.0.1"))
parser.add_argument("--seed", type=int, default=20261118)
parser.add_argument("--trace-last", action="store_true", help="Record wrist visibility on attempts at the final household object")
parser.add_argument("--config", help="Defaults to the checkpoint run's input-config.json, or C1 for legacy runs")
args = parser.parse_args()
run_config = Path(args.checkpoint).resolve().parent / "input-config.json"
config = Path(args.config) if args.config else (run_config if run_config.exists() else ROOT / "configs/grasping_v1.json")
from grasping.config import load_config
spec = load_config(config)
household = spec.get("household_training", {}).get("enabled", False)
handoff = bool(spec["implementation"].get("pose_handoff"))
visible_block = not household and bool(spec["implementation"].get("camera_visible_spawn"))
single_mesh = household and bool(spec["implementation"].get("visibility_control"))
if args.objects is None:
    args.objects = 1 if visible_block or single_mesh else 3
if single_mesh and args.objects != 1:
    parser.error("This camera-gated mesh experiment places one object per tabletop")
sampled_block = visible_block and args.objects == 1
if spec["implementation"].get("visibility_control") and not (sampled_block or single_mesh):
    parser.error("The visible-or-hold policy was trained with one randomized object slot")
size_mm = [round(x * 1000) for x in spec["implementation"]["object_size_xyz_m"]]
object_label = "household objects" if household else " x ".join(map(str, size_mm)) + " mm block"
if args.trace_last and not household:
    parser.error("--trace-last requires a household config")
if not household and args.objects not in (1, 2, 3):
    parser.error("Legacy C1 supports one to three objects")
sys.argv = [sys.argv[0]]
out = Path(args.outdir).resolve()
out.mkdir(parents=True, exist_ok=True)
(out / "demo-config.json").write_text(json.dumps({
    "args": vars(args), "policy": spec["implementation"]["stage"],
    "scope": object_label, "sample_training_placement": sampled_block,
    "drop_side": "negative world X, beyond x=-0.60m table edge",
    "drop_joint1_rad": -2.72 if household else -2.5, "transfer_minimum_cube_bottom_world_z_m": .91,
    "objects_preserved_between_grasps": True,
    "objects_reset_between_full_cycles": True,
    "physical_grasp_only": True,
}, indent=2))
source = out / "source"
source.mkdir(exist_ok=True)
shutil.copy2(__file__, source / "play_grasping.py")
shutil.copytree(ROOT / "grasping", source / "grasping", dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__"))
(source / "input-config.json").write_text(json.dumps(spec, indent=2))
os.environ["PUBLIC_IP"] = args.server_ip
stopping = False


def stop(*_):
    global stopping
    stopping = True


def report(event, **data):
    record = {"event": event, "time": time.time(), **data}
    print("DEMO " + json.dumps(record), flush=True)
    with (out / "events.jsonl").open("a") as log:
        log.write(json.dumps(record) + "\n")


from isaaclab_physx.app import KitLauncher

launcher = KitLauncher({
    "headless": True, "livestream": 1 if args.stream else 0,
    "enable_cameras": True, "device": "cuda:0", "limit_cpu_threads": 8,
    "multi_gpu": False, "width": 1600, "height": 900,
    "physics": "isaacsim_physx", "experience": str(ROOT / "IsaacLab/apps/isaaclab.python.rendering.kit"),
    "kit_args": (f"--/log/file={out / 'kit.log'} --/renderer/multiGpu/enabled=false --/app/settings/persistent=false"
                 + (" --enable omni.kit.renderer.capture" if args.stream else "")),
})
signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
env = None
exit_code = 0

try:
    import torch
    import warp as wp
    wp.config.enable_backward = False
    from PIL import Image
    from tensordict import TensorDict
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from grasping.scene import prepare_scene, make_config
    from grasping.model import runner_config
    from grasping.demo import ClearingDemoEnv, add_demo_objects

    import random
    count_rng = random.Random(args.seed)
    spec["performance"] = {"fabric": True, "render_hz": 10, "fast_control": True}
    paths = prepare_scene(ROOT / "assets/tabletop_room/tabletop_room.usda", out / "demo_scene.usda", spec)
    cfg = make_config(spec, paths, 1, args.seed, "cuda:0")
    cfg.sim.use_fabric = True
    cfg.sim.render_interval = 12
    cfg.scene.camera.update_period = .1
    cfg.viewer.eye = (1.0, -1.5, 1.55)
    cfg.viewer.lookat = (-.25, .02, .80)
    if household:
        from grasping.demo import add_receiver
        from grasping.household import configure_household
        from grasping.household_demo import HouseholdClearingDemo
        configure_household(cfg, spec, args.seed)
        add_receiver(cfg)
        if args.trace_last:
            from grasping.diagnosis import configure_diagnostics, record_last
            from grasping.scene import wrist_camera_mount
            configure_diagnostics(cfg)
        if handoff:
            from grasping.mesh_handoff import MeshPoseHandoffEnv

            class MeshHandoffDemo(HouseholdClearingDemo, MeshPoseHandoffEnv):
                def reset_policy_history(self):
                    super().reset_policy_history()
                    self.reset_handoff(slice(None))

            env = MeshHandoffDemo(cfg, spec)
            env.execute_grasp = True
        else:
            env = HouseholdClearingDemo(cfg, spec)
    else:
        add_demo_objects(cfg, args.objects)
        if handoff:
            from grasping.pose_handoff import PoseHandoffEnv

            class HandoffDemo(ClearingDemoEnv, PoseHandoffEnv):
                def reset_policy_history(self):
                    super().reset_policy_history()
                    self.reset_handoff(slice(None))

            env = HandoffDemo(cfg, spec, args.objects)
            env.execute_grasp = True
        else:
            env = ClearingDemoEnv(cfg, spec, args.objects)
    env.reset()
    wrapped = RslRlVecEnvWrapper(env, clip_actions=1.0)
    runner = OnPolicyRunner(wrapped, runner_config(spec), log_dir=None, device=env.device)
    runner.load(args.checkpoint, map_location=env.device)
    policy = runner.get_inference_policy(env.device)
    if args.trace_last:
        diagnostic_mount = wrist_camera_mount(env)
    home = env.robot.data.default_joint_pos.torch.clone()
    viewport = None
    phase_label = None
    rgb_provider = None
    if args.stream:
        from pxr import UsdGeom, Gf
        import omni.usd
        import omni.ui as ui
        import omni.kit.viewport.utility as vu
        stage = omni.usd.get_context().get_stage()
        camera = UsdGeom.Camera.Define(stage, "/World/DemoOverview")
        camera.CreateFocalLengthAttr(32)
        camera.CreateHorizontalApertureAttr(36)
        camera.CreateClippingRangeAttr((.02, 100.))
        camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(-.72, -1.65, 1.65), Gf.Vec3d(-.41, .01, .73), Gf.Vec3d(0, 0, 1)).GetInverse())
        overview_window = vu.get_active_viewport_window()
        viewport = overview_window.viewport_api
        viewport.camera_path = str(camera.GetPath())
        viewport.set_texture_resolution((960, 800))
        # Show the exact actor input without adding another render product to
        # the wrist camera or allowing a preview viewport to change its optics.
        camera_window = ui.Window(f"Policy RGB ({env.camera.cfg.width} x {env.camera.cfg.height})", width=400, height=225)
        rgb_provider = ui.ByteImageProvider()
        with camera_window.frame:
            ui.ImageWithProvider(rgb_provider)
        window = ui.Window("Grasp policy demo", width=390, height=150)
        with window.frame:
            with ui.VStack(spacing=8):
                ui.Label(f"RGB grasp policy | {Path(args.checkpoint).stem} | {object_label}")
                ui.Label("Policy aligns. Controller closes and lifts." if handoff else
                         "Grasp: learned policy. Transfer / return: fixed controller.")
                phase_label = ui.Label("Starting...", word_wrap=True)
        for panel in ("Layer", "Render Settings", "Content", "Console"):
            ui.Workspace.show_window(panel, False)
        camera_window.position_x, camera_window.position_y = 1010, 470
        window.position_x, window.position_y = 1010, 710

    def update_preview(rgb=None):
        if rgb_provider is not None:
            import numpy as np
            if rgb is None:
                rgb = env.camera.data.output["rgb"].torch[0, ..., :3].cpu().numpy()
            rgba = np.concatenate((rgb, np.full((*rgb.shape[:2], 1), 255, dtype=np.uint8)), axis=-1)
            rgb_provider.set_bytes_data(rgba.ravel().tolist(), [rgb.shape[1], rgb.shape[0]])

    def phase(name, **data):
        report(name, **data)
        if phase_label is not None:
            phase_label.text = f"Table {cycle} | {name} | remaining: {len(env.remaining)}/{table_count}"
            camera_window.position_x, camera_window.position_y = 1010, 470
            window.position_x, window.position_y = 1010, 710

    def picture(name):
        if args.cycles == 0:
            name = name.split("_", 1)[-1]
        rgb = env.camera.data.output["rgb"].torch[0, ..., :3].cpu().numpy()
        update_preview(rgb)
        Image.fromarray(rgb).save(out / f"{name}_rgb.png")
        if viewport:
            vu.capture_viewport_to_file(viewport, str(out / f"{name}_overview.png"))
            import omni.kit.renderer_capture
            omni.kit.renderer_capture.acquire_renderer_capture_interface().capture_next_frame_swapchain(
                str(out / "editor.png"))

    def positions():
        return [env.object_position(i).tolist() for i in indices]

    class MotionFailure(Exception):
        pass

    def physical_joint_step(q):
        started = time.perf_counter()
        for i in range(12):
            env.set_joint_command(q)
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            if i % (4 if args.stream else 12) == 0:
                env.sim.render()
            env.scene.update(dt=1 / 120)
            contacts = env.scene["arm_contact"].data
            object_force = contacts.normal_force_matrix_w.torch.sum(2)
            other_force = contacts.net_normal_forces_w.torch - object_force
            if (other_force.norm(dim=-1).amax() > 2.0 or
                    object_force[:, env.nonfinger_contacts].norm(dim=-1).amax() > 2.0):
                raise MotionFailure("Unexpected arm contact during fixed trajectory")
        env.common_step_counter += 1
        update_preview()
        if args.realtime:
            time.sleep(max(0., .1 - (time.perf_counter() - started)))
        if stopping:
            raise InterruptedError("Stop requested")

    def move_joints(goal, seconds, carrying=None, require_clearance=False):
        start = env.robot.data.joint_pos.torch.clone()
        steps = max(1, round(seconds * 10))
        minimum_height = 10.
        for step in range(steps):
            t = (step + 1) / steps
            s = t * t * (3 - 2 * t)
            command = start + (goal - start) * s
            if carrying is not None:
                command[:, env.finger_ids] = goal[:, env.finger_ids]
            physical_joint_step(command)
            if carrying is not None:
                p = env.object_position(carrying)
                minimum_height = min(minimum_height, float(p[2]))
                reference = env.grasp_reference_world()[0] if household else p
                separation = float((reference - env.tcp_pose()[0][0]).norm())
                if step % 10 == 0:
                    report("transfer_progress", step=step, object=carrying, position=p.tolist(),
                           separation_m=separation, contact_n=env.finger_forces()[0].tolist())
                if separation > .065 or float(p[2]) < .81:
                    raise MotionFailure(f"Lost object during fixed transfer: {carrying}, {separation=}, {p.tolist()}")
                if require_clearance and float(env.grasp_geometry()[1][0]) < .91:
                    raise MotionFailure("Carried cube has less than 15 cm clearance above the table")
        error = float((env.robot.data.joint_pos.torch[:, env.arm_ids] - goal[:, env.arm_ids]).abs().max())
        report("waypoint_reached", joint_error_rad=error, tcp=env.tcp_pose()[0][0].tolist(),
               minimum_object_center_z_m=minimum_height if carrying is not None else None)
        if error > .12:
            raise MotionFailure(f"Fixed trajectory tracking error: {error}")

    def transfer(index):
        # Raise first, while maintaining the policy's grasp yaw and finger width.
        phase("fixed_raise", object=index)
        # Preserve the commanded compression, not the measured contact position.
        grasp_opening = env.joint_targets[:, env.finger_ids].clone()
        current = env.robot.data.joint_pos.torch.clone()
        raised = home.clone()
        # Extra shoulder elevation leaves clearance for a cube held off-centre.
        if household:
            # Fixed radial clearance waypoint over the front of the workspace.
            raised[:, env.arm_ids[:5]] = raised.new_tensor([0., -1.9963, -2.1010, 1.50, 0.])
        else:
            raised[:, env.arm_ids[1]] += .15
        raised[:, env.finger_ids] = grasp_opening
        raised[:, env.arm_ids[-1]] = current[:, env.arm_ids[-1]]
        move_joints(raised, 3., carrying=index)
        phase("fixed_transfer_left", object=index)
        drop = raised.clone()
        drop[:, env.arm_ids[0]] = -2.72 if household else -2.5
        move_joints(drop, 6., carrying=index, require_clearance=True)
        p = env.object_position(index)
        if float(env.object_max_x(index)) >= -.60:
            raise MotionFailure(f"Object footprint is not outside table: {p.tolist()}")
        picture(f"cycle{cycle}_object{index}_before_release")
        phase("fixed_release", object=index, position=p.tolist())
        opened = drop.clone()
        opened[:, env.finger_ids[0]] = .04
        opened[:, env.finger_ids[1]] = -.04
        move_joints(opened, 2.)
        for _ in range(15):
            physical_joint_step(opened)
        released = env.object_position(index)
        landed = env.in_receiver(index) if household or sampled_block else (float(released[0]) < -.62 and float(released[2]) < .74)
        if not landed:
            raise MotionFailure(f"Object removal was not confirmed: {released.tolist()}")
        env.confirm_removed(index)
        phase("object_removed", object=index, position=released.tolist())
        phase("fixed_return")
        returned = home.clone()
        returned[:, env.finger_ids] = opened[:, env.finger_ids]
        move_joints(returned, 6.)
        move_joints(home, 1.)
        env.reset_policy_history()

    layout = [(-.10, .08)] if args.objects == 1 else [(-.14, .045), (-.065, .05), (-.10, .12)][:args.objects]
    report("ready", checkpoint=str(Path(args.checkpoint).resolve()), objects=args.objects,
           initial_tcp_world_m=env.tcp_pose()[0][0].tolist(), seed=args.seed,
           actor_inputs="RGB and robot state only; object truth used only for success/removal checks",
           stream=args.stream)
    cycle = 0
    results = []
    with torch.inference_mode():
        while not stopping and (args.cycles == 0 or cycle < args.cycles):
            cycle += 1
            table_count = args.objects or (3 if cycle == 1 else count_rng.randint(1, 8))
            env.begin_cycle(table_count if household else (None if sampled_block else layout))
            if env.transfer is not None:
                home = env.transfer.home_q.clone()
            wait_case = None
            if env.visibility is not None:
                from grasping.visibility_control import VISIBLE, EMPTY, MODES
                mode = int(env.visibility.mode[0])
                wait_case = MODES[mode] if mode != VISIBLE else None
                if mode == EMPTY:
                    table_count = 0
                    env.remaining.clear()
            indices = sorted(env.remaining)
            identities = {i: env.items[i]["id"] if household else (object_label if sampled_block else f"cube_{i}") for i in indices}
            if not sampled_block:
                for _ in range(5):
                    physical_joint_step(home)
                env.reset_policy_history()
            phase("cycle_started", cycle=cycle, objects=identities, positions=positions(), wait_case=wait_case)
            picture(f"cycle{cycle}_initial")
            failed_attempts = 0
            failure = None
            try:
                while (env.remaining or wait_case) and not stopping:
                    phase("policy_observe" if wait_case else "policy_grasp", attempt=failed_attempts + 1)
                    obs = env._get_observations()
                    picture(f"cycle{cycle}_remaining{len(env.remaining)}_attempt{failed_attempts+1}")
                    succeeded = False
                    horizon = env.max_episode_length + env.macro_limit if handoff else 200
                    for step in range(env.visibility.horizon if wait_case else horizon):
                        if handoff and ((step >= env.max_episode_length and not env.committed[0])
                                        or env.macro_ticks[0] >= env.macro_limit):
                            break
                        started = time.perf_counter()
                        action = policy(TensorDict(obs, batch_size=[1]))
                        obs, _, _, _, _ = env.step(action)
                        update_preview(obs["rgb"][0, -3:].permute(1, 2, 0).cpu().numpy() if rgb_provider is not None else None)
                        if args.trace_last and len(env.remaining) == 1:
                            record_last(env, diagnostic_mount, out, cycle, failed_attempts + 1, step, obs)
                        if args.realtime:
                            time.sleep(max(0., .1 - (time.perf_counter() - started)))
                        if step % 20 == 0:
                            report("policy_progress", cycle=cycle, step=step, active=env.active_index,
                                   tcp=env.tcp_pose()[0][0].tolist(), positions=positions(),
                                   contact_n=env.finger_forces()[0].tolist(), success=bool(env.success[0]))
                        if env.success[0]:
                            index = env.active_index
                            phase("scripted_grasp_success" if handoff else "learned_grasp_success", object=index, policy_steps=step + 1)
                            picture(f"cycle{cycle}_object{index}_grasp")
                            transfer(index)
                            succeeded = True
                            failed_attempts = 0
                            break
                        if env.unsafe[0] or env.lost[0] or stopping:
                            break
                    if wait_case:
                        break
                    if not succeeded:
                        failed_attempts += 1
                        phase("grasp_failed", consecutive_failures=failed_attempts, unsafe=bool(env.unsafe[0]),
                              lost=bool(env.lost[0]), positions=positions())
                        if failed_attempts >= 3:
                            break
                        move_joints(home, 4.)
                        env.reset_policy_history()
            except MotionFailure as exc:
                failure = str(exc)
                phase("execution_failed", detail=failure, remaining=sorted(env.remaining))
            if (household or sampled_block) and not env.remaining and not all(env.in_receiver(i) for i in indices):
                failure = "One or more released objects left the receiver"
            result = {"cycle": cycle, "cleared": not env.remaining and failure is None, "failure": failure,
                      "removed": table_count - len(env.remaining), "objects": table_count, "identities": identities,
                      "positions": positions(), "remaining": sorted(env.remaining)}
            if wait_case:
                result.update(scene=wait_case, false_start=bool(env.visibility.false_start[0]),
                              max_tcp_drift_mm=1000 * float(env.visibility.peak_drift[0]))
                event = "false_start" if result["false_start"] else "remained_idle"
            else:
                event = "table_cleared" if result["cleared"] else "cycle_incomplete"
            results.append(result)
            (out / "demo-results.json").write_text(json.dumps(results, indent=2))
            phase(event, **result)
            picture(f"cycle{cycle}_finished")
            for _ in range(50 if args.stream else 5):
                # Keep the outcome visible without driving through an obstruction.
                if failure or wait_case:
                    env.sim.render()
                    if args.realtime:
                        time.sleep(.1)
                else:
                    physical_joint_step(home)
    report("finished", cycles=cycle, results=results)
except InterruptedError:
    report("stopped")
except Exception:
    exit_code = 1
    traceback.print_exc()
finally:
    if env is not None:
        env.close()
    launcher.close()
raise SystemExit(exit_code)
