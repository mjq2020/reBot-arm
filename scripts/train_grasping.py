"""Launch/validate the project's RGB grasping baseline on an isolated GPU."""

import argparse
from collections import Counter, deque
import hashlib
import faulthandler
import json
import math
import os
import signal
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from grasping.config import add_config_options, learning_rate_at, load_config, preview, resolve_training_args

parser = argparse.ArgumentParser()
add_config_options(parser)
parser.add_argument("--outdir", help="Output directory (required to run)")
parser.add_argument("--config")
parser.add_argument("--mode", choices=["inspect", "validate", "imitate", "imitate-handoff", "diagnose-grasp", "diagnose-outcomes", "check-randomization", "check-visibility", "replay-hardware", "check-handoff", "check-spawn-grid", "check-tabletops", "validate-clear", "benchmark", "evaluate", "train"], default="train")
parser.add_argument("--teacher-anchors", help="Balanced handoff examples from imitate-handoff")
parser.add_argument("--host-rollout-rgb", action="store_true", help="Store roll-in PPO's RGB trajectory buffer in host RAM")
parser.add_argument("--demo-batches", type=int, default=4, help="Random single-object batches for successful-grasp imitation")
parser.add_argument("--eval-episodes", type=int, default=256)
parser.add_argument("--eval-object-count", type=int, choices=range(1, 9),
                    help="Start every evaluation table with this many randomly sampled identities")
parser.add_argument("--replay-traces", nargs="+", help="Recorded actions.jsonl files, one per simulated lane")
parser.add_argument("--replay-seconds", type=float, default=5.5)
parser.add_argument("--inspect-steps", type=int, default=10)
parser.add_argument("--num-envs", type=int, help="Environments per process")
parser.add_argument("--iterations", type=int)
parser.add_argument("--seed", type=int)
parser.add_argument("--resume")
parser.add_argument("--init-weights", help="Initialize a full-table actor or legacy actor/critic with a fresh optimizer")
parser.add_argument("--save-interval", type=int)
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--fabric", action=argparse.BooleanOptionalAction, default=None, help="Publish physics poses through Fabric")
parser.add_argument("--render-hz", type=int, choices=[10, 30])
parser.add_argument("--benchmark-steps", type=int, default=64)
parser.add_argument("--fast-control", action=argparse.BooleanOptionalAction, default=None, help="Avoid repeated host transfers and synchronous IK inverses")
parser.add_argument("--mini-batches", type=int, help="PPO minibatches per epoch on each rank")
parser.add_argument("--demo-log", help="Completed WebRTC demo directory for residual target diagnostics")
diagnostic_modes = parser.add_mutually_exclusive_group()
diagnostic_modes.add_argument("--diagnose-policy-only", action="store_true", help="Trace the original policy without interventions")
diagnostic_modes.add_argument("--diagnose-hold", action="store_true", help="Compare policy with aperture reopening suppressed after a physical grasped lift")
parser.add_argument("--validation-ids", help="Comma-separated household mesh IDs for physical diagnostics")
parser.add_argument("--validation-random-layout", action="store_true",
                    help="Test fixed mesh identities at seeded training positions and yaw angles")
args = parser.parse_args()
if args.validation_random_layout and (args.mode != "validate" or not args.validation_ids):
    parser.error("--validation-random-layout requires --mode validate and --validation-ids")
if args.config is None:
    version = 5 if args.mode in ("train", "validate-clear") else 1
    args.config = str(ROOT / f"configs/grasping_v{version}.json")
try:
    spec = load_config(args.config, args.overrides)
    resolve_training_args(args, spec)
except (ValueError, OSError) as exc:
    parser.error(str(exc))
full_table = bool(spec.get("table_training"))
if args.host_rollout_rgb and (args.mode != "train" or not spec.get("handoff_rollin")):
    parser.error("--host-rollout-rgb requires roll-in handoff training")
if args.eval_object_count is not None and (args.mode != "evaluate" or not full_table):
    parser.error("--eval-object-count requires full-table evaluation")
if args.resume and args.init_weights:
    parser.error("Use either --resume or --init-weights")
if full_table and (args.mode == "train" or args.resume):
    from grasping.checkpoints import configure_table_checkpoint
    configure_table_checkpoint(spec, args.init_weights, args.resume)
if args.print_config:
    print(preview(args, spec))
    sys.exit(0)
if not args.outdir:
    parser.error("--outdir is required to run")
faulthandler.register(signal.SIGUSR1)
rank = int(os.environ.get("LOCAL_RANK", "0"))
world_size = int(os.environ.get("WORLD_SIZE", "1"))
device = f"cuda:{rank}" if world_size > 1 else args.device
outdir = Path(args.outdir).resolve()
if args.mode == "train" and ((outdir / "resolved-config.json").exists() or any(outdir.glob("model_*.pt"))
                             or any(outdir.glob("rank_*/progress.json"))):
    parser.error("Use a new directory for a training run so existing results are preserved.")
outdir.mkdir(parents=True, exist_ok=True)
if args.mode == "train" and rank == 0:
    try:
        with (outdir / "training-request.json").open("x") as record:
            json.dump(vars(args), record, indent=2)
    except FileExistsError:
        parser.error(f"Another training run has already claimed {outdir}")
rank_dir = outdir / f"rank_{rank}"
rank_dir.mkdir(exist_ok=True)
sys.argv = [sys.argv[0]]


def report(event, **kwargs):
    print("GRASP " + json.dumps({"event": event, "rank": rank, **kwargs}), flush=True)


from isaaclab_physx.app import KitLauncher

launcher = KitLauncher({
    "headless": True, "enable_cameras": True, "device": device,
    "limit_cpu_threads": 8, "multi_gpu": False,
    "physics": "isaacsim_physx", "experience": str(ROOT / "IsaacLab/apps/isaaclab.python.rendering.kit"),
    "kit_args": f"--/log/file={rank_dir / 'kit.log'} --/renderer/multiGpu/enabled=false --/app/settings/persistent=false",
})

exit_code = 0
env = None
try:
    import torch
    import warp as wp
    wp.config.enable_backward = False
    from PIL import Image
    from grasping.scene import prepare_scene, make_config
    from grasping.env import GraspEnv

    table_mode = bool(spec.get("table_training")) and args.mode in ("train", "evaluate", "validate-clear")
    if args.mode == "validate-clear" and not table_mode:
        raise ValueError("validate-clear requires a full-table configuration")
    paths = prepare_scene(ROOT / "assets/tabletop_room/tabletop_room.usda", rank_dir / "training_scene.usda", spec)
    (rank_dir / "scene-paths.json").write_text(json.dumps(paths, indent=2))
    cfg = make_config(spec, paths, args.num_envs, args.seed + rank, device)
    if args.mode == "replay-hardware":
        if not args.replay_traces or len(args.replay_traces) != args.num_envs or not 0 < args.replay_seconds <= 240:
            raise ValueError("Provide one trace per replay lane and a duration in (0, 240] seconds")
        for key in ("camera_rotation_deg", "camera_translation_m", "tcp_calibration_m", "home_joint_offset_deg",
                    "drive_stiffness_fraction", "drive_damping_fraction", "cartesian_command_jitter_m"):
            spec["implementation"]["sim_to_real"][key] = 0.
        spec["implementation"]["transfer_stress"]["camera_local_x_probe_deg"] = 0.
    env_type = GraspEnv
    if spec.get("household_training", {}).get("enabled"):
        from grasping.household import configure_household, HouseholdGraspEnv
        cfg = configure_household(cfg, spec, args.seed + rank)
        env_type = HouseholdGraspEnv
        if table_mode:
            from grasping.table import TableClearingEnv
            from grasping.demo import add_receiver
            add_receiver(cfg)
            cfg.episode_length_s = spec["table_training"]["table_timeout_s"]
            env_type = TableClearingEnv
    handoff = bool(spec["implementation"].get("pose_handoff"))
    if handoff:
        from grasping.pose_handoff import PoseHandoffEnv, handoff_metrics
        if spec.get("household_training"):
            from grasping.mesh_handoff import MeshPoseHandoffEnv
            env_type = MeshPoseHandoffEnv
            if spec.get("handoff_rollin") and args.mode == "train":
                from grasping.rollin_handoff import RollinHandoffEnv
                env_type = RollinHandoffEnv
        else:
            env_type = PoseHandoffEnv
    elif args.mode == "check-handoff":
        raise ValueError("check-handoff requires a pose_handoff preset")
    cfg.sim.use_fabric = args.fabric
    cfg.sim.render_interval = 120 // args.render_hz
    cfg.scene.camera.update_period = 1 / args.render_hz
    if args.mode == "diagnose-grasp":
        from grasping.diagnosis import configure_diagnostics
        if not spec.get("household_training", {}).get("enabled") or not (args.demo_log and args.resume):
            raise ValueError("diagnose-grasp requires a household config, --resume and --demo-log")
        configure_diagnostics(cfg)
    env = env_type(cfg, spec)
    if handoff:
        env.execute_grasp = args.mode in ("evaluate", "check-handoff")
        env.label_actions = bool(spec.get("handoff_guidance")) and args.mode in ("imitate-handoff", "train")
    staged_tables = table_mode and len(env.settings["count_curriculum_policy_steps"]) > 1
    if table_mode and args.mode != "train":
        env.count_max = env.full_table_size
        env.fixed_count = args.eval_object_count
    if args.validation_ids:
        env.fixed_ids = args.validation_ids.split(",")
        env.fixed_validation_layout = not args.validation_random_layout
    obs, _ = env.reset()
    image_height, image_width = obs["rgb"].shape[-2:]
    report("environment_ready", joints=env.robot.joint_names, bodies=env.robot.body_names,
           observations={k: [list(v.shape), str(v.dtype)] for k, v in obs.items()}, device=device,
           fixed_base=env.robot.is_fixed_base,
           local_base_positions=(env.robot.data.root_link_pose_w.torch[:, :3] - env.scene.env_origins).tolist())
    Image.fromarray(obs["rgb"][0, -3:].permute(1, 2, 0).cpu().numpy()).save(rank_dir / "initial_rgb.png")
    if hasattr(env, "records"):
        (rank_dir / "initial-episodes.json").write_text(json.dumps(env.records, indent=2))
    if env.variation is not None:
        (rank_dir / "objects.json").write_text(json.dumps(env.variation.records, indent=2))
        images = obs["rgb"][:, -3:].permute(0, 2, 3, 1).cpu().numpy()
        grid = Image.new("RGB", (image_width * min(8, env.num_envs), image_height * ((env.num_envs + 7) // 8)))
        for i, pixels in enumerate(images):
            grid.paste(Image.fromarray(pixels), ((i % 8) * image_width, (i // 8) * image_height))
        grid.save(rank_dir / "initial_rgb_grid.png")

    if args.mode == "replay-hardware":
        from grasping.hardware_replay import replay
        result = replay(env, args.replay_traces, args.replay_seconds)
        (outdir / "hardware-replay.json").write_text(json.dumps(result, indent=2))
        report("hardware_replay", metrics=[r["metrics"] for r in result])
    elif args.mode == "check-handoff":
        from grasping.pose_handoff import verify_handoff
        result = verify_handoff(env)
        (outdir / "handoff-check.json").write_text(json.dumps(result, indent=2))
        report("handoff_check", **result)
        if not result["passed"]:
            raise RuntimeError("Reference handoff physical check failed")
    elif args.mode == "check-spawn-grid":
        import numpy as np
        from grasping.visibility_control import VISIBLE, EMPTY, OFFSCREEN
        grid = spec["implementation"]["image_spawn_grid"]
        cols, rows = grid["cells_wh"]
        counts = np.zeros((rows, cols), dtype=int)
        modes = Counter()
        correct = Counter()
        partial = 0
        for batch in range(12):
            env.reset()
            mask = (env.camera.data.output["semantic_segmentation"].torch[..., :3] == env.visibility.color).all(-1)
            for lane, m in enumerate(mask.cpu().numpy()):
                mode = int(env.visibility.mode[lane])
                modes[mode] += 1
                y, x = np.nonzero(m)
                visible = len(x) >= env.visibility.cfg["minimum_visible_pixels"]
                correct[mode] += int(visible == (mode == VISIBLE))
                if visible and mode == VISIBLE:
                    counts[int(y.mean()*rows/m.shape[0]), int(x.mean()*cols/m.shape[1])] += 1
                    partial += int(env.visible_spawn.placement[lane] == "grid_partial")
        result = dict(reset_lanes=sum(modes.values()), visible_counts_by_image_cell=counts.tolist(),
                      rendered_partial=partial, requested_counts=[modes[i] for i in (VISIBLE, EMPTY, OFFSCREEN)],
                      correct_labels=[correct[i] for i in (VISIBLE, EMPTY, OFFSCREEN)])
        (outdir / "spawn-grid.json").write_text(json.dumps(result, indent=2))
        report("rendered_spawn_grid", **result)
    elif args.mode == "check-tabletops":
        import numpy as np
        from PIL import ImageDraw
        from pxr import UsdShade
        tables = env.tabletops
        if tables is None:
            raise ValueError("check-tabletops requires tabletop_appearance")
        visible = env.visibility.visible.nonzero().flatten() if env.visibility is not None else []
        lane = int(visible[0]) if len(visible) else 0
        binding = UsdShade.MaterialBindingAPI(env.scene.stage.GetPrimAtPath(env.scene.env_prim_paths[lane] + "/Room/Table/Top"))
        physical = binding.ComputeBoundMaterial("physics")[0].GetPath()
        assert str(physical).endswith("/Room/Materials/Contact")
        panel = Image.new("RGB", (image_width * 3, (image_height + 20) * ((len(tables.names) + 2) // 3)))
        draw = ImageDraw.Draw(panel)
        samples = {}
        settling = {}
        repeat_noise = {}
        for index, name in enumerate(tables.names):
            tables.reset(lane, np.ones(3), material=name)
            env.camera.reset()
            for _ in range(max(2, cfg.num_rerenders_on_reset)):
                env.sim.render()
            first = env.camera.data.output["rgb"].torch[lane, ..., :3].cpu().numpy().astype(np.float32)
            for frame_index in range(8):
                env.camera.reset()
                env.sim.render()
                frame = env.camera.data.output["rgb"].torch[lane, ..., :3].cpu().numpy().copy()
                if frame_index == 6:
                    previous = frame.astype(np.float32)
            settling[name] = float(np.abs(first - frame).mean())
            repeat_noise[name] = float(np.abs(previous - frame).mean())
            assert binding.ComputeBoundMaterial("physics")[0].GetPath() == physical
            # Compare backgrounds at the same wrist/object pose on the same lane.
            left, top = image_width * (index % 3), (image_height + 20) * (index // 3)
            panel.paste(Image.fromarray(frame), (left, top))
            draw.text((left + 2, top + image_height + 1), name, fill="white")
            samples[name] = frame.astype(np.float32)
        panel.resize((panel.width * 2, panel.height * 2), Image.Resampling.NEAREST).save(outdir / "tabletops-wrist.png")
        differences = {f"{a}/{b}": float(np.abs(samples[a] - samples[b]).mean())
                       for i, a in enumerate(tables.names) for b in tables.names[:i]}
        (outdir / "tabletop-check.json").write_text(json.dumps(dict(materials=tables.names, mean_rgb_differences=differences,
                                                                  reset_to_settled_rgb_difference=settling,
                                                                  repeated_frame_difference=repeat_noise,
                                                                  physics_material=str(physical)), indent=2))
        for pair, difference in differences.items():
            # Compare material contrast to this renderer's same-material noise floor.
            a, b = pair.split("/")
            if difference <= max(repeat_noise[a], repeat_noise[b], .5):
                raise RuntimeError(f"Could not distinguish {pair} above repeated-frame variation")
        report("tabletop_check_passed", materials=tables.names, mean_rgb_differences=differences)
    elif args.mode == "check-visibility":
        from grasping.visibility_control import MODES, VISIBLE
        gate = env.visibility
        if gate is None:
            raise ValueError("check-visibility requires a visibility_control configuration")
        env.validation_mode = True
        collected = {}
        for trial in range(12):
            env.reset()
            modes = gate.mode.clone()
            expected = modes == VISIBLE
            if not torch.equal(expected, gate.visible):
                raise RuntimeError(f"RGB visibility labels differ from placement: {modes.tolist()} vs {gate.visible.tolist()}")
            q = env.joint_targets.clone()
            action = torch.ones(env.num_envs, 6, device=device)
            action[:, 5] = -1
            for _ in range(gate.horizon):
                _, reward, *_ = env.step(action)
                assert torch.equal(env.joint_targets, q)
                assert not env.unsafe.any() and not env.success.any()
            idle_reward = reward.clone()
            drift = gate.peak_drift.clone()
            assert (drift < .002).all(), drift
            action[:, 5] = 1
            _, reward, *_ = env.step(action)
            for i, name in enumerate(MODES):
                subset = modes == i
                if subset.any():
                    if i != VISIBLE:
                        assert (reward[subset] <= -gate.cfg["false_enable_cost"]).all()
                        assert (idle_reward[subset] > reward[subset]).all()
                    collected[name] = dict(lanes=int(subset.sum()), max_hold_tcp_drift_mm=float(drift[subset].max()*1000),
                                           mean_hold_reward=float(idle_reward[subset].mean()),
                                           mean_enable_reward=float(reward[subset].mean()))
            if len(collected) == len(MODES):
                break
        assert len(collected) == len(MODES), collected
        (outdir / "visibility-check.json").write_text(json.dumps(collected, indent=2))
        report("visibility_check_passed", **collected)
    elif args.mode == "validate-clear":
        from grasping.validate_table import validate_table
        result = validate_table(env)
        (outdir / "validation.json").write_text(json.dumps(result, indent=2))
        report("table_validation", **result)
        if not result["passed"]:
            raise RuntimeError("Full-table physical checks failed")
    elif args.mode == "imitate-handoff":
        if not (handoff and env.label_actions and world_size == 1
                and spec["household_training"]["split"] == "train"):
            raise ValueError("Handoff imitation requires training identities and one process")
        from grasping.handoff_teacher import pretrain
        (outdir / "input-config.json").write_text(json.dumps(spec, indent=2))
        pretrain(env, spec, outdir, args.init_weights)
    elif args.mode == "imitate":
        if not hasattr(env, "pool") or world_size != 1:
            raise ValueError("Imitation collects household demonstrations in one process")
        from grasping.imitation import train
        (outdir / "input-config.json").write_text(json.dumps(spec, indent=2))
        train(env, spec, outdir, args.demo_batches)
    elif args.mode == "diagnose-outcomes":
        from grasping.outcomes import evaluate_outcomes
        evaluate_outcomes(env, spec, args, outdir)
    elif args.mode == "diagnose-grasp":
        from grasping.diagnosis import run
        run(env, spec, paths, args, outdir)
    elif args.mode == "check-randomization":
        if not hasattr(env, "pool"):
            raise ValueError("Requires a household environment")
        env.validation_mode = True
        checks = []
        grid = Image.new("RGB", (image_width * 8, image_height * min(4, env.num_envs)))
        for count in range(1, 9):
            env.fixed_count = count
            env.reset()
            action = torch.zeros(env.num_envs, 5, device=device)
            action[:, 4] = 1.
            for _ in range(10):
                obs, *_ = env.step(action)
            poses = env.pool.data.body_link_pose_w.torch[:, :, :3] - env.scene.env_origins[:, None]
            assert (env.active.sum(-1) == count).all(), "Wrong number of active identities"
            assert (poses[:, :, 2][~env.active] > 9.9).all(), "Inactive body moved from parking"
            assert (poses[:, :, 2][env.active] > .755).all(), "Active object fell through table"
            assert not env.success.any(), "Hovering above table was incorrectly counted as a grasp"
            assert env.finger_forces().max() < .1, "Finger filter reports contact while hovering"
            images = obs["rgb"][:, -3:].permute(0, 2, 3, 1).cpu().numpy()
            for i in range(min(4, env.num_envs)):
                grid.paste(Image.fromarray(images[i]), ((count-1)*image_width, i*image_height))
            checks.append({"count": count, "episodes": env.records.copy()})
        grid.save(rank_dir / "randomization_grid.png")
        result = {"passed": True, "counts": list(range(1, 9)), "num_envs": env.num_envs,
                  "episodes": checks, "checks": ["active_identity_count", "no_inactive_falling",
                  "active_objects_on_table", "no_false_grasp_while_hovering", "finger_filter_no_false_contact"]}
        (outdir / "randomization-check.json").write_text(json.dumps(result, indent=2))
        report("randomization_check_passed", counts=list(range(1, 9)), num_envs=env.num_envs)
    elif args.mode == "inspect":
        from isaaclab.utils.math import quat_from_euler_xyz
        zeros = torch.zeros(env.num_envs, device=device)
        report("kinematics", tcp=env.tcp_pose()[0][0].tolist(), quat=env.tcp_pose()[1][0].tolist(),
               target_quat=quat_from_euler_xyz(zeros, zeros + torch.pi / 2, zeros)[0].tolist(),
               joint_pos=env.robot.data.joint_pos.torch[0].tolist(),
               jacobian=env.robot.data.body_link_jacobian_w.torch[0, env.jacobian_id].tolist())
        for _ in range(args.inspect_steps):
            obs, *_ = env.step(torch.zeros(env.num_envs, cfg.action_space, device=device))
        Image.fromarray(obs["rgb"][0, -3:].permute(1, 2, 0).cpu().numpy()).save(rank_dir / "settled_rgb.png")
        if env.variation is not None:
            images = obs["rgb"][:, -3:].permute(0, 2, 3, 1).cpu().numpy()
            for i, pixels in enumerate(images):
                grid.paste(Image.fromarray(pixels), ((i % 8) * image_width, (i // 8) * image_height))
            grid.save(rank_dir / "settled_rgb_grid.png")
        camera_state = {"tcp_local": (env.tcp_pose()[0] - env.scene.env_origins).tolist(),
                        "camera_local": (env.camera.data.pos_w.torch - env.scene.env_origins).tolist(),
                        "camera_quat_ros_xyzw": env.camera.data.quat_w_ros.torch.tolist(),
                        "K": env.camera.data.intrinsic_matrices.torch.tolist(),
                        "objects_local": (env.object.data.root_link_pose_w.torch[:, :3] - env.scene.env_origins).tolist()}
        (outdir / "camera-state.json").write_text(json.dumps(camera_state, indent=2))
        report("inspect_passed", rgb_std=obs["rgb"].float().std().item(),
               tcp=env.tcp_pose()[0][0].tolist(), object=env.object.data.root_link_pose_w.torch[0].tolist())
    elif args.mode == "benchmark":
        import cProfile
        import io
        import pstats
        action = torch.zeros(env.num_envs, cfg.action_space, device=device)
        action[:, 2] = -.3
        action[:, 4] = 1.
        if env.visibility is not None:
            action[:, 5] = 1.
        for _ in range(16):
            env.step(action)
        stage_times = {}
        originals = []

        def measure_call(label, function):
            def measured(*positional, **keywords):
                started = time.perf_counter()
                try:
                    return function(*positional, **keywords)
                finally:
                    stage_times[label] = stage_times.get(label, 0.) + time.perf_counter() - started
            return measured

        for owner, name, label in [
            (env, "_apply_action", "controller_and_contacts"),
            (env.scene, "write_data_to_sim", "write_commands"),
            (env.sim, "step", "physics_step"), (env.sim, "render", "render_and_kit_update"),
            (env.scene, "update", "scene_update"), (env, "_get_observations", "observations"),
            (env, "_get_dones", "termination"), (env, "_get_rewards", "reward"),
        ]:
            originals.append((owner, name, getattr(owner, name)))
            setattr(owner, name, measure_call(label, getattr(owner, name)))
        torch.cuda.synchronize()
        began = time.perf_counter()
        initial_rgb = env._get_observations()["rgb"].clone()
        initial_tcp = env.tcp_pose()[0].clone()
        for _ in range(args.benchmark_steps):
            obs, *_ = env.step(action)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - began
        for owner, name, original in originals:
            setattr(owner, name, original)
        result = {"envs": env.num_envs, "steps": args.benchmark_steps,
                  "elapsed_seconds": elapsed, "samples_per_second": env.num_envs * args.benchmark_steps / elapsed,
                  "milliseconds_per_vector_step": elapsed * 1000 / args.benchmark_steps,
                  "fabric": args.fabric, "render_hz": args.render_hz, "fast_control": args.fast_control,
                  "host_wall_seconds_by_stage": stage_times,
                  "rgb_mean_change": (obs["rgb"].float() - initial_rgb.float()).abs().mean().item(),
                  "tcp_mean_change_m": (env.tcp_pose()[0] - initial_tcp).norm(dim=-1).mean().item()}
        Image.fromarray(obs["rgb"][0, -3:].permute(1, 2, 0).cpu().numpy()).save(rank_dir / "benchmark_final_rgb.png")
        profiler = cProfile.Profile()
        profiler.enable()
        for _ in range(16):
            env.step(action)
        torch.cuda.synchronize()
        profiler.disable()
        profiler.dump_stats(str(rank_dir / "profile.pstats"))
        stream = io.StringIO()
        pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(65)
        (rank_dir / "profile.txt").write_text(stream.getvalue())
        (outdir / "benchmark.json").write_text(json.dumps(result, indent=2))
        report("benchmark_finished", **result)
    elif args.mode == "validate":
        env.validation_mode = True
        if env.visibility is not None:
            # Physical grasp feasibility is tested on visible objects in this diagnostic.
            env.visibility.cfg = dict(env.visibility.cfg, empty_probability=0., offscreen_probability=0.)
        if env.visible_spawn is None:
            env.fixed_reset_xy = (-.10, .08)
        env.reset()
        start = (env.grasp_reference_world() if hasattr(env, "pool")
                 else env.object.data.root_link_pose_w.torch[:, :3]).clone()
        obj_quat = env.object.data.root_link_pose_w.torch[:, 3:7]
        target_yaw = torch.atan2(2 * (obj_quat[:, 3] * obj_quat[:, 2] + obj_quat[:, 0] * obj_quat[:, 1]),
                                 1 - 2 * (obj_quat[:, 1].square() + obj_quat[:, 2].square()))
        if hasattr(env, "pool"):
            # Align the fingers across the short dimension of a lying bottle or
            # long bar; a diagnostic must not close along its entire length.
            sizes = torch.tensor([env.items[int(i)]["size_m"][:2] for i in env.target], device=device)
            target_yaw += (sizes[:, 1] > sizes[:, 0]) * (torch.pi / 2)
            # A compact item fits at any yaw. Avoid driving the diagnostic IK to
            # a wrist limit just because one side of a near-square is longer.
            target_yaw = torch.where(sizes.norm(dim=-1) <= .07, env.yaw, target_yaw)
        target_yaw = (target_yaw + torch.pi / 2) % torch.pi - torch.pi / 2
        trace = []
        success_seen = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
        failed_before_success = torch.zeros_like(success_seen)
        valid_success = torch.zeros_like(success_seen)
        for phase, dz, grip, steps in [
            ("approach", .18, 1., 65), ("descend", .003, 1., 35),
            ("close", .003, -1., 20), ("lift", .13, -1., 40), ("hold", .13, -1., 20),
        ]:
            goal = start.clone()
            goal[:, 2] += dz
            for i in range(steps):
                action = torch.zeros(env.num_envs, cfg.action_space, device=device)
                if env.visibility is not None:
                    action[:, 5] = 1.
                action[:, :3] = ((goal - env.tcp_pose()[0]) / .01).clamp(-1, 1)
                if env.variation is not None or hasattr(env, "pool") or env.visible_spawn is not None:
                    # Diagnostic controller uses geometry only to establish
                    # physical feasibility; these are not learned-policy results.
                    action[:, 3] = ((target_yaw - env.yaw) / .0872664626).clamp(-1, 1)
                action[:, 4] = grip
                obs, reward, _, _, _ = env.step(action)
                failed_before_success |= (~valid_success & (env.unsafe | env.lost))
                valid_success |= env.success & ~failed_before_success
                success_seen |= env.success
                if i % 10 == 0 or i == steps - 1:
                    sample = {"phase": phase, "step": i, "tcp": env.tcp_pose()[0][0].tolist(),
                              "object": env.object.data.root_link_pose_w.torch[0, :3].tolist(),
                              "q": env.robot.data.joint_pos.torch[0].tolist(),
                              "contact_n": env.finger_forces()[0].tolist(),
                              "success": env.success[0].item(), "unsafe": env.unsafe[0].item()}
                    trace.append(sample)
                    report("validation_step", **sample)
            Image.fromarray(obs["rgb"][0, -3:].permute(1, 2, 0).cpu().numpy()).save(rank_dir / f"{phase}.png")
            trace.append({"phase_end": phase,
                          "tcp_local": (env.tcp_pose()[0] - env.scene.env_origins).tolist(),
                          "pad_hold_fraction": (env.pad_history.float().mean(-1).tolist()
                                                if getattr(env, "pad_settings", None) else None),
                          "objects_local": (env.object.data.root_link_pose_w.torch[:, :3] - env.scene.env_origins).tolist(),
                          "object_velocities": env.object.data.root_link_vel_w.torch.tolist(),
                          "contact_n_all": env.finger_forces().tolist(),
                          "unsafe_all": env.unsafe.tolist()})
        accepted = (valid_success & env.success) if args.validation_random_layout else success_seen
        result = {"passed": bool(accepted.all()), "per_env_passed": accepted.tolist(),
                  "successful_before_failure": valid_success.tolist(), "final_success": env.success.tolist(),
                  "objects": env.variation.records if env.variation is not None else getattr(env, "records", None),
                  "final_tcp_local": (env.tcp_pose()[0] - env.scene.env_origins).tolist(),
                  "final_objects_local": (env.object.data.root_link_pose_w.torch[:, :3] - env.scene.env_origins).tolist(),
                  "final_object_quat_xyzw": env.object.data.root_link_pose_w.torch[:, 3:7].tolist(),
                  "final_tcp_quat_xyzw": env.tcp_pose()[1].tolist(),
                  "final_finger_positions": env.robot.data.joint_pos.torch[:, env.finger_ids].tolist(),
                  "final_forces_n": env.finger_forces().tolist(), "final_unsafe": env.unsafe.tolist(),
                  "trace": trace, "method": "physical contact grasp, no object attachment"}
        (outdir / "validation.json").write_text(json.dumps(result, indent=2))
        if not accepted.all():
            raise RuntimeError("Physical scripted grasp did not satisfy the stable grasp detector")
        report("physical_grasp_passed")
    elif args.mode == "evaluate":
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner
        from grasping.model import runner_config
        if not args.resume:
            raise ValueError("Evaluation requires --resume checkpoint")
        wrapped = RslRlVecEnvWrapper(env, clip_actions=1.0)
        runner = OnPolicyRunner(wrapped, runner_config(spec), log_dir=None, device=device)
        runner.load(args.resume, map_location=device)
        policy = runner.get_inference_policy(device)
        obs = wrapped.get_observations()
        initial_tcp = env.tcp_pose()[0][0].tolist()
        began = time.perf_counter()
        table_results = []
        mixed_scene = env.visibility is not None
        image_grid = spec["implementation"].get("image_spawn_grid")
        if mixed_scene:
            if image_grid:
                cell_episodes = Counter()
                cell_successes = Counter()
            outcomes = torch.zeros_like(env.visibility.totals)
            object_outcomes = (outcomes.new_zeros((len(env.items), *outcomes.shape))
                               if hasattr(env, "items") else None)
            stress_test = bool(spec["implementation"].get("transfer_stress"))
            if stress_test:
                installations = outcomes.new_zeros((env.num_envs, *outcomes.shape))
                missed_visible = torch.zeros(env.num_envs, device=device, dtype=torch.long)
            if env.tabletops is not None:
                by_material = {name: torch.zeros_like(outcomes) for name in env.tabletops.names}
        if table_mode or mixed_scene:
            if args.eval_episodes < 1:
                raise ValueError("Evaluation requires at least one table")
            # Each lane contributes a fixed quota so short failed tables cannot
            # displace slower successful tables at the end of the evaluation.
            quotas = torch.arange(args.num_envs, device=device) < args.eval_episodes % args.num_envs
            quotas = quotas.long() + args.eval_episodes // args.num_envs
        with torch.inference_mode():
            horizon = env.max_episode_length + (env.macro_limit if handoff else 0)
            if handoff:
                eval_handoffs = torch.zeros_like(env.handoff_counts)
                visible_request_errors = []
            for step in range(horizon * (args.eval_episodes // args.num_envs + 2)):
                if mixed_scene:
                    start_modes = env.visibility.mode.clone()
                    if image_grid:
                        start_cells = env.visible_spawn.image_cells.copy()
                    if object_outcomes is not None:
                        start_targets = env.target.clone()
                    if stress_test:
                        misses = env.visibility.missing_visible.clone()
                    if env.tabletops is not None:
                        start_materials = env.tabletops.current.copy()
                obs, _, dones, extras = wrapped.step(policy(obs))
                if mixed_scene:
                    indices = (dones.bool() & (quotas > 0)).nonzero().flatten()
                    if len(indices):
                        if handoff:
                            eval_handoffs += env.last_handoff[indices].sum(0)
                            seen, requested = env.last_handoff[indices][:, (0, 2)].bool().unbind(1)
                            visible_request_errors.append(env.request_pose_errors[indices[seen & requested]].cpu())
                        outcomes.index_add_(0, start_modes[indices], env.visibility.last_result[indices])
                        if image_grid:
                            from grasping.visibility_control import VISIBLE
                            visible_ids = indices[start_modes[indices] == VISIBLE]
                            for i, success in zip(visible_ids.tolist(), env.visibility.last_result[visible_ids, 1].tolist()):
                                cell = int(start_cells[i])
                                cell_episodes[cell] += 1
                                cell_successes[cell] += int(success)
                        if object_outcomes is not None:
                            bins = start_targets[indices] * outcomes.shape[0] + start_modes[indices]
                            object_outcomes.flatten(0, 1).index_add_(0, bins, env.visibility.last_result[indices])
                        if stress_test:
                            installations[indices, start_modes[indices]] += env.visibility.last_result[indices]
                            missed_visible[indices] += misses[indices]
                        if env.tabletops is not None:
                            ended = indices.tolist()
                            for name, counts in by_material.items():
                                rows = [i for i in ended if start_materials[i] == name]
                                if rows:
                                    counts.index_add_(0, start_modes[rows], env.visibility.last_result[rows])
                        quotas[indices] -= 1
                    if not quotas.any():
                        break
                if table_mode and "table_result" in extras:
                    indices = (dones.bool() & (quotas > 0)).nonzero().flatten()
                    for i, row in zip(indices.tolist(), extras["table_result"][indices].tolist()):
                        cleared, initial, deposited, attempts, unsafe = row
                        table_results.append(dict(env=i, cleared=bool(cleared), initial=initial,
                                                  deposited=deposited, attempts=attempts, unsafe=bool(unsafe)))
                    quotas[indices] -= 1
                if step % 100 == 0:
                    report("evaluation_progress", steps=step, episodes=env.total_episodes, successes=env.total_successes)
                if not mixed_scene and (len(table_results) if table_mode else env.total_episodes) >= args.eval_episodes:
                    break
        result = {"checkpoint": str(Path(args.resume).resolve()), "seed": args.seed,
                  "deterministic": True, "num_envs": args.num_envs,
                  "episodes": env.total_episodes, "successes": env.total_successes,
                  "success_rate": env.total_successes / max(1, env.total_episodes),
                  "initial_tcp_world_m": initial_tcp, "table_top_world_z_m": .76,
                  "elapsed_seconds": time.perf_counter() - began,
                  "scope": spec["implementation"]["stage"],
                  "objects": env.variation.records if env.variation is not None else None}
        if mixed_scene:
            if quotas.any():
                raise RuntimeError("Evaluation ended before all visible/idle episode quotas were filled")
            metrics = env.visibility.metrics(outcomes)
            result.update(episodes=int(outcomes[:, 0].sum()), successes=int(outcomes[:, 1].sum()),
                          success_rate=metrics.get("visible_grasp_rate"), visibility_control=metrics,
                          success_rate_denominator="initially_visible_episodes")
            if handoff:
                result["handoff"] = handoff_metrics(eval_handoffs)
                errors = torch.cat(visible_request_errors)
                pose_stats = {"visible_requests": len(errors)}
                if len(errors):
                    xy, z, yaw, constrained = errors.unbind(1)
                    yaw = yaw[constrained.bool()]
                    pose_stats.update(median_xy_mm=xy.quantile(.5).item(), median_abs_z_mm=z.abs().quantile(.5).item(),
                                      median_signed_z_mm=z.quantile(.5).item(), yaw_constrained_requests=len(yaw))
                    if len(yaw):
                        pose_stats["median_constrained_yaw_deg"] = yaw.quantile(.5).item()
                result["request_pose"] = pose_stats
                if result["handoff"]["requests"]:
                    result["handoff"]["stable_lift_per_request"] = result["successes"] / result["handoff"]["requests"]
            if image_grid:
                result["image_grid_wh"] = image_grid["cells_wh"]
                result["per_initial_image_cell"] = [
                    dict(episodes=cell_episodes[i], successes=cell_successes[i])
                    for i in range(math.prod(image_grid["cells_wh"]))]
            if object_outcomes is not None:
                result["object_split"] = env.settings["split"]
                result["per_object"] = {item["id"]: env.visibility.metrics(counts)
                                        for item, counts in zip(env.items, object_outcomes)}
            if env.tabletops is not None:
                result["per_tabletop"] = {name: env.visibility.metrics(counts) for name, counts in by_material.items()}
            if stress_test:
                missed = int(missed_visible.sum())
                expected = metrics["visible_episodes"] + missed
                result["requested_visible_without_full_view"] = missed
                result["requested_visible_grasp_rate"] = float(outcomes[0, 1]) / expected if expected else None
                result["per_installation"] = [
                    {**env.transfer.installations[i], **env.visibility.metrics(installations[i]),
                     "requested_visible_without_full_view": int(missed_visible[i])}
                    for i in range(env.num_envs)]
        if table_mode:
            if len(table_results) != args.eval_episodes:
                raise RuntimeError("Evaluation ended before every assigned table completed")
            cleared = sum(t["cleared"] for t in table_results)
            result.update(episodes=len(table_results), successes=cleared, success_rate=cleared / len(table_results),
                          table_clear_rate=cleared / len(table_results), tables=table_results,
                          fixed_initial_object_count=args.eval_object_count)
        (outdir / "evaluation.json").write_text(json.dumps(result, indent=2))
        report("evaluation_finished", **result)
    else:
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner
        from grasping.model import runner_config
        wrapped = RslRlVecEnvWrapper(env, clip_actions=1.0)
        train_cfg = runner_config(spec)
        runner = OnPolicyRunner(wrapped, train_cfg, log_dir=str(outdir), device=device)
        if args.host_rollout_rgb:
            runner.alg.store_rollout_rgb_on_host()
        prior_transitions = 0
        if args.init_weights and table_mode:
            initial = torch.load(args.init_weights, map_location=device, weights_only=True)
            actor = runner.alg.get_policy()
            actor.initialize_from_grasp_policy(initial["actor_state_dict"], spec["model"]["initial_action_std"])
            report("table_actor_initialized", checkpoint=str(Path(args.init_weights).resolve()),
                   source_iteration=initial["iter"], critic="fresh", optimizer="fresh",
                   action_std=actor.distribution.std_param.tolist(), iteration=0)
            del initial
        elif args.init_weights and env.visibility is not None:
            initial = torch.load(args.init_weights, map_location=device, weights_only=True)
            actor = runner.alg.get_policy()
            source = initial["actor_state_dict"]
            same_actions = source["distribution.std_param"].shape == actor.distribution.std_param.shape
            transferred_critic = False
            if same_actions:
                if any(source[name].shape != param.shape for name, param in actor.named_parameters()):
                    source_config = Path(args.init_weights).resolve().with_name("resolved-config.json")
                    source_spec = json.loads(source_config.read_text())["spec"]
                    actor.initialize_wider_actor(source, source_spec, spec)
                    report("actor_widened", source_model=source_spec["model"], target_model=spec["model"])
                else:
                    actor.load_state_dict(source)
                if handoff and "request_handoff" not in json.loads(Path(args.init_weights).with_name("input-config.json").read_text())["action"]["components"]:
                    # Keep visual features, motion and gating. The old aperture output
                    # has different units and the critic scored a different task.
                    with torch.no_grad():
                        actor.mlp[-1].weight[4].zero_()
                        actor.mlp[-1].bias[4].zero_()
                        actor.distribution.std_param[4] = spec["model"]["initial_action_std"]
                    report("handoff_output_initialized", row=4)
                elif not spec.get("handoff_rollin"):
                    source_critic = initial["critic_state_dict"]
                    target_critic = runner.alg.critic.state_dict()
                    if (source_critic.keys() == target_critic.keys()
                            and all(source_critic[k].shape == target_critic[k].shape for k in target_critic)):
                        runner.alg.critic.load_state_dict(source_critic)
                        transferred_critic = True
            else:
                actor.initialize_visibility_control(source)
            report("visibility_actor_initialized", checkpoint=str(Path(args.init_weights).resolve()),
                   source_iteration=initial["iter"], critic="transferred" if transferred_critic else "fresh", optimizer="fresh")
        elif args.init_weights:
            retain = spec["model"].get("retain_c3_features", False)
            if retain:
                initial = torch.load(args.init_weights, map_location=device, weights_only=True)
                state = initial["actor_state_dict"]
                actor = runner.alg.get_policy()
                if "encoder.6.coarse.2.weight" in state:
                    actor.load_state_dict(state)
                else:
                    ages = spec["observation"].get("image_history_offsets", [1, 0])
                    if ages[-2:] != [1, 0]:
                        raise ValueError("C3 initialization expects the latest two consecutive frames")
                    actor.initialize_from_c3(state)
                if handoff and "request_handoff" not in json.loads(Path(args.init_weights).with_name("input-config.json").read_text())["action"]["components"]:
                    # Keep visual features, motion and gating. The old aperture output
                    # has different units and the critic scored a different task.
                    with torch.no_grad():
                        actor.mlp[-1].weight[4].zero_()
                        actor.mlp[-1].bias[4].zero_()
                        actor.distribution.std_param[4] = spec["model"]["initial_action_std"]
                    report("handoff_output_initialized", row=4)
                else:
                    runner.alg.critic.load_state_dict(initial["critic_state_dict"])
            else:
                runner.load(args.init_weights, load_cfg={"actor": True, "critic": True}, map_location=device)
            if not retain and spec.get("household_training", {}).get("enabled"):
                # Keep useful visual/motor weights, but let observation moments
                # adapt to the raised pose and new shapes instead of giving old
                # millions of observations overwhelming statistical weight.
                for network in (runner.alg.actor, runner.alg.critic):
                    network.obs_normalizer.count.fill_(1024)
                with torch.no_grad():
                    runner.alg.actor.distribution.std_param.clamp_(min=.35)
            report("weights_initialized", checkpoint=str(Path(args.init_weights).resolve()),
                   optimizer="fresh", iteration=0)
        if table_mode:
            from grasping.table_ppo import VisibilityPenaltySchedule
            visibility_schedule = VisibilityPenaltySchedule(spec["reward"]["approach"].get("enable_visibility_after_contact"))
        if args.resume:
            runner.load(args.resume, map_location=device)
            previous_dir = Path(args.resume).resolve().parent
            previous_spec = json.loads((previous_dir / "resolved-config.json").read_text())["spec"] if staged_tables else {}
            if staged_tables:
                previous_spec["household_training"].setdefault("object_yaw_limits_rad", [-math.pi, math.pi])
            same_course = (staged_tables and previous_spec["success"] == spec["success"]
                           and previous_spec["household_training"] == spec["household_training"])
            previous_progress = previous_dir / f"rank_{rank}/progress.jsonl"
            if not previous_progress.exists():
                previous_progress = previous_dir / "rank_0/progress.jsonl"
            if previous_progress.exists():
                for line in previous_progress.read_text().splitlines():
                    row = json.loads(line)
                    if row["iteration"] == runner.current_learning_iteration:
                        prior_transitions = row.get("cumulative_transitions", row["transitions"])
                        if table_mode and "visibility_penalties" in row:
                            visibility_schedule.restore(row["visibility_penalties"])
                        course = row.get("table_curriculum")
                        if same_course and course and course["schedule"] == env.settings["count_curriculum_policy_steps"]:
                            env.count_max = row["curriculum_max_objects"]
                            env.completed.extend(c == "1" for c in course["recent_results"])
                            env.episodes_since_promotion = course["episodes_since_promotion"]
                            env.reset()
                            (rank_dir / "initial-episodes.json").write_text(json.dumps(env.records, indent=2))
                        break
            runner.current_learning_iteration += 1
            env.common_step_counter = runner.current_learning_iteration * train_cfg["num_steps_per_env"]
        if spec.get("handoff_guidance"):
            import shutil
            source = args.teacher_anchors
            if source is None and (args.init_weights or args.resume):
                source = Path(args.resume or args.init_weights).with_name("teacher-anchors.pt")
            if not source:
                raise ValueError("Provide --teacher-anchors or initialize from an imitate-handoff checkpoint")
            runner.alg.load_anchors(source)
            artifact = outdir / "teacher-anchors.pt"
            if rank == 0 and Path(source).resolve() != artifact.resolve():
                try:
                    os.link(source, artifact)
                except OSError:
                    shutil.copyfile(source, artifact)
            report("handoff_demonstrations_loaded", examples=[len(g) for g in runner.alg.anchors], source=str(source))
        ppo_settings = spec["ppo"]
        schedule = ppo_settings["schedule"]

        if table_mode or schedule in ("fixed", "cosine"):
            if schedule in ("fixed", "cosine"):
                initial_lr = learning_rate_at(ppo_settings, runner.current_learning_iteration)
            else:
                initial_lr = ppo_settings["learning_rate"]
                if args.resume:
                    checkpoint_config = Path(args.resume).resolve().with_name("resolved-config.json")
                    previous_ppo = json.loads(checkpoint_config.read_text())["spec"]["ppo"]
                    if all(previous_ppo.get(k) == ppo_settings[k] for k in ("schedule", "learning_rate", "desired_kl")):
                        initial_lr = runner.alg.optimizer.param_groups[0]["lr"]
            runner.alg.set_learning_rate(initial_lr)
            report("table_learning_rate" if table_mode else "learning_rate", iteration=runner.current_learning_iteration,
                   schedule=schedule, learning_rate=initial_lr, desired_kl=ppo_settings["desired_kl"])
        if table_mode:
            previous_table_counts = env.counters.clone()
            recent_table_counts = deque(maxlen=50)
            env.approach.visibility_penalty_scale = float(visibility_schedule.enabled)
        original_log = runner.logger.log
        last_episode_counts = torch.tensor([env.total_episodes, env.total_successes], device=device)
        last_handoffs = env.handoff_counts.clone() if handoff else None
        handoff_window = deque(maxlen=100) if handoff else None
        rollin = hasattr(env, "rollin_counts")
        if rollin:
            from collections import deque
            last_rollin = env.rollin_counts.clone()
            rollin_window = deque(maxlen=100)
        last_visibility_counts = env.visibility.totals.clone() if env.visibility is not None else None

        class StopTraining(Exception):
            pass

        def log_progress(**values):
            original_log(**values)
            current_counts = torch.tensor([env.total_episodes, env.total_successes], device=device)
            counts = current_counts - last_episode_counts
            last_episode_counts.copy_(current_counts)
            if world_size > 1:
                torch.distributed.all_reduce(counts)
            finished, succeeded = counts.tolist()
            visibility_metrics = {}
            if env.visibility is not None:
                delta = env.visibility.totals - last_visibility_counts
                last_visibility_counts.copy_(env.visibility.totals)
                if world_size > 1:
                    torch.distributed.all_reduce(delta)
                visibility_metrics = env.visibility.metrics(delta)
            if handoff:
                delta = env.handoff_counts - last_handoffs
                last_handoffs.copy_(env.handoff_counts)
                if world_size > 1:
                    torch.distributed.all_reduce(delta)
                approach_metrics = handoff_metrics(delta)
                approach_metrics.pop("stable_lifts")
                handoff_window.append(delta.cpu())
                visibility_metrics.pop("visible_grasp_rate", None)
            if rollin:
                delta = env.rollin_counts - last_rollin
                last_rollin.copy_(env.rollin_counts)
                if world_size > 1:
                    torch.distributed.all_reduce(delta)
                rollin_counts = {k: dict(zip(env.columns, map(int, row))) for k, row in zip(env.groups, delta.tolist())}
                rollin_window.append(delta.cpu())
            table_counts = {}
            if table_mode:
                delta = env.counters - previous_table_counts
                previous_table_counts.copy_(env.counters)
                if world_size > 1:
                    torch.distributed.all_reduce(delta)
                table_counts = dict(zip(env.counter_names, delta.tolist()))
                applied_visibility_scale = env.approach.visibility_penalty_scale
                visibility_schedule.observe(table_counts["attempts_with_contact"], table_counts["attempts"])
                env.approach.visibility_penalty_scale = float(visibility_schedule.enabled)
            samples_per_update = train_cfg["num_steps_per_env"] * args.num_envs * world_size
            cumulative = prior_transitions + (values["it"] - values["start_it"] + 1) * samples_per_update
            if rank == 0:
                writer = runner.logger.writer
                if rollin:
                    for group, row in zip(env.groups, torch.stack(list(rollin_window)).sum(0).tolist()):
                        total, takeovers, positions, correct = row
                        if total:
                            for metric, value in (("student_control", takeovers), ("position_reached", positions),
                                                  ("correct_handoff", correct)):
                                writer.add_scalar(f"Rollin/{group}/{metric}_rate_100_updates", value / total, values["it"])
                            writer.add_scalar(f"Rollin/{group}/visible_episodes_100_updates", total, values["it"])
                if handoff:
                    for name, value in approach_metrics.items():
                        writer.add_scalar("Handoff/" + name, value, values["it"])
                    if approach_metrics.get("visible_episodes"):
                        writer.add_scalar("Handoff/request_rate",
                                          approach_metrics["requests"] / approach_metrics["visible_episodes"], values["it"])
                    win_h = handoff_metrics(torch.stack(list(handoff_window)).sum(0))
                    if win_h.get("visible_episodes"):
                        writer.add_scalar("Handoff/correct_handoff_rate_100_updates", win_h["correct_handoff_rate"], values["it"])
                        writer.add_scalar("Handoff/position_reached_rate_100_updates", win_h["position_reached_rate"], values["it"])
                        writer.add_scalar("Handoff/request_rate_100_updates", win_h["requests"] / win_h["visible_episodes"], values["it"])
                        if win_h.get("requests"):
                            writer.add_scalar("Handoff/false_request_rate_100_updates", win_h["false_request_rate"], values["it"])
                    std_vals = runner.alg.actor.distribution.std_param.detach().cpu().tolist()
                    for comp, std_v in zip(spec["action"]["components"], std_vals):
                        writer.add_scalar(f"Policy/std_{comp}", std_v, values["it"])
                for name, value in visibility_metrics.items():
                    writer.add_scalar("Visibility/" + name, value, values["it"])
                writer.add_scalar("Training/cumulative_environment_steps", cumulative, values["it"])
                if table_mode:
                    writer.add_scalar("Approach/visibility_penalty_scale", applied_visibility_scale, values["it"])
                    recent_table_counts.append(Counter(table_counts))
                    window = sum(recent_table_counts, Counter())
                    if window["attempts"]:
                        writer.add_scalar("Grasp/attempt_min_distance_m_50_updates",
                                          window["attempt_min_distance_sum_um"] / (1e6 * window["attempts"]), values["it"])
                        if "attempts_reaching_pregrasp" in table_counts:
                            writer.add_scalar("Grasp/attempt_pregrasp_rate_50_updates",
                                              window["attempts_reaching_pregrasp"] / window["attempts"], values["it"])
                    for tag, num, den in (("Table/clear_rate_50_updates", "cleared", "tables"),
                                          ("Grasp/attempt_contact_rate_50_updates", "attempts_with_contact", "attempts"),
                                          ("Grasp/attempt_success_rate_50_updates", "grasps", "attempts")):
                        if window[den]:
                            writer.add_scalar(tag, window[num] / window[den], values["it"])
                    for tag, num, den in (("Table/clear_rate", "cleared", "tables"),
                            ("Grasp/attempt_success_rate", "grasps", "attempts"),
                            ("Grasp/last_item_success_rate", "last_grasps", "last_attempts"),
                            ("Grasp/edge_success_rate", "edge_grasps", "edge_attempts"),
                            ("Table/attempts_per_deposit", "finished_table_attempts", "finished_table_deposits")):
                        if table_counts[den]:
                            writer.add_scalar(tag, table_counts[num] / table_counts[den], values["it"])
                    for name, count in table_counts.items():
                        writer.add_scalar("TableCounts/" + name, count, values["it"])
                elif finished and not handoff:
                    writer.add_scalar("Grasp/global_update_success_rate", succeeded / finished, values["it"])
            parameters = torch.cat([p.detach().flatten() for p in runner.alg.actor.parameters()])
            if not torch.isfinite(parameters).all():
                raise RuntimeError("Non-finite actor parameters")
            progress = {
                "rank": rank, "iteration": values["it"], "world_size": world_size,
                "global_envs": args.num_envs * world_size,
                "updates_this_run": values["it"] - values["start_it"] + 1,
                "transitions": (values["it"] - values["start_it"] + 1) * train_cfg["num_steps_per_env"] * args.num_envs * world_size,
                "prior_transitions": prior_transitions,
                "cumulative_transitions": cumulative,
                "global_completed_this_update": finished, "global_successes_this_update": succeeded,
                "collect_seconds": values["collect_time"], "update_seconds": values["learn_time"],
                "losses": values["loss_dict"], "learning_rate": values["learning_rate"],
                "episodes": env.total_episodes, "successes": env.total_successes,
                "recent_success_rate": sum(env.completed) / max(1, len(env.completed)),
                "shape_success_rates": {shape: sum(values) / max(1, len(values))
                                        for shape, values in env.shape_completed.items()},
                "curriculum_max_objects": getattr(env, "count_max", 1),
                "active_object_mean": env.active.sum(-1).float().mean().item() if hasattr(env, "active") else 1.,
                "actor_sha256": hashlib.sha256(parameters.cpu().numpy().tobytes()).hexdigest(),
                "updated_at": time.time(),
            }
            if table_mode:
                progress["table_counts_this_update"] = table_counts
                progress["visibility_penalty_scale_applied"] = applied_visibility_scale
                progress["visibility_penalties"] = visibility_schedule.state_dict()
            if handoff:
                progress["handoff"] = approach_metrics
            if rollin:
                progress["rollin"] = rollin_counts
            if visibility_metrics:
                progress["visibility_control"] = visibility_metrics
                progress["active_object_mean"] = (env.visibility.mode != 1).float().mean().item()
            if staged_tables:
                progress["table_curriculum"] = {
                    "schedule": env.settings["count_curriculum_policy_steps"],
                    "recent_results": "".join("1" if passed else "0" for passed in env.completed),
                    "episodes_since_promotion": env.episodes_since_promotion,
                }
            temporary = rank_dir / "progress.tmp"
            temporary.write_text(json.dumps(progress, indent=2))
            temporary.replace(rank_dir / "progress.json")
            if hasattr(env, "records"):
                (rank_dir / "current-episodes.json").write_text(json.dumps(env.records, indent=2))
            with (rank_dir / "progress.jsonl").open("a") as stream:
                stream.write(json.dumps(progress) + "\n")
            # A STOP file requests a checkpoint at the next completed PPO update.
            stopping = torch.tensor(int((outdir / "STOP").exists()), device=device)
            if world_size > 1:
                torch.distributed.all_reduce(stopping, op=torch.distributed.ReduceOp.MAX)
            if stopping.item():
                if rank == 0:
                    runner.save(str(outdir / f"model_{values['it']}.pt"))
                if world_size > 1:
                    torch.distributed.barrier()
                raise StopTraining

        runner.logger.log = log_progress
        if rank == 0:
            (outdir / "resolved-config.json").write_text(json.dumps({
                "spec": spec, "runner": train_cfg, "args": vars(args), "world_size": world_size,
                "global_envs": args.num_envs * world_size,
                "stage": spec["implementation"]["stage"], "scripted_transfer_in_training": table_mode,
                "prior_transitions": prior_transitions,
            }, indent=2))
            (outdir / "input-config.json").write_text(json.dumps(spec, indent=2))
        tcp_height = env.tcp_pose()[0][:, 2] - env.scene.env_origins[:, 2] - spec["scripted_cycle"]["table_top_world_z_m"]
        report("initial_tcp_height_above_table", num_envs=env.num_envs,
               min_m=tcp_height.min().item(), mean_m=tcp_height.mean().item(), max_m=tcp_height.max().item())
        initial_parameters = torch.cat([p.detach().flatten() for p in runner.alg.actor.parameters()]).cpu().numpy()
        report("training_started", iterations=args.iterations, global_envs=args.num_envs * world_size,
               initial_actor_sha256=hashlib.sha256(initial_parameters.tobytes()).hexdigest(),
               actor_parameters=sum(p.numel() for p in runner.alg.actor.parameters()))
        try:
            runner.learn(args.iterations)
        except StopTraining:
            report("training_stopped_after_checkpoint")
        report("training_finished", episodes=env.total_episodes, successes=env.total_successes)
except Exception:
    exit_code = 1
    traceback.print_exc()
finally:
    if env is not None:
        env.close()
    launcher.close()
raise SystemExit(exit_code)
