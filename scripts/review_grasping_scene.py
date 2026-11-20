"""WebRTC review of the C2 pose and real-object candidate scene; no policy loaded."""
import argparse
import copy
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
parser = argparse.ArgumentParser()
parser.add_argument("--outdir", required=True)
parser.add_argument("--config", default=str(ROOT / "configs/grasping_scene_review.json"))
parser.add_argument("--server-ip", default=os.environ.get("PUBLIC_IP", "127.0.0.1"))
parser.add_argument("--no-stream", action="store_true")
parser.add_argument("--frames", type=int, default=0)
parser.add_argument("--self-test-layouts", type=int, default=0)
args = parser.parse_args()
sys.argv = [sys.argv[0]]
out = Path(args.outdir).resolve()
out.mkdir(parents=True, exist_ok=True)
review = json.loads(Path(args.config).read_text())
from grasping.config import load_config
spec = load_config(ROOT / review["robot_config"])
os.environ["PUBLIC_IP"] = args.server_ip
stopping = False
requested_layout = None


def stop(*_):
    global stopping
    stopping = True


def request_layout(mode):
    global requested_layout
    requested_layout = mode


from isaaclab_physx.app import KitLauncher

launcher = KitLauncher({
    "headless": True, "livestream": 0 if args.no_stream else 1,
    "enable_cameras": True, "device": "cuda:0", "limit_cpu_threads": 8,
    "multi_gpu": False, "width": 1600, "height": 900,
    "physics": "isaacsim_physx", "experience": str(ROOT / "IsaacLab/apps/isaaclab.python.rendering.kit"),
    "kit_args": (f"--/log/file={out / 'kit.log'} --/renderer/multiGpu/enabled=false --/app/settings/persistent=false"
                 + (" --enable omni.kit.renderer.capture" if not args.no_stream else "")),
})
signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
env = None
exit_code = 0
try:
    import numpy as np
    import torch
    import warp as wp
    from PIL import Image
    from scipy.spatial.transform import Rotation
    from pxr import Gf, Usd, UsdGeom, UsdLux
    from grasping.appearance import set_object_appearance
    from grasping.object_library import EpisodeObjectSampler
    import isaaclab.sim as sim
    from isaaclab.assets import RigidObjectCfg
    from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg
    from grasping.scene import prepare_scene, make_config
    from grasping.env import GraspEnv

    (out / "resolved-scene.json").write_text(json.dumps({"review": review, "robot": spec}, indent=2))
    paths = prepare_scene(ROOT / "assets/tabletop_room/tabletop_room.usda", out / "review_room.usda", spec)
    runtime_spec = copy.deepcopy(spec)
    runtime_spec["randomization"]["enabled"] = False
    runtime_spec["performance"] = {"fast_control": True}
    cfg = make_config(runtime_spec, paths, 1, review["seed"], "cuda:0")
    # Use USD synchronization in this single-environment pool review; training
    # performance settings remain unchanged.
    cfg.sim.use_fabric = False
    cfg.sim.render_interval = 4
    cfg.scene.camera.update_period = .1
    cfg.scene.replicate_physics = False
    library_cfg = review["object_library"]
    sampler = EpisodeObjectSampler(ROOT / library_cfg["path"], review["seed"],
                                   count_range=library_cfg["count_range"], split=library_cfg["preview_split"])
    items = [dict(x) for x in sampler.entries]
    for i, item in enumerate(items):
        common = dict(
            rigid_props=[sim.UsdPhysicsRigidBodyCfg(), PhysxRigidBodyCfg(linear_damping=.1, angular_damping=1.)],
            mass_props=sim.MassCfg(mass=item["mass_kg"]), activate_contact_sensors=True,
        )
        spawn = sim.UsdFileCfg(usd_path=str(ROOT / item["usd"]), scale=(item["scale"],) * 3, **common)
        size = np.array(item["size_m"])
        item["size_m_actual"] = size.tolist()
        item["initial_z_m"] = .7602 + size[2] / 2
        name = "object" if i == 0 else f"review_object_{i}"
        item["scene_name"] = name
        path = "{ENV_REGEX_NS}/Object" if i == 0 else f"{{ENV_REGEX_NS}}/ReviewObjects/{item['name']}"
        yaw = 0.
        setattr(cfg.scene, name, RigidObjectCfg(
            prim_path=path, spawn=spawn,
            init_state=RigidObjectCfg.InitialStateCfg(pos=(3. + .3 * i, 3., .9),
                                                    rot=(0., 0., float(np.sin(yaw / 2)), float(np.cos(yaw / 2))))))
    env = GraspEnv(cfg, runtime_spec)
    env.validation_mode = True
    env.reset()
    home = env.robot.data.default_joint_pos.torch.clone()
    objects = [env.scene[item["scene_name"]] for item in items]
    all_items, all_objects = items, objects
    item_by_id = {x["id"]: x for x in all_items}
    object_by_id = {item["id"]: obj for item, obj in zip(all_items, all_objects)}
    items, objects = [], []
    initial_episode = None
    rng = np.random.default_rng(review["seed"])
    stage = env.scene.stage
    lights = []
    appearance = {}
    lighting = {}
    reset_settling_steps = 0
    frames_since_reset = 0
    status_label = None
    body_index = wp.array([0], dtype=wp.uint32, device="cpu")

    def set_active(item, obj, active):
        # Removing simulated bodies changes PhysX actor indices in this build.
        # Keep stable actor identities: park unused bodies outside the workspace,
        # hidden, at zero velocity with gravity disabled. They cannot contact
        # table/robot/active objects. Never do this during a grasp.
        flags = obj.root_view.get_disable_gravities()
        flags.fill_(0 if active else 1)
        obj.root_view.set_disable_gravities(flags, body_index)
        suffix = "/Object" if item["scene_name"] == "object" else "/ReviewObjects/" + item["name"]
        prim = stage.GetPrimAtPath(env.scene.env_prim_paths[0] + suffix)
        UsdGeom.Imageable(prim).GetVisibilityAttr().Set("inherited" if active else "invisible")
        if active:
            obj.root_view.wake_up(body_index)
        else:
            obj.write_root_pose_to_sim_index(root_pose=obj.data.default_root_pose.torch.clone())
            obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=env.device))
    for prim in stage.Traverse():
        if prim.HasAPI(UsdLux.LightAPI):
            light = UsdLux.LightAPI(prim)
            lights.append((light, light.GetIntensityAttr().Get(), light.GetEnableColorTemperatureAttr().Get(),
                           light.GetColorTemperatureAttr().Get()))
    viewport = rgb_provider = None
    if not args.no_stream:
        import omni.ui as ui
        import omni.kit.viewport.utility as vu
        camera = UsdGeom.Camera.Define(stage, "/World/ReviewOverview")
        camera.CreateFocalLengthAttr(36.)
        camera.CreateHorizontalApertureAttr(36.)
        camera.CreateClippingRangeAttr((.02, 100.))
        camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(
            Gf.Vec3d(.65, -1.25, 1.55), Gf.Vec3d(-.20, .06, .96), Gf.Vec3d(0, 0, 1)).GetInverse())
        viewport = vu.get_active_viewport_window().viewport_api
        viewport.camera_path = str(camera.GetPath())
        viewport.set_texture_resolution((960, 800))
        camera_window = ui.Window("Wrist reCamera RGB (160 x 90)", width=400, height=225)
        rgb_provider = ui.ByteImageProvider()
        with camera_window.frame:
            ui.ImageWithProvider(rgb_provider)
        controls = ui.Window("Candidate scene review", width=400, height=265)
        with controls.frame:
            with ui.VStack(spacing=4):
                observation_z = spec["implementation"].get("observation_tcp_world_m", [0, 0, 1.03])[2]
                ui.Label(f"OBSERVATION | TCP {(observation_z - .76) * 100:.0f} cm above table", height=22)
                ui.Label(f"Library: {len(all_items)} geometries | 1-8 objects / episode", height=22)
                status_label = ui.Label("Preparing initial episode", height=22)
                ui.Label("Count / geometry / color / pose change each reset", height=22)
                ui.Label("Scene review only; mesh grasp training is pending.", height=22)
                ui.Button("Next random episode (1-8 objects)", height=26, clicked_fn=lambda: request_layout("random"))
                ui.Button("Recolor current objects", height=26, clicked_fn=lambda: request_layout("colors"))
                ui.Button("Replay initial objects and layout", height=26, clicked_fn=lambda: request_layout("reference"))
        for panel in ("Layer", "Render Settings", "Content", "Console"):
            ui.Workspace.show_window(panel, False)
        camera_window.position_x, camera_window.position_y = 1010, 390
        controls.position_x, controls.position_y = 1010, 625

    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])

    def camera_world_matrix():
        # Fabric drives the live articulation; USD/world camera caches can still
        # describe its old pose. Compose the mount with the measured end body.
        end_pose = env.robot.data.body_link_pose_w.torch[0, env.ee_id].cpu().numpy()
        end_matrix = np.eye(4)
        end_matrix[:3, :3] = Rotation.from_quat(end_pose[3:7]).as_matrix()
        end_matrix[:3, 3] = end_pose[:3]
        wrist = stage.GetPrimAtPath(env.scene.env_prim_paths[0] + "/Room" + paths["camera"])
        matrix = end_matrix @ np.array(UsdGeom.Xformable(wrist.GetParent()).GetLocalTransformation()).T
        return matrix @ np.array(UsdGeom.Xformable(wrist).GetLocalTransformation()).T

    def view_report(strict=True):
        matrix = camera_world_matrix()
        report = {}
        for item, obj in zip(items, objects):
            pose = obj.data.root_link_pose_w.torch[0].cpu().numpy()
            corners = (signs * np.array(item["size_m_actual"]) / 2) @ Rotation.from_quat(pose[3:7]).as_matrix().T + pose[:3]
            local = (corners - matrix[:3, 3]) @ matrix[:3, :3]
            pixels = local[:, :2] / -local[:, 2:3] * [88.849, -88.849] + [80., 45.]
            visible = bool(np.all(local[:, 2] < 0) and np.all(pixels >= [0, 0]) and np.all(pixels <= [160, 90]))
            report[item["name"]] = dict(bounds_pixels=[pixels.min(0).tolist(), pixels.max(0).tolist()],
                                        inside_image=visible, position_m=pose[:3].tolist())
        if strict and not all(r["inside_image"] and r["position_m"][2] > .75 for r in report.values()):
            raise RuntimeError(f"Review object left table or camera frustum: {report}")
        return report

    def reset_objects(mode, count=None):
        global reset_settling_steps, items, objects, initial_episode, frames_since_reset
        frames_since_reset = 0
        if mode == "colors":
            layout = [(np.zeros(2), 0.) for _ in items]
        elif mode == "reference" and initial_episode is not None:
            items = [item_by_id[x["id"]] for x in initial_episode]
            objects = [object_by_id[x["id"]] for x in initial_episode]
            layout = [(np.array(x["xy"]), x["yaw"]) for x in initial_episode]
        else:
            chosen = sampler.sample(count)
            # Place the larger footprints first to leave usable gaps for small objects.
            chosen.sort(key=lambda x: np.prod(x["size_m"][:2]), reverse=True)
            items = [item_by_id[x["id"]] for x in chosen]
            objects = [object_by_id[x["id"]] for x in chosen]
            camera_matrix = camera_world_matrix()
            def in_camera(xy, yaw, item):
                size = np.array(item["size_m_actual"])
                rotation = Rotation.from_euler("z", yaw).as_matrix()
                corners = (signs * size / 2) @ rotation.T + [*xy, item["initial_z_m"]]
                local = (corners - camera_matrix[:3, 3]) @ camera_matrix[:3, :3]
                pixels = local[:, :2] / -local[:, 2:3] * [88.849, -88.849] + [80., 45.]
                return (np.all(local[:, 2] < 0) and np.all(pixels >= [6., 6.])
                        and np.all(pixels <= [154., 79.]))
            # Reject overlapping oriented bounding boxes using conservative AABBs.
            for trial in range(500):
                placed, layout = [], []
                for item in items:
                    size = np.array(item["size_m_actual"])
                    yaw = float(rng.uniform(-np.pi, np.pi))
                    half = np.abs([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]) @ size[:2] / 2
                    for attempt in range(100):
                        xy = rng.uniform(review["random_layout_xy_min_m"], review["random_layout_xy_max_m"])
                        if (in_camera(xy, yaw, item)
                                and all(np.any(np.abs(xy - p) > half + h + .012) for p, h in placed)):
                            placed.append((xy, half)); layout.append((xy, yaw)); break
                    else:
                        break
                if len(layout) == len(items):
                    break
            else:
                raise RuntimeError("Unable to sample a separated review layout")
        if mode != "colors":
            for item, obj in zip(all_items, all_objects):
                set_active(item, obj, False)
            appearance.clear()
        for item, obj, (xy, yaw) in zip(items, objects, layout):
            if mode != "colors":
                pose = obj.data.default_root_pose.torch.clone()
                pose[0, :3] = torch.tensor([*xy, item["initial_z_m"]], device=env.device)
                pose[0, 3:7] = torch.tensor([0., 0., np.sin(yaw / 2), np.cos(yaw / 2)], device=env.device)
                obj.write_root_pose_to_sim_index(root_pose=pose)
                obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=env.device))
                set_active(item, obj, True)
            suffix = "/Object" if item["scene_name"] == "object" else "/ReviewObjects/" + item["name"]
            prim = stage.GetPrimAtPath(env.scene.env_prim_paths[0] + suffix)
            appearance[item["name"]] = set_object_appearance(
                prim, rng, review["appearance"], item.get("rgb"), restore=mode == "reference")
        if mode != "colors":
            # Only during reset initialization: suppress lateral warm-start kicks
            # after teleporting bodies. Gravity settles them; ordinary simulation
            # resumes after 0.25 s. No policy/grasp runs in this review program.
            reset_settling_steps = 30
            for light, intensity, enabled, temperature in lights:
                factor = float(rng.uniform(*review["lighting"]["intensity_multiplier"])) if mode == "random" else 1.
                kelvin = float(rng.uniform(*review["lighting"]["color_temperature_kelvin"])) if mode == "random" else temperature
                light.GetIntensityAttr().Set(intensity * factor)
                light.GetEnableColorTemperatureAttr().Set(True if mode == "random" else enabled)
                light.GetColorTemperatureAttr().Set(kelvin)
                lighting[str(light.GetPath())] = dict(intensity_factor=factor, temperature_kelvin=kelvin)
        env.scene.write_data_to_sim()
        env.sim.forward()
        if initial_episode is None:
            initial_episode = [{"id": item["id"], "xy": xy.tolist(), "yaw": yaw}
                               for item, (xy, yaw) in zip(items, layout)]
        if status_label:
            status_label.text = f"Current episode: {len(items)} objects | sample #{sampler.episode}"
            status_label.tooltip = ", ".join(item["id"] for item in items)
        event = {"event": "layout", "mode": mode, "episode": sampler.episode, "count": len(items),
                 "ids": [x["id"] for x in items], "appearance": appearance, "lighting": lighting,
                 "positions": [obj.data.root_link_pose_w.torch[0, :3].tolist() for obj in objects]}
        with (out / "randomization.jsonl").open("a") as stream:
            stream.write(json.dumps(event) + "\n")
        print("REVIEW " + json.dumps(event), flush=True)

    reset_objects("random", count=library_cfg["initial_count"])
    saved = False
    frame = 0
    initial_reference = None
    while not stopping and (not args.frames or frame < args.frames):
        started = time.perf_counter()
        if args.self_test_layouts and frame > 0 and frame % 30 == 0:
            if frame <= 30 * args.self_test_layouts:
                reset_objects("random", count=1 + ((frame // 30 - 1) % library_cfg["count_range"][1]))
            elif frame == 30 * (args.self_test_layouts + 1):
                request_layout("reference")
            elif frame == 30 * (args.self_test_layouts + 2):
                request_layout("colors")
        if requested_layout:
            reset_objects(requested_layout)
            requested_layout = None
        for _ in range(4):
            env.robot.actuators.target_command.set_position_index(value=home)
            gravity = env.robot.data.gravity_compensation_forces.torch[:, -env.robot.num_joints:].clone()
            gravity[:, env.finger_ids] = 0.
            env.robot.actuators.target_command.set_effort_index(value=gravity)
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            env.scene.update(env.physics_dt)
            if reset_settling_steps:
                for obj in objects:
                    velocity = obj.data.root_link_vel_w.torch.clone()
                    velocity[:, [0, 1, 3, 4, 5]] = 0.
                    obj.write_root_velocity_to_sim_index(root_velocity=velocity)
                reset_settling_steps -= 1
        env.sim.render()
        if frame % 3 == 0:
            rgb = env.camera.data.output["rgb"].torch[0, ..., :3].cpu().numpy()
            if rgb_provider:
                rgba = np.concatenate([rgb, np.full((*rgb.shape[:2], 1), 255, dtype=np.uint8)], -1)
                rgb_provider.set_bytes_data(rgba.ravel().tolist(), [160, 90])
        if args.self_test_layouts and frame % 30 == 29 and 30 <= frame < 30 * (args.self_test_layouts + 1):
            Image.fromarray(rgb).save(out / f"random_layout_{frame // 30}.png")
            (out / f"random_layout_{frame // 30}.json").write_text(json.dumps(view_report(), indent=2))
        if args.self_test_layouts and frame == 30 * (args.self_test_layouts + 2) - 1:
            Image.fromarray(rgb).save(out / "reference_rgb.png")
        frames_since_reset += 1
        if frames_since_reset == 30:
            inactive = [(item, obj) for item, obj in zip(all_items, all_objects) if item not in items]
            pool_check = {
                "inactive_count": len(inactive),
                "all_inactive_gravity_disabled": all(bool(obj.root_view.get_disable_gravities().numpy()[0, 0])
                                                     for _, obj in inactive),
                "all_inactive_outside_workspace": all(float(obj.data.root_link_pose_w.torch[0, 0]) > 2.
                                                      for _, obj in inactive),
            }
            (out / "current-episode.json").write_text(json.dumps({
                "episode": sampler.episode, "count": len(items), "ids": [x["id"] for x in items],
                "appearance": appearance, "view_check": view_report(strict=False), "pool_check": pool_check,
            }, indent=2))
        if frame == max(180, 30 * (args.self_test_layouts + 3)):
            Image.fromarray(rgb).save(out / "wrist_rgb.png")
            state = {"status": "ready_for_visual_review", "training": False,
                     "library_geometry_count": len(all_items), "active_count": len(items),
                     "inactive_count": len(all_items) - len(items),
                     "episode_ids": [x["id"] for x in items],
                     "tcp_world_m": env.tcp_pose()[0][0].tolist(),
                     "joint_error_rad": (env.robot.data.joint_pos.torch[:, env.arm_ids] - home[:, env.arm_ids]).abs().max().item(),
                     "appearance": appearance, "lighting": lighting, "view_check": view_report(),
                     "objects": [{**item, "settled_pose_xyzw": obj.data.root_link_pose_w.torch[0].tolist()}
                                 for item, obj in zip(items, objects)], "camera_mount_tilt_deg": spec["implementation"]["camera_mount_tilt_deg"]}
            state["tcp_height_above_table_m"] = state["tcp_world_m"][2] - .76
            target = spec["implementation"].get("observation_tcp_world_m", state["tcp_world_m"])
            state["tcp_position_error_m"] = float(np.linalg.norm(np.array(state["tcp_world_m"]) - target))
            if state["tcp_position_error_m"] > .002:
                raise RuntimeError("Arm failed to reach the configured observation height")
            positions = np.array([o["settled_pose_xyzw"][:3] for o in state["objects"]])
            if not np.isfinite(positions).all() or np.any(positions[:, 2] < .75):
                raise RuntimeError(f"An object fell off the table: {positions}")
            if state["joint_error_rad"] > .02:
                raise RuntimeError("Arm failed to hold candidate observation pose")
            (out / "scene-status.json").write_text(json.dumps(state, indent=2))
            stage.GetRootLayer().Export(str(out / "review_stage.usda"))
            if viewport:
                vu.capture_viewport_to_file(viewport, str(out / "overview.png"))
                import omni.kit.renderer_capture
                omni.kit.renderer_capture.acquire_renderer_capture_interface().capture_next_frame_swapchain(str(out / "editor.png"))
            print("REVIEW " + json.dumps(state), flush=True)
            saved = True
        frame += 1
        time.sleep(max(0., 1 / 30 - (time.perf_counter() - started)))
    if not saved:
        raise RuntimeError("Review stopped before scene validation completed")
except Exception:
    exit_code = 1
    traceback.print_exc()
finally:
    if env is not None:
        env.close()
    launcher.close()
raise SystemExit(exit_code)
