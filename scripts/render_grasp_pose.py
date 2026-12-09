"""Render independent, registered wrist RGB examples and metric grasp labels in Isaac."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--outdir", required=True)
parser.add_argument("--split", required=True, choices=("train", "val"))
parser.add_argument("--asset-group", type=int)
args = parser.parse_args()
cfg = json.loads(Path(args.config).read_text())
out = Path(args.outdir).resolve()
split_dir = out / "data" / args.split
library = cfg.get("object_library")
group = args.asset_group
items = []
total = cfg[args.split + "_samples"]
if library:
    import subprocess
    import math
    from grasping.pose_objects import split_assets

    selected = split_assets(dict(library, library=ROOT / library["library"]), args.split)
    groups = math.ceil(len(selected) / cfg["num_envs"])
    if group is None:
        split_dir.mkdir(parents=True, exist_ok=False)
        try:
            published = 0
            for number in range(groups):
                subprocess.run(
                    [sys.executable, __file__, *sys.argv[1:], "--asset-group", str(number)], check=True
                )
                group_dir = split_dir / f"group-{number:02d}"
                if (group_dir / "failed.json").exists():
                    raise RuntimeError((group_dir / "failed.json").read_text())
                published += json.loads((group_dir / "complete.json").read_text())["samples"]
            if published != total:
                raise RuntimeError(f"Expected {total} images, render groups published {published}")
            (split_dir / "complete.json").write_text(
                json.dumps(dict(samples=total, identities=len(selected)))
            )
        except Exception as exc:
            (split_dir / "failed.json").write_text(json.dumps(dict(error=str(exc))))
            raise
        sys.exit(0)
    if not 0 <= group < groups:
        raise ValueError(f"Asset group {group} outside [0, {groups})")
    begin = group * cfg["num_envs"]
    end = min(begin + cfg["num_envs"], len(selected))
    items = selected[begin:end]
    total = total * end // len(selected) - total * begin // len(selected)
    data_dir = split_dir / f"group-{group:02d}"
else:
    data_dir = split_dir
data_dir.mkdir(parents=True, exist_ok=False)
seed = cfg[args.split + "_seed"] + 733 * (group or 0)
sys.argv = [sys.argv[0]]

from isaaclab_physx.app import KitLauncher

kit = KitLauncher(
    dict(
        headless=True,
        enable_cameras=True,
        device="cuda:0",
        limit_cpu_threads=6,
        multi_gpu=False,
        physics="isaacsim_physx",
        experience=str(ROOT / "IsaacLab/apps/isaaclab.python.rendering.kit"),
        kit_args=f"--/log/file={data_dir / 'kit.log'} --/renderer/multiGpu/enabled=false --/app/settings/persistent=false",
    )
)
env = None


def render():
    global env
    import cv2
    import numpy as np
    import torch
    import isaaclab.sim as sim
    from scipy.spatial.transform import Rotation
    from pxr import Usd, UsdGeom, Gf
    from grasping.config import load_config
    from grasping.env import GraspEnv
    from grasping.scene import prepare_scene, make_config, wrist_camera_mount
    from grasping.tabletop_appearance import TabletopAppearance
    from grasping.appearance import CubeColors, set_object_appearance
    from grasping.pose_objects import grasp_geometry, visible_triangles
    from grasping.visibility_control import TARGET_RGBA
    from grasping.pose_geometry import CV_FROM_GL, scaled_intrinsics, sample_view, project, camera_from_joints

    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    spec = load_config(ROOT / cfg["scene_preset"])
    impl = spec["implementation"]
    shapes = rng.uniform(
        [cfg[k][0] for k in ("box_length_m", "box_width_m", "box_height_m")],
        [cfg[k][1] for k in ("box_length_m", "box_width_m", "box_height_m")],
        (cfg["num_envs"], 3),
    )
    shapes[0] = impl["object_size_xyz_m"]
    spec["observation"]["camera_render_size_wh"] = cfg["native_wh"]
    paths = prepare_scene(ROOT / "assets/tabletop_room/tabletop_room.usda", data_dir / "scene.usda", spec)
    sc = make_config(spec, paths, len(items) or len(shapes), seed, "cuda:0")
    # Each lane owns one rigid mesh for this rendering group.
    assets = [sc.scene.object.spawn.replace(size=tuple(s)) for s in shapes]
    geometry = []
    if items:
        assets = []
        for item in items:
            path = ROOT / item["usd"]
            scale = min(
                item["scale"] * rng.uniform(*library["scale_multiplier"]),
                library["max_extent_m"] * item["scale"] / max(item["size_m"]),
            )
            stage = Usd.Stage.Open(str(path))
            triangles = visible_triangles(stage.GetDefaultPrim()) * scale
            g = grasp_geometry(triangles, item, cfg["max_opening_m"] - cfg["preopen_margin_m"])
            geometry.append(g)
            assets.append(
                sim.UsdFileCfg(
                    usd_path=str(path),
                    scale=(scale,) * 3,
                    activate_contact_sensors=True,
                    semantic_tags=[("class", "grasp_target")],
                )
            )
        shapes = np.stack([g["size"] for g in geometry])
    sc.scene.object.spawn = sim.MultiAssetSpawnerCfg(
        assets_cfg=assets, random_choice=False, activate_contact_sensors=True
    )
    sc.scene.replicate_physics = False
    sc.sim.use_fabric = True
    sc.scene.camera.data_types = ["rgb", "semantic_segmentation"]
    sc.scene.camera.update_period = 0.0
    # The data collector owns all resets. Keep the native sensor, skip policy histories and PPO.
    colors_cfg, tables_cfg = impl["cube_color_randomization"], impl["tabletop_appearance"]
    sampling_impl = dict(impl)
    for key in (
        "transfer_stress",
        "camera_visible_spawn",
        "hardware_servo",
        "sim_to_real",
        "visibility_control",
        "tabletop_appearance",
        "cube_color_randomization",
    ):
        impl.pop(key, None)
    for key in ("near_focus_blur", "rgb_timing_trace", "image_history_offsets"):
        spec["observation"].pop(key, None)
    env = GraspEnv(sc, spec)
    robot, camera = env.robot, env.camera
    env.scene.write_data_to_sim()
    env.sim.step(render=False)
    env.scene.update(sc.sim.dt)
    colors = None if items else CubeColors(env.scene, seed, colors_cfg)
    prims = [env.scene.stage.GetPrimAtPath(path + "/Object") for path in env.scene.env_prim_paths]
    lights = []
    if cfg.get("lighting"):
        for path in env.scene.env_prim_paths:
            for name in ("Ceiling", "Window"):
                light = env.scene.stage.GetPrimAtPath(path + "/Room/Lights/" + name)
                if light and light.IsActive():
                    intensity = light.GetAttribute("inputs:intensity")
                    color = light.GetAttribute("inputs:color")
                    lights.append((intensity, intensity.Get(), color, np.array(color.Get())))
        if not lights:
            raise ValueError("Missing room lights")
    tables = TabletopAppearance(env.scene, seed, tables_cfg)
    ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int32)
    orig = env.scene.env_origins.cpu().numpy()
    base = np.array(sc.scene.robot.init_state.pos)
    table_z = cfg["table_z_world_m"] - base[2]
    mount = wrist_camera_mount(env, 0) @ CV_FROM_GL
    k = scaled_intrinsics(
        camera.data.intrinsic_matrices.torch[0].cpu().numpy(), cfg["native_wh"], cfg["input_wh"]
    )
    wh = np.array(cfg["input_wh"])
    # Confirm the spawned USD scale before publishing metric labels.
    for i, path in enumerate(env.scene.env_prim_paths):
        if items:
            root = prims[i]
            # Relative transforms exclude the authored scale on the rigid root itself.
            scale = np.linalg.norm(
                np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(root))[:3, :3], axis=1
            )
            dims = np.ptp(visible_triangles(root).reshape(-1, 3) * scale, axis=0)
            if not np.allclose(dims, shapes[i], atol=0.0001):
                raise RuntimeError(f"{path}: cloned visual dimensions {dims} vs {shapes[i]}")
            continue
        prim = env.scene.stage.GetPrimAtPath(path + "/Object/geometry/mesh")
        cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_], useExtentsHint=False)
        dims = np.array(
            cache.ComputeRelativeBound(prim, env.scene.stage.GetPrimAtPath(path + "/Object"))
            .ComputeAlignedRange()
            .GetSize()
        )
        if not np.allclose(dims, shapes[i], atol=0.0001):
            raise RuntimeError(f"Unexpected cuboid dimensions for {path}: {dims} vs {shapes[i]}")
    calibration = dict(
        K_input=k.tolist(),
        end_from_camera_cv=mount.tolist(),
        table_z_base_m=table_z,
        input_wh=cfg["input_wh"],
        native_wh=cfg["native_wh"],
        shapes_m=shapes.tolist(),
        state="six model-frame joint angles (rad), measured jaw opening (m)",
    )
    if items:
        calibration["objects"] = [
            dict(
                id=item["id"],
                family=item["family"],
                width_m=g["width"],
                surface_local_m=g["surface"].tolist(),
                height_m=g["height"],
                yaw_valid=g["yaw_valid"],
            )
            for item, g in zip(items, geometry)
        ]
        common = split_dir / "calibration.json"
        if group == 0:
            common.write_text(json.dumps(calibration, indent=2))
        else:
            first = json.loads(common.read_text())
            for field in ("K_input", "end_from_camera_cv", "table_z_base_m"):
                if not np.allclose(first[field], calibration[field], atol=1e-5):
                    raise ValueError(f"Camera calibration mismatch at {field}")
    (data_dir / "calibration.json").write_text(json.dumps(calibration, indent=2))
    saved = attempted = 0
    rows = []
    shard = 0
    while saved < total:
        q = robot.data.default_joint_pos.torch.clone()
        obj = env.object.data.default_root_pose.torch.clone()
        labels = []
        for i, size in enumerate(shapes):
            height = geometry[i]["height"] if items else size[2]
            angles, surface, yaw = sample_view(
                rng, cfg, sampling_impl, [*size[:2], height], mount, k, table_z
            )
            if items and items[i].get("grasp_local", {}).get("radial_rim"):
                # The mesh-local +X rim is a valid inside/outside pinch. Select the
                # side towards the wrist consistently on a visually symmetric ring.
                toward_wrist = camera_from_joints(angles, mount)[:2, 3] - surface[:2]
                yaw = np.arctan2(toward_wrist[1], toward_wrist[0])
            gap = rng.uniform(0.014, 0.079)
            q[i, env.arm_ids] = q.new_tensor(angles)
            q[i, env.finger_ids] = q.new_tensor([gap / 2, -gap / 2])
            empty = rng.random() < cfg["empty_probability"]
            center = surface - np.array([0, 0, size[2] / 2])
            if items:
                center = surface - Rotation.from_euler("z", yaw).apply(geometry[i]["surface"])
                neutral = rng.random() < library["neutral_probability"]
                appearance = dict(
                    saturation=[0.0, 0.12] if neutral else [0.22, 0.93],
                    value=[0.06, 0.94],
                    roughness=library["roughness"],
                    texture_contrast=0.9,
                    texture_floor=0.09,
                )
                set_object_appearance(
                    prims[i],
                    rng,
                    appearance,
                    restore=items[i]["source"] in ("YCB", "GSO")
                    and rng.random() < library["original_texture_probability"],
                )
            obj[i, :3] = q.new_tensor(center + base + orig[i])
            if empty:
                obj[i, 2] = float(orig[i, 2]) + 0.04
            obj[i, 3:] = q.new_tensor(Rotation.from_euler("z", yaw).as_quat())
            tables.reset(i, rng.uniform(0.8, 1.2, 3))
            labels.append((angles, gap, surface, yaw, empty))
        if colors is not None:
            colors.reset(ids)
        for intensity, baseline, color, ref_rgb in lights:
            shift = rng.uniform(-cfg["lighting"]["warm_cool_shift"], cfg["lighting"]["warm_cool_shift"])
            intensity.Set(float(baseline * rng.uniform(*cfg["lighting"]["intensity_factor"])))
            color.Set(Gf.Vec3f(*(ref_rgb * [1.0 + shift, 1.0, 1.0 - shift])))
        robot.write_joint_position_to_sim_index(position=q, env_ids=ids)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=ids)
        robot.actuators.target_command.set_position_index(value=q)
        env.object.write_root_pose_to_sim_index(root_pose=obj, env_ids=ids)
        env.object.write_root_velocity_to_sim_index(root_velocity=q.new_zeros((len(q), 6)), env_ids=ids)
        env.sim.forward()
        for _ in range(cfg["render_passes"]):
            camera.reset()
            env.sim.render()
        images = camera.data.output["rgb"].torch[..., :3].cpu().numpy()
        masks = (
            (
                camera.data.output["semantic_segmentation"].torch[..., :3]
                == q.new_tensor(TARGET_RGBA[:3], dtype=torch.uint8)
            )
            .all(-1)
            .cpu()
            .numpy()
        )
        if attempted == 0:
            seg = camera.data.output["semantic_segmentation"].torch
            print(
                "SEGMENTATION",
                np.unique(seg[0, ::6, ::6, :3].cpu().numpy().reshape(-1, 3), axis=0).tolist(),
                "mask counts",
                masks.sum((1, 2)).tolist(),
                flush=True,
            )
        ends = robot.data.body_link_pose_w.torch[:, env.ee_id].cpu().numpy()
        for i, (angles, gap, surface, yaw, empty) in enumerate(labels):
            attempted += 1
            end = np.eye(4)
            end[:3, 3] = ends[i, :3] - base - orig[i]
            end[:3, :3] = Rotation.from_quat(ends[i, 3:]).as_matrix()
            pose = end @ mount
            fk = camera_from_joints(angles, mount)
            if (
                np.linalg.norm(pose[:3, 3] - fk[:3, 3]) > 0.002
                or np.max(np.abs(pose[:3, :3] - fk[:3, :3])) > 0.005
            ):
                raise RuntimeError(f"FK/capture mismatch {pose[:3, 3]} vs {fk[:3, 3]}")
            size = shapes[i]
            if items:
                g = geometry[i]
                rot = Rotation.from_euler("z", yaw)
                short = rot.apply(g["axis"])
                corners = surface + rot.apply(g["hull"] - g["surface"])
                width, tool_yaw = g["width"], np.arctan2(short[1], short[0]) - np.pi / 2
            else:
                width, tool_yaw = size[1], yaw
                short = np.array([-np.sin(yaw), np.cos(yaw), 0])
                long = np.array([np.cos(yaw), np.sin(yaw), 0])
                corners = [
                    surface + a * long * size[0] / 2 + b * short * size[1] / 2 + [0, 0, -c * size[2]]
                    for a in (-1, 1)
                    for b in (-1, 1)
                    for c in (0, 1)
                ]
            uv, depth = project(np.vstack((surface, surface + short * width / 2, corners)), pose, k)
            mask = cv2.resize(masks[i].astype(np.uint8), tuple(wh), interpolation=cv2.INTER_NEAREST)
            if attempted <= len(shapes):
                preview = cv2.resize(images[i], tuple(wh))
                u0, v0 = uv[0].round().astype(int)
                cv2.circle(preview, (int(u0), int(v0)), 7, (255, 0, 255), 2)
                cv2.imwrite(str(data_dir / f"check-{i}.jpg"), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
                ys0, xs0 = np.nonzero(mask)
                print("LABEL", i, empty, uv[0], (xs0.mean(), ys0.mean()) if len(xs0) else None, flush=True)
            if empty:
                if mask.any():
                    continue
            else:
                # Reject occluded centres and stale labels. Require mask/geometry bbox agreement.
                u, v = np.rint(uv[0]).astype(int)
                if not (0 <= u < wh[0] and 0 <= v < wh[1] and mask[v, u]):
                    continue
                ys, xs = np.nonzero(mask)
                if len(xs) < 100:
                    continue
                lo, hi = np.clip(uv[2:].min(0), 0, wh - 1), np.clip(uv[2:].max(0), 0, wh - 1)
                if min(hi - lo) < 3:
                    continue
                rlo, rhi = np.array([xs.min(), ys.min()]), np.array([xs.max(), ys.max()])
                intersection = np.maximum(0, np.minimum(hi, rhi) - np.maximum(lo, rlo)).prod()
                if intersection / max(1, (hi - lo).prod() + (rhi - rlo).prod() - intersection) < 0.63:
                    continue
            frame = cv2.resize(images[i], tuple(wh), interpolation=cv2.INTER_AREA)
            filename = f"{saved:06d}.jpg"
            if not cv2.imwrite(
                str(data_dir / filename),
                cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 92],
            ):
                raise OSError("Could not save rendered RGB")
            delta = uv[1] - uv[0]
            row = dict(
                file=str((data_dir / filename).relative_to(split_dir)),
                visible=not empty,
                joints_rad=angles.tolist(),
                jaw_m=gap,
                material=tables.current[i],
                lane=i,
            )
            if items:
                row.update(
                    object_id=items[i]["id"],
                    family=items[i]["family"],
                    yaw_valid=g["yaw_valid"],
                    heldout_family=items[i]["family"] in library["heldout_families"],
                )
            if not empty:
                row.update(
                    uv=uv[0].tolist(),
                    depth_m=float(depth[0]),
                    height_m=float(surface[2] - table_z),
                    surface_base_m=surface.tolist(),
                    width_m=float(width),
                    tool_yaw_rad=float(tool_yaw),
                    image_closing_angle_rad=float(np.arctan2(delta[1], delta[0])),
                )
            rows.append(row)
            saved += 1
            if saved == total:
                break
        if len(rows) >= 72 or saved == total:
            prefix = "" if group is None else f"{group:02d}-"
            dest = split_dir / f"labels-{prefix}{shard:05d}.jsonl"
            tmp = dest.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(row) + "\n" for row in rows))
            tmp.replace(dest)
            rows.clear()
            shard += 1
            print(f"POSE_DATA {args.split} saved={saved}/{total} proposed={attempted}", flush=True)
        if attempted >= max(400, saved * 8 + 200):
            raise RuntimeError("Too many unregistered or occluded captures; check projections and rendering")
    (data_dir / "complete.json").write_text(json.dumps(dict(samples=saved, proposals=attempted, seed=seed)))


exit_code = 0
try:
    render()
except Exception as exc:
    import traceback

    traceback.print_exc()
    (data_dir / "failed.json").write_text(json.dumps({"error": repr(exc)}))
    exit_code = 1
finally:
    if env is not None:
        env.close()
    kit.close()
raise SystemExit(exit_code)
