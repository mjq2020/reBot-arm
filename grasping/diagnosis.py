"""Controlled, simulator-only measurement of wrist yaw and near-field target visibility."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

from grasping.appearance import set_object_appearance
from grasping.object_library import EpisodeObjectSampler, sample_separated_layout


def configure_diagnostics(cfg):
    cfg.scene.camera.data_types = ["rgb", "instance_id_segmentation_fast"]
    cfg.scene.camera.renderer_cfg.colorize_instance_id_segmentation = False


def build_cases(env, demo_dir):
    cases = []
    for item in ("marker", "bottle"):
        # Both mesh long axes are local +Y. Theta is the long axis in table XY.
        for place, xy in (
            ("center", [-0.14, 0.08]),
            ("far", [-0.063, 0.20]),
            ("near", [-0.185, -0.043]),
        ):
            for theta in range(0, 180, 30):
                cases.append(
                    {
                        "item": item,
                        "place": place,
                        "xy": xy,
                        "theta": theta,
                        "yaw": np.deg2rad(theta - 90),
                        "color_rng": np.random.default_rng(1234).bit_generator.state,
                    }
                )
    results = json.loads((demo_dir / "demo-results.json").read_text())[:3]
    cfg = env.settings
    demo_seed = json.loads((demo_dir / "demo-config.json").read_text())["args"]["seed"]
    sampler = EpisodeObjectSampler(
        Path(__file__).resolve().parents[1] / cfg["library"], demo_seed
    )
    ordered = [item["id"] for item in sampler.entries]
    for i, count in enumerate([1, 1] + [r["objects"] for r in results]):
        sampler.rng.integers(1, 2)
        objects = sampler.sample(count)
        layout = sample_separated_layout(
            objects, sampler.rng, cfg["xy_min"], cfg["xy_max"]
        )
        angle = {o["id"]: a for o, (_, a) in zip(objects, layout)}
        colors = {}
        for name in sorted(angle, key=ordered.index):
            colors[name] = sampler.rng.bit_generator.state
            sampler.rng.random(4)
        if i >= 2:
            r = results[i - 2]
            assert set(angle) == set(r["identities"].values())
            (index,) = r["remaining"]
            name = r["identities"][str(index)]
            ids = sorted(map(int, r["identities"]))
            cases.append(
                {
                    "item": name,
                    "place": f"residual_{r['cycle']}",
                    "xy": r["positions"][ids.index(index)][:2],
                    "theta": None,
                    "yaw": angle[name],
                    "color_rng": colors[name],
                }
            )
    return cases


def start_cases(env, cases):
    env.fixed_ids = [c["item"] for c in cases]
    env.reset()
    for row, c in enumerate(cases):
        idx = env.id_index[c["item"]]
        ids = torch.tensor([row], device=env.device)
        bodies = torch.tensor([idx], device=env.device)
        z = 0.7602 + env.items[idx]["size_m"][2] / 2
        pose = torch.tensor(
            [
                [
                    list(c["xy"])
                    + [z, 0.0, 0.0, np.sin(c["yaw"] / 2), np.cos(c["yaw"] / 2)]
                ]
            ],
            device=env.device,
            dtype=torch.float32,
        )
        pose[0, 0, :3] += env.scene.env_origins[row]
        env.pool.write_body_pose_to_sim_index(
            body_poses=pose, env_ids=ids, body_ids=bodies
        )
        env.pool.write_body_velocity_to_sim_index(
            body_velocities=torch.zeros(1, 1, 6, device=env.device),
            env_ids=ids,
            body_ids=bodies,
        )
        rng = np.random.default_rng()
        rng.bit_generator.state = c["color_rng"]
        prim = env.scene.stage.GetPrimAtPath(
            f"/World/envs/env_{row}/Objects/Obj_{idx:02d}"
        )
        set_object_appearance(prim, rng, env.settings["appearance"])
    # Same passive settle as demo while holding its observation posture.
    from grasping.demo import DemoCommands

    for _ in range(60):
        DemoCommands.set_joint_command(env, env.robot.data.default_joint_pos.torch)
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(dt=1 / 120)
    env.sim.render()
    env.common_step_counter += 1
    DemoCommands.reset_policy_history(env)
    env.select_target()
    return env._get_observations()


def axis_delta(a, b):
    return (a - b + 90) % 180 - 90


def frame_geometry(env, mount, shapes, target_path=None):
    end = env.robot.data.body_link_pose_w.torch[:, env.ee_id].cpu().numpy()
    rot = Rotation.from_quat(end[:, 3:]).as_matrix()
    cam_rot = rot @ mount[..., :3, :3]
    cam_pos = end[:, :3] + (rot @ mount[..., :3, 3:4]).squeeze(-1)
    pose = env.object.data.root_link_pose_w.torch.cpu().numpy()
    obj_rot = Rotation.from_quat(pose[:, 3:]).as_matrix()
    camera_data = env.camera.data
    labels = camera_data.info["instance_id_segmentation_fast"]["idToLabels"]
    targets = [
        int(k) for k, v in labels.items() if (target_path or "/Objects/Obj_") in v
    ]
    pads = [
        int(k)
        for k, v in labels.items()
        if "finger_left_link/" in v or "finger_right_link/" in v
    ]
    seg = (
        camera_data.output["instance_id_segmentation_fast"].torch[..., 0].cpu().numpy()
    )
    masks = np.isin(seg, targets)
    fingers = np.isin(seg, pads)
    intrinsics = env.camera.data.intrinsic_matrices.torch.cpu().numpy()
    metrics = []
    for i, points in enumerate(shapes):
        local = ((points @ obj_rot[i].T + pose[i, :3]) - cam_pos[i]) @ cam_rot[i]
        height, width = masks[i].shape
        right, bottom = width - 1, height - 1
        # Mark near-plane crossing unmeasurable rather than projecting behind-camera vertices.
        geometric = np.zeros(masks[i].shape, np.uint8)
        infront = local[:, 2] < -0.001
        if infront.all():
            k = intrinsics[i]
            uv = local[:, :2] / -local[:, 2, None] * [k[0, 0], -k[1, 1]] + [
                k[0, 2],
                k[1, 2],
            ]
            hull = cv2.convexHull(uv.astype(np.float32))
            full_area = cv2.contourArea(hull)
            cv2.fillConvexPoly(geometric, np.rint(hull[:, 0]).astype(np.int32), 1)
            inarea = int(geometric.sum())
            clipped, _ = cv2.intersectConvexConvex(
                hull,
                np.array(
                    [[0, 0], [right, 0], [right, bottom], [0, bottom]], np.float32
                ),
            )
            fraction = float(np.clip(clipped / max(full_area, 1e-6), 0, 1))
        else:
            inarea = 0
            fraction = 0.0 if not infront.any() else None
        mask = masks[i]
        yy, xx = np.where(mask)
        margin = (
            int(min(xx.min(), right - xx.max(), yy.min(), bottom - yy.max()))
            if xx.size
            else None
        )
        data = {
            "pixels": int(mask.sum()),
            "projected_pixels": inarea,
            "in_frame_fraction": fraction,
            "visible_over_hull": float(mask.sum() / max(1, inarea)),
            "finger_over_hull": float((fingers[i] * geometric).sum() / max(1, inarea)),
            "mask_in_hull": float((mask * geometric).sum() / max(1, mask.sum())),
            "edge_margin_px": margin,
        }
        metrics.append(data)
    actual = np.degrees(np.arctan2(rot[:, 1, 1], rot[:, 0, 1]))
    long_y = np.degrees(np.arctan2(obj_rot[:, 1, 1], obj_rot[:, 0, 1]))
    return actual, long_y, metrics, masks


def run(env, spec, paths, args, out):
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from tensordict import TensorDict

    from grasping.model import runner_config

    assert args.resume and args.demo_log
    cases = build_cases(env, Path(args.demo_log))
    if len(cases) != env.num_envs:
        raise ValueError(f"Use --num-envs {len(cases)}")
    env.validation_mode = True
    runner = OnPolicyRunner(
        RslRlVecEnvWrapper(env, clip_actions=1.0),
        runner_config(spec),
        log_dir=None,
        device=env.device,
    )
    runner.load(args.resume, map_location=env.device)
    policy = runner.get_inference_policy(env.device)
    from grasping.scene import wrist_camera_mount
    mount = np.stack([wrist_camera_mount(env, i) for i in range(env.num_envs)])
    shapes = [
        np.unique(env.vertices[env.id_index[c["item"]]].cpu().numpy(), axis=0)
        for c in cases
    ]
    meta = {
        "checkpoint": str(Path(args.resume).resolve()),
        "cases": cases,
        "seed": args.seed,
        "source_demo": str(Path(args.demo_log).resolve()),
    }
    (out / "conditions.json").write_text(json.dumps(meta, indent=2))
    modes = ("policy",) if args.diagnose_policy_only else ("policy", "yaw_only", "xy_only", "xy_yaw", "scripted")
    if args.diagnose_hold:
        modes = ("policy", "hold_after_lift")
    for mode in modes:
        with torch.inference_mode():
            obs = start_cases(env, cases)
            stopped = np.zeros(len(cases), bool)
            initial = env.grasp_reference_world().clone()
            (out / f"{mode}-seg-info.json").write_text(
                json.dumps(env.camera.data.info, default=str)
            )
            (out / f"{mode}-seg-unique.json").write_text(
                json.dumps(
                    {
                        k: np.unique(v.torch[0].cpu().numpy()).tolist()
                        for k, v in env.camera.data.output.items()
                        if k != "rgb"
                    }
                )
            )
            _, long_angle, stat, _ = frame_geometry(env, mount, shapes)
            print(
                "DIAG start",
                mode,
                "initial masks",
                [(s["pixels"], round(s["mask_in_hull"], 2)) for s in stat[:6]],
                flush=True,
            )
            if (
                min(s["pixels"] for s in stat) == 0
                or np.median([s["mask_in_hull"] for s in stat]) < 0.65
            ):
                raise RuntimeError(
                    f"Initial projection/semantic alignment failed: {stat}"
                )
            # Select one of the equivalent +/-90 degree endpoint representations
            # once, so tiny settling motions cannot reverse a full wrist turn.
            preferred = np.array(
                [
                    c["theta"] if c["theta"] is not None else a
                    for c, a in zip(cases, long_angle)
                ]
            )
            preferred = np.where(preferred > 90, preferred - 180, preferred)
            log = out / f"{mode}.jsonl"
            with log.open("w") as stream:
                for step in range(200):
                    # Intervention changes only the stated action channels. The policy
                    # always sees the same RGB/proprio fields as in deployed inference.
                    action = (
                        policy(TensorDict(obs, batch_size=[env.num_envs]))
                        .clone()
                        .clamp(-1, 1)
                    )
                    tcp = env.tcp_pose()[0]
                    ref = env.grasp_reference_world()
                    goal = ref.clone()
                    if mode in ("yaw_only", "xy_yaw", "scripted"):
                        nearest = preferred + axis_delta(long_angle, preferred)
                        desired = torch.as_tensor(
                            np.clip(nearest, -90, 90),
                            device=env.device,
                            dtype=tcp.dtype,
                        )
                        action[:, 3] = (
                            (desired.deg2rad() - env.yaw) / np.deg2rad(5.0)
                        ).clamp(-1, 1)
                    if mode in ("xy_only", "xy_yaw"):
                        action[:, :2] = ((ref[:, :2] - tcp[:, :2]) / 0.01).clamp(-1, 1)
                    if mode == "scripted":
                        goal = initial.clone()
                        goal[:, 2] += (
                            0.15 if step < 55 else (0.002 if step < 120 else 0.13)
                        )
                        action[:, :3] = ((goal - tcp) / 0.01).clamp(-1, 1)
                        action[:, 4] = 1.0 if step < 95 else -1.0
                    hold_changed = torch.zeros_like(env.was_grasped)
                    if mode == "hold_after_lift":
                        # Once physical bilateral contact and a 1 cm lift have
                        # occurred, allow further closing but suppress reopening.
                        # All other action channels remain under normal inference.
                        limit = env.opening / .04 - 1
                        hold_changed = env.was_grasped & (action[:, 4] > limit)
                        action[:, 4] = torch.where(hold_changed, limit, action[:, 4])
                    obs, *_ = env.step(action)
                    actual, long_angle, stats, masks = frame_geometry(
                        env, mount, shapes
                    )
                    tcp = env.tcp_pose()[0]
                    obj = env.object.data.root_link_pose_w.torch
                    tcp_local = (tcp - env.scene.env_origins).cpu().numpy()
                    xy = (
                        (tcp[:, :2] - env.grasp_reference_world()[:, :2])
                        .norm(dim=1)
                        .cpu()
                        .numpy()
                    )
                    objlocal = (obj[:, :3] - env.scene.env_origins).cpu().numpy()
                    limits = env.robot.data.joint_pos_limits.torch[:, env.arm_ids]
                    q = env.robot.data.joint_pos.torch[:, env.arm_ids]
                    margins = (
                        torch.minimum(q - limits[..., 0], limits[..., 1] - q)
                        .rad2deg()
                        .cpu()
                        .numpy()
                    )
                    command = env.yaw.rad2deg().cpu().numpy() + 90
                    success = env.success.tolist()
                    unsafe = env.unsafe.tolist()
                    lost = env.lost.tolist()
                    forces = env.finger_forces().cpu().numpy()
                    requested_apertures = ((action[:, 4] + 1) * .04).tolist()
                    commanded_apertures = env.opening.tolist()
                    hold_overrides = hold_changed.tolist()
                    finger_pos = env.robot.data.joint_pos.torch[:, env.finger_ids]
                    actual_apertures = (finger_pos[:, 0] - finger_pos[:, 1]).tolist()
                    grasp_points = (env.grasp_reference_world() - env.scene.env_origins).tolist()
                    rgb = (
                        obs["rgb"][:, -3:].permute(0, 2, 3, 1).cpu().numpy()
                        if mode == "policy"
                        else None
                    )
                    for i, c in enumerate(cases):
                        if stopped[i]:
                            continue
                        term = (
                            "unsafe"
                            if unsafe[i]
                            else "lost"
                            if lost[i]
                            else "success"
                            if success[i]
                            else "timeout"
                            if step == 199
                            else None
                        )
                        record = dict(
                            case=i,
                            requested_aperture_m=requested_apertures[i],
                            commanded_aperture_m=commanded_apertures[i],
                            hold_override=hold_overrides[i],
                            actual_aperture_m=actual_apertures[i],
                            grasp_point=grasp_points[i],
                            step=step,
                            terminal=term,
                            tcp=tcp_local[i].tolist(),
                            obj=objlocal[i].tolist(),
                            xy_error_m=float(xy[i]),
                            axis_actual_deg=float(actual[i] % 180),
                            axis_command_deg=float(command[i] % 180),
                            long_axis_deg=float(long_angle[i] % 180),
                            tracking_error_deg=float(
                                abs(axis_delta(actual[i], command[i]))
                            ),
                            alignment_error_deg=float(
                                abs(axis_delta(actual[i], long_angle[i] + 90))
                            ),
                            yaw_action=float(action[i, 3]),
                            joint_margins_deg=margins[i].tolist(),
                            force_n=forces[i].tolist(),
                            **stats[i],
                        )
                        stream.write(json.dumps(record) + "\n")
                        if rgb is not None and (step % 10 == 0 or term):
                            d = out / "frames" / str(i)
                            d.mkdir(parents=True, exist_ok=True)
                            # Preserve the policy's actual RGB. Save boundaries as a separate overlay.
                            img = rgb[i].copy()
                            contours, _ = cv2.findContours(
                                masks[i].astype(np.uint8),
                                cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE,
                            )
                            overlay = cv2.drawContours(
                                img.copy(), contours, -1, (0, 255, 255), 1
                            )
                            Image.fromarray(
                                np.concatenate([img, overlay], axis=1)
                            ).save(d / f"{step:03}.jpg", quality=90)
                        stopped[i] = bool(term)
                    if stopped.all():
                        break
                    if step % 50 == 0:
                        stream.flush()
                        print("DIAG", mode, step, int(stopped.sum()), flush=True)
            print("DIAG completed", mode, flush=True)


def record_last(env, mount, out, cycle, attempt, step, obs):
    i = env.active_index
    exact_path = f"/env_0/Objects/Obj_{i:02d}/"
    vertices = np.unique(env.vertices[i].cpu().numpy(), axis=0)
    actual, long_axis, stats, masks = frame_geometry(env, mount, [vertices], exact_path)
    tcp = env.tcp_pose()[0][0]
    ref = env.grasp_reference_world()[0]
    command = float(env.yaw[0].rad2deg()) + 90
    record = dict(
        cycle=cycle,
        attempt=attempt,
        step=step,
        item=env.items[i]["id"],
        tcp=tcp.tolist(),
        xy_error_m=float((tcp[:2] - ref[:2]).norm()),
        axis_actual_deg=float(actual[0] % 180),
        axis_command_deg=command % 180,
        tracking_error_deg=float(abs(axis_delta(actual[0], command))),
        long_local_y_deg=float(long_axis[0] % 180),
        obj_pose=env.object.data.root_link_pose_w.torch[0].tolist(),
        force_n=env.finger_forces()[0].tolist(),
        **stats[0],
    )
    with (out / "last-object.jsonl").open("a") as stream:
        stream.write(json.dumps(record) + "\n")
    if step % 10 == 0:
        rgb = obs["rgb"][0, -3:].permute(1, 2, 0).cpu().numpy()
        contours, _ = cv2.findContours(
            masks[0].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        overlay = cv2.drawContours(rgb.copy(), contours, -1, (0, 255, 255), 1)
        Image.fromarray(np.concatenate([rgb, overlay], axis=1)).save(
            out / f"last-{cycle}-{attempt}-{step:03}.jpg"
        )
