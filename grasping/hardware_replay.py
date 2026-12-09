"""Open-loop comparison of Isaac dynamics with recorded wrist policy decisions."""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from grasping.scene import wrist_camera_mount


def read_trace(path, seconds):
    path = Path(path)
    profile_path = next((p / "encoder-profile.json" for p in path.parents
                         if (p / "encoder-profile.json").is_file()), None)
    if profile_path is None:
        raise ValueError(f"No archived encoder profile for {path}")
    profile = json.loads(profile_path.read_text())
    mapping = profile.get("model_joint_map")
    signs = np.array([m["sign"] for m in mapping] if mapping else [1.] * 6)
    offsets = np.array([m["offset_rad"] for m in mapping] if mapping else profile["model_offsets_rad"])
    points = sorted(profile["gripper_policy"]["jaw_opening"]["points"])
    joint_axis, widths = np.array(points).T
    with path.open() as stream:
        rows = [r for line in stream if "joints" in (r := json.loads(line)) and "target" in r]
    if not rows:
        raise ValueError(f"No recorded commands in {path}")
    stamps = np.array([r["monotonic"] for r in rows])
    if np.any(np.diff(stamps) <= 0) or stamps[-1] - stamps[0] < seconds:
        raise ValueError(f"Invalid or short replay trace: {path}")
    measured = np.array([r["joints"] for r in rows])
    state = np.column_stack((measured[:, :6] * signs + offsets,
                             np.interp(measured[:, 6], joint_axis, widths)))
    # A skipped inference causes a latched hold in the deployed controller.
    commands = np.array([(r.get("program_action") or r["result"]["raw"]) if r["applied"]
                         else [0.] * 5 + [-1.] for r in rows])
    return commands, stamps - stamps[0], state


def replay(env, paths, seconds):
    env.validation_mode = True
    traces = [read_trace(path, seconds) for path in paths]
    ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int32)
    q = env.robot.data.joint_pos.torch.clone()
    for i, (_, _, feedback) in enumerate(traces):
        arm, gap = feedback[0, :6], feedback[0, 6]
        q[i, env.arm_ids] = q.new_tensor(arm)
        q[i, env.finger_ids] = q.new_tensor([gap / 2, -gap / 2])
    env.robot.write_joint_position_to_sim_index(position=q, env_ids=ids)
    env.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=ids)
    env.robot.actuators.target_command.set_position_index(value=q, env_ids=ids)
    env.joint_targets.copy_(q)
    env.visibility.reset(env, ids, q)
    env.opening.copy_(q[:, env.finger_ids].abs().sum(1))
    if getattr(env, "hardware_servo", None) is not None:
        env.hardware_servo.reset(ids, q)
    # Replay free-space segments without introducing contact with an unrelated simulated block.
    pose = env.object.data.root_link_pose_w.torch.clone()
    pose[:, :2] = env.scene.env_origins[:, :2] + q.new_tensor([.35, -.23])
    env.object.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    env.sim.forward()
    sim_rows = [[] for _ in traces]
    mounts = [wrist_camera_mount(env, i) for i in range(len(paths))]
    for step in range(round(seconds/env.step_dt) + 1):
        end = env.robot.data.body_link_pose_w.torch[:, env.ee_id].clone()
        end[:, :3] -= env.scene.env_origins
        ends = end.cpu().numpy()
        motor = env.robot.data.joint_pos.torch
        arm = motor[:, env.arm_ids].cpu().numpy()
        gap = motor[:, env.finger_ids].abs().sum(1).cpu().numpy()
        commands = []
        for i, (raw, stamps, feedback) in enumerate(traces):
            t = step * env.step_dt
            idx = max(0, np.searchsorted(stamps, t, side="right") - 1)
            commands.append(raw[idx])
            # Interpolate feedback at simulation time; retain sample-and-hold for commands.
            nxt = min(idx + 1, len(stamps) - 1)
            frac = (t - stamps[idx]) / max(stamps[nxt] - stamps[idx], 1e-9)
            real = feedback[idx] * (1-frac) + feedback[nxt] * frac
            mat = np.eye(4)
            mat[:3, :3] = Rotation.from_quat(ends[i, 3:]).as_matrix()
            mat[:3, 3] = ends[i, :3]
            sim_rows[i].append(dict(t=t, real_q=real.tolist(), sim_q=np.r_[arm[i], gap[i]].tolist(),
                                    optical_world=(mat @ mounts[i]).tolist(),
                                    end_local=ends[i, :3].tolist()))
        if step < round(seconds/env.step_dt):
            env.step(torch.as_tensor(np.asarray(commands), device=env.device, dtype=q.dtype))
    results = []
    for path, history in zip(paths, sim_rows):
        delta = np.array([r["sim_q"] for r in history]) - np.array([r["real_q"] for r in history])
        metrics = dict(arm_rmse_deg=float(np.rad2deg(np.sqrt(np.mean(delta[:, :6]**2)))),
                       aperture_rmse_mm=float(1000*np.sqrt(np.mean(delta[:, 6]**2))))
        results.append(dict(trace=str(Path(path).resolve()), metrics=metrics, history=history))
    return results
