"""Bundle the board loop, tested model and SDK for installation on reCamera."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

from scipy.spatial.transform import Rotation
import rebot
from rebot_companion.kinematics import URDF_CHAIN

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from grasping.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Original weights matching the export manifest")
    parser.add_argument("--rgb-lib", type=Path, required=True, help="SG2002 build of planar_rgb.c")
    parser.add_argument("--path-lib", type=Path, help="SG2002 build of grasp_path.c for fast path checks")
    parser.add_argument("--launcher", type=Path, help="SG2002 build of grasp_main.go; compile the loop on the board with build_grasp.py")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = load_config(args.spec)
    impl = spec["implementation"]
    hand = impl["pose_handoff"]
    manifest = json.loads(args.model.with_name("policy.json").read_text())
    if (
        manifest["components"] != spec["action"]["components"]
        or manifest["components"][-2:] != ["request_handoff", "enable_motion"]
        or manifest["policy_hz"] != spec["timing"]["policy_hz"]
        or manifest["history_steps"] != [9, 6, 3, 0]
        or (manifest["width"], manifest["height"]) != (224, 126)
    ):
        raise ValueError("Model inputs or actions do not match the wrist controller")
    if args.checkpoint:
        if (
            hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != manifest.get("checkpoint_sha256")
            or manifest.get("source_stage") != impl["stage"]
        ):
            raise ValueError("Checkpoint or policy stage differs from the exported model")
    elif not (
        manifest.get("source_iteration") == 1200
        and hashlib.sha256(args.model.read_bytes()).hexdigest()
        == "67155f64fa58755fd0dcc1563b02a9679cb365bee9dffb14844f6f1b845171ee"
    ):
        raise ValueError("Supply the source checkpoint for this model")
    chain = []
    for _, xyz, rpy, axis in URDF_CHAIN:
        x, y, z, w = Rotation.from_euler("xyz", rpy).as_quat()
        chain.append([xyz, [w, x, y, z], axis])
    settings = dict(
        chain=chain,
        model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        source_stage=impl["stage"],
        source_iteration=manifest["source_iteration"],
        origin=[-0.43, 0.08, 0.772],
        observation=impl["training_start_joint_positions_rad"],
        min_xyz=impl["tcp_workspace_min_m"],
        max_xyz=impl["tcp_workspace_max_m"],
        vertical_z=impl["pitch_schedule_vertical_below_z_m"],
        observation_z=impl["pitch_schedule_observation_z_m"],
        pitch=impl["observation_pitch_rad"],
        hz=manifest["policy_hz"],
        horizon=round(spec["task"]["policy_timeout_s"] * manifest["policy_hz"]),
        yaw_range=impl["yaw_range_rad"],
        yaw_step=spec["action"]["yaw_limit_rad_per_policy_step"],
        translation=spec["action"]["translation_norm_limit_m_per_policy_step"],
        request_threshold=hand["request_threshold"],
        request_steps=2,
        descent=0.005,
        lift=hand["lift_distance_m"],
        open_m=hand["open_aperture_m"],
        enable_threshold=impl["visibility_control"]["enable_threshold"],
    )
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp)
        for name in (
            "board_loop.py",
            "board_services.py",
            "board_watch.py",
            "launch_profile.py",
            "board_geometry.py",
            "board_predict.py",
            "board_camera.py",
            "closing_contact.py",
            "infer.py",
            "policy_observation.py",
            "grasp-loop",
        ):
            shutil.copy2(HERE / name, dst / name)
        shutil.copytree(
            Path(rebot.__file__).parent,
            dst / "rebot",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        license_path = next(
            iter(
                Path(rebot.__file__)
                .resolve()
                .parent.parent.glob("rebot_companion-*.dist-info/licenses/LICENSE")
            ),
            None,
        )
        if license_path is None:
            license_path = Path(rebot.__file__).resolve().parents[1] / "LICENSE"
        shutil.copyfile(license_path, dst / "rebot" / "LICENSE")
        shutil.copyfile(args.rgb_lib, dst / "libplanar_rgb.so")
        if args.path_lib:
            shutil.copyfile(args.path_lib, dst / "libgrasp_path.so")
        if args.launcher:
            shutil.copyfile(args.launcher, dst / "grasp-launcher")
            shutil.copy2(HERE / "build_grasp.py", dst / "build_grasp.py")
        shutil.copyfile(args.model, dst / "wrist.cvimodel")
        shutil.copyfile(args.model.with_name("policy.json"), dst / "policy.json")
        (dst / "settings.json").write_text(json.dumps(settings, allow_nan=False))
        with tarfile.open(args.output, "x:gz") as out:
            for item in sorted(dst.iterdir()):
                out.add(item, arcname=item.name)


if __name__ == "__main__":
    main()
