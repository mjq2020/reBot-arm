"""Start a detached training run and record the exact launch for later inspection."""

import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from grasping.checkpoints import configure_table_checkpoint
from grasping.config import add_config_options, load_config, preview, resolve_training_args

parser = argparse.ArgumentParser()
add_config_options(parser)
parser.add_argument("--gpus", help="Comma-separated visible GPU indices or UUIDs")
parser.add_argument("--seed", type=int)
parser.add_argument("--config", default=str(ROOT / "configs/grasping_v5.json"))
parser.add_argument("--outdir", type=Path, help="New, unused run directory")
parser.add_argument("--update-latest", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--num-envs", type=int, help="Environments on each GPU")
parser.add_argument("--iterations", type=int, help="Defaults to the configured run length")
parser.add_argument("--save-interval", type=int)
parser.add_argument("--resume")
parser.add_argument("--init-weights")
parser.add_argument("--fabric", action=argparse.BooleanOptionalAction, default=None)
parser.add_argument("--fast-control", action=argparse.BooleanOptionalAction, default=None)
parser.add_argument("--render-hz", type=int, choices=[10, 30])
parser.add_argument("--mini-batches", type=int)
args = parser.parse_args()
if args.resume and args.init_weights:
    parser.error("Use either --resume or --init-weights")
try:
    resolved_spec = load_config(args.config, args.overrides)
    resolve_training_args(args, resolved_spec, detached=True)
    configure_table_checkpoint(resolved_spec, args.init_weights, args.resume)
except (ValueError, OSError) as exc:
    parser.error(str(exc))
gpus = args.gpus or os.environ.get("ISAAC_GPUS") or os.environ.get("CUDA_VISIBLE_DEVICES", "0,1")
if not all(g.strip() and g == g.strip() for g in gpus.split(",")) or len(set(gpus.split(","))) != len(gpus.split(",")):
    parser.error("Select distinct devices separated by commas with --gpus")
if args.print_config:
    print(preview(args, resolved_spec))
    sys.exit(0)
outdir = (args.outdir.resolve() if args.outdir else
          ROOT / "logs/grasping" / datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
outdir.mkdir(parents=True)
latest = ROOT / "logs/grasping/latest"
if args.update_latest and latest.exists() and not latest.is_symlink():
    raise RuntimeError(f"Refusing to replace existing non-symlink {latest}")
snapshot = outdir / "source"
snapshot.mkdir()
for name in ("grasping", "configs"):
    shutil.copytree(ROOT / name, snapshot / name, ignore=shutil.ignore_patterns("__pycache__"))
shutil.copy2(ROOT / "scripts/train_grasping.py", snapshot / "train_grasping.py")
shutil.copy2(ROOT / "assets/grasp_objects/library.json", snapshot / "library.json")
(outdir / "input-config.json").write_text(json.dumps(resolved_spec, indent=2))
wrapper = "run-grasping-multigpu.sh" if "," in gpus else "run-grasping.sh"
command = [str(ROOT / wrapper), "--outdir", str(outdir),
           "--config", str(outdir / "input-config.json"),
           "--seed", str(args.seed), "--num-envs", str(args.num_envs), "--iterations", str(args.iterations),
           "--save-interval", str(args.save_interval), "--render-hz", str(args.render_hz),
           "--mini-batches", str(args.mini_batches)]
if args.fabric:
    command += ["--fabric"]
if args.fast_control:
    command += ["--fast-control"]
if args.resume:
    command += ["--resume", str(Path(args.resume).resolve())]
if args.init_weights:
    command += ["--init-weights", str(Path(args.init_weights).resolve())]
with (outdir / "train.log").open("ab", buffering=0) as output:
    process = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, start_new_session=True,
                               env={**os.environ, "ISAAC_GPUS": gpus, "ISAAC_GPU": gpus})
metadata = {"pid": process.pid, "process_group": process.pid, "command": command,
            "gpus": gpus, "source_config": str(Path(args.config).resolve()), "launcher_args": sys.argv[1:],
            "outdir": str(outdir), "launched_at": datetime.datetime.now(datetime.timezone.utc).isoformat()}
(outdir / "launch.json").write_text(json.dumps(metadata, indent=2))
if args.update_latest:
    latest.parent.mkdir(parents=True, exist_ok=True)
    temporary = latest.with_name(f".latest-{os.getpid()}")
    temporary.symlink_to(os.path.relpath(outdir, latest.parent), target_is_directory=True)
    temporary.replace(latest)
print(json.dumps(metadata, indent=2))
