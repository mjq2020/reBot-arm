"""Evaluate published handoff checkpoints from the normal observation pose."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from torch.utils.tensorboard import SummaryWriter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--min-free-mib", type=int, default=7500)
    args = parser.parse_args()
    root = args.run.resolve()
    plan = json.loads((root / "launch.json").read_text())
    gpu = args.gpu_uuid
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID",
               OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", OMNI_KIT_ACCEPT_EULA="YES", PYTHONUNBUFFERED="1")
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "RANK", "WORLD_SIZE"):
        env.pop(key, None)
    for step in plan["intermediate_evaluations"]:
        checkpoint = root / f"train/model_{step}.pt"
        progress = root / "train/rank_0/progress.json"
        while not (checkpoint.exists() and progress.exists() and json.loads(progress.read_text())["iteration"] > step):
            state = root / "status.json"
            if state.exists() and json.loads(state.read_text())["state"] in ("failed", "stopped", "complete"):
                return
            time.sleep(12)
        out = root / "heldout" / f"step-{step:05}"
        out.mkdir(parents=True, exist_ok=True)
        with (root.parent / f"evaluation-{gpu}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (out / "evaluation.json").exists():
                while int(subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-gpu=memory.free",
                                                   "--format=csv,noheader,nounits"], text=True)) < args.min_free_mib:
                    time.sleep(12)
                cmd = plan["evaluation"].copy()
                for flag, val in (("--outdir", out), ("--resume", checkpoint), ("--eval-episodes", 32)):
                    cmd[cmd.index(flag) + 1] = str(val)
                with (out / "console.log").open("ab") as log:
                    subprocess.run(cmd, cwd=root.parents[2], env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
        result = json.loads((out / "evaluation.json").read_text())
        assert result["episodes"] == 32 and result["checkpoint"] == str(checkpoint)
        metrics = {**result["handoff"], **result["request_pose"]}
        if metrics["visible_episodes"]:
            metrics["stable_lift_rate"] = metrics["stable_lifts"] / metrics["visible_episodes"]
        with SummaryWriter(str(root / "train"), filename_suffix=".heldout") as writer:
            for name, value in metrics.items():
                writer.add_scalar("Heldout32/" + name, value, step)
        print(step, metrics, flush=True)


if __name__ == "__main__":
    main()
