"""Exercise Isaac Sim RTX RGB capture, changing geometry, and a small GPU model."""

import argparse
import faulthandler
import json
from pathlib import Path
import sys
import time
import traceback

parser = argparse.ArgumentParser()
parser.add_argument("--renderer", default="RealTimePathTracing")
parser.add_argument("--threads", type=int, default=16)
parser.add_argument("--frames", type=int, default=12)
parser.add_argument("--async-loads", action="store_true")
parser.add_argument("--outdir", required=True)
args = parser.parse_args()
outdir = Path(args.outdir).resolve()
outdir.mkdir(parents=True, exist_ok=True)
root = Path(__file__).resolve().parents[1]
sys.argv = [sys.argv[0]]
started = time.monotonic()


def report(phase, **details):
    event = {"phase": phase, "seconds": round(time.monotonic() - started, 3), **details}
    print("RGB_PROBE " + json.dumps(event), flush=True)
    with (outdir / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(event) + "\n")


faulthandler.enable()
faulthandler.dump_traceback_later(90, repeat=True)
report("before_startup", renderer=args.renderer, threads=args.threads)
from isaacsim import SimulationApp

app = SimulationApp(
    {
        "headless": True,
        "active_cuda_gpus": [0],
        "physics_gpu": 0,
        "multi_gpu": False,
        "max_gpu_count": 1,
        "limit_cpu_threads": args.threads,
        "width": 256,
        "height": 256,
        "renderer": args.renderer,
        "sync_loads": not args.async_loads,
        "enable_crashreporter": False,
        "extra_args": [
            "--/app/settings/persistent=false",
            # Lab normally drives cameras itself; this standalone probe uses Replicator.step.
            "--/exts/omni.replicator.core/Orchestrator/enabled=true",
            "--/log/file=" + str(outdir / "kit.log"),
        ],
    },
    experience=str(root / "IsaacLab/apps/isaaclab.python.headless.rendering.kit"),
)
report("startup_returned")
exit_status = 0
try:
    import numpy as np
    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image
    from pxr import Gf, UsdGeom
    import torch

    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    table = UsdGeom.Cube.Define(stage, "/World/Table")
    table.CreateSizeAttr(1.0)
    table.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
    table.AddScaleOp().Set(Gf.Vec3d(1.6, 1.2, 0.1))
    table.CreateDisplayColorAttr([(0.4, 0.4, 0.4)])
    cube = UsdGeom.Cube.Define(stage, "/World/RedCube")
    cube.CreateSizeAttr(0.18)
    translation = cube.AddTranslateOp()
    translation.Set(Gf.Vec3d(-0.35, 0, 0.1))
    cube.CreateDisplayColorAttr([(0.9, 0.02, 0.02)])
    rep.create.light(light_type="Dome", intensity=600, color=(1, 1, 1))
    rep.create.light(light_type="Distant", rotation=(315, 0, 30), intensity=2500)
    camera = rep.create.camera(position=(1.4, -1.8, 1.4), look_at=(0, 0, 0), focal_length=24)
    product = rep.create.render_product(camera, (256, 256))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([product])
    report("scene_ready")
    for _ in range(4):
        rep.orchestrator.step(rt_subframes=4)
    report("warmup_complete")
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 8, 3, stride=2), torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(8, 7),
    ).to("cuda:0").eval()
    frames, centers, timings = [], [], []
    for i in range(args.frames):
        x = -0.35 + 0.7 * i / max(1, args.frames - 1)
        translation.Set(Gf.Vec3d(x, 0, 0.1))
        frame_start = time.monotonic()
        rep.orchestrator.step(rt_subframes=4)
        pixels = np.array(rgb.get_data(), copy=True)[..., :3]
        assert pixels.shape == (256, 256, 3), pixels.shape
        assert np.isfinite(pixels).all() and pixels.std() > 1
        float_pixels = pixels.astype(np.float32)
        red = (float_pixels[..., 0] > float_pixels[..., 1] * 1.5 + 10) & (
            float_pixels[..., 0] > float_pixels[..., 2] * 1.5 + 10
        )
        yy, xx = np.nonzero(red)
        assert len(xx) > 20, "Red object is absent from the camera image"
        centers.append([float(xx.mean()), float(yy.mean())])
        with torch.inference_mode():
            observation = torch.from_numpy(pixels).to("cuda:0").permute(2, 0, 1).unsqueeze(0).float() / 255
            action = model(observation)
            assert tuple(action.shape) == (1, 7) and bool(torch.isfinite(action).all())
        timings.append(time.monotonic() - frame_start)
        frames.append(pixels)
        if i in (0, args.frames // 2, args.frames - 1):
            Image.fromarray(pixels).save(outdir / f"rgb_{i:03d}.png")
        report("frame", index=i, red_pixels=len(xx), centroid=centers[-1], model_device=str(action.device))
    movement = float(np.linalg.norm(np.array(centers[-1]) - centers[0]))
    difference = float(np.abs(frames[-1].astype(float) - frames[0].astype(float)).mean())
    assert movement > 5, f"RGB did not track moving object: {movement} pixels"
    result = {"status": "passed", "renderer": args.renderer, "frames": len(frames),
              "resolution": [256, 256], "centroid_movement_pixels": movement,
              "first_last_mean_absolute_difference": difference,
              "mean_capture_and_inference_seconds": float(np.mean(timings)),
              "rgb_to_cuda_model": True, "trained_policy": False}
    (outdir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    report("passed", **result)
    rgb.detach([product])
except Exception as exc:
    exit_status = 1
    report("failed", error=str(exc))
    traceback.print_exc()
finally:
    faulthandler.cancel_dump_traceback_later()
    report("closing", exit_status=exit_status)
    app.close(exit_code=exit_status)
