"""Small, offline Isaac Sim 6.2 startup probe; run in .venv-sim62."""

import argparse
import importlib.metadata
import json
import os
import sys
import time
import traceback


def report(phase, **details):
    print("SIM62_PROBE " + json.dumps({"phase": phase, **details}), flush=True)


parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=10)
parser.add_argument("--mode", choices=("startup", "render", "physics"), default="startup")
parser.add_argument("--experience", default="")
args = parser.parse_args()
sys.argv = [sys.argv[0]]
report(
    "before_import",
    isaacsim=importlib.metadata.version("isaacsim"),
    cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
)

from isaacsim import SimulationApp

report("before_startup")
started = time.monotonic()
app = SimulationApp(
    {
        "headless": True,
        "active_cuda_gpus": [0],
        "physics_gpu": 0,
        "multi_gpu": False,
        "max_gpu_count": 1,
        "limit_cpu_threads": 16 if args.mode == "render" else 4,
        "width": 320,
        "height": 240,
        "enable_crashreporter": False,
        "extra_args": ["--/app/settings/persistent=false"]
        + (["--/exts/omni.replicator.core/Orchestrator/enabled=true"] if args.mode == "render" else []),
    },
    experience=args.experience,
)
exit_status = 0
try:
    report("startup_returned", seconds=round(time.monotonic() - started, 2))
    for _ in range(args.steps):
        app.update()
    report("updates_completed", count=args.steps)
    if args.mode == "render":
        import numpy as np
        import omni.replicator.core as rep

        rep.create.cube(position=(0, 0, 0), scale=0.5)
        rep.create.light(light_type="Distant", rotation=(315, 0, 0), intensity=3000)
        camera = rep.create.camera(position=(2, 2, 2), look_at=(0, 0, 0))
        product = rep.create.render_product(camera, (64, 64))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach([product])
        for _ in range(3):
            rep.orchestrator.step(rt_subframes=4)
        pixels = rgb.get_data()
        assert pixels.shape[:2] == (64, 64), f"Unexpected image shape: {pixels.shape}"
        spread = float(np.std(pixels[..., :3]))
        assert spread > 0, "Renderer returned a uniform image"
        report("render_passed", shape=list(pixels.shape), pixel_std=spread)
        rgb.detach([product])
    elif args.mode == "physics":
        import carb
        import omni.physics.tensors as tensors
        import omni.physx
        import omni.timeline
        import omni.usd
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdUtils

        settings = carb.settings.get_settings()
        settings.set("/physics/cudaDevice", 0)
        settings.set("/physics/suppressReadback", True)
        stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        scene.CreateGravityMagnitudeAttr(9.81)
        gpu_scene = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
        gpu_scene.CreateEnableGPUDynamicsAttr(True)
        gpu_scene.CreateBroadphaseTypeAttr("GPU")
        gpu_scene.CreateTimeStepsPerSecondAttr(60)
        cube = UsdGeom.Cube.Define(stage, "/World/ProbeCube")
        cube.CreateSizeAttr(0.1)
        cube.AddTranslateOp().Set(Gf.Vec3d(0, 0, 2))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
        UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateMassAttr(1.0)
        stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
        physx = omni.physx.get_physx_interface()
        physx_sim = omni.physx.get_physx_simulation_interface()
        physx_sim.attach_stage(stage_id)
        physx.start_simulation()
        physx.update_simulation(1.0 / 60.0, 0.0)
        physx_sim.fetch_results()
        sim_view = tensors.create_simulation_view("torch")
        sim_view.set_subspace_roots("/")
        bodies = sim_view.create_rigid_body_view("/World/ProbeCube")
        initial = bodies.get_transforms()
        initial_z = float(initial[0, 2].item())
        report("physics_started", tensor_device=str(initial.device), initial_z=initial_z)
        assert initial.is_cuda, "Physics tensors are on CPU; GPU simulation was not established"
        for _ in range(120):
            physx_sim.simulate(1.0 / 60.0, 0.0)
            physx_sim.fetch_results()
        final_z = float(bodies.get_transforms()[0, 2].item())
        assert final_z < initial_z - 0.05, f"Cube did not fall: {initial_z} -> {final_z}"
        report("gpu_physics_passed", initial_z=initial_z, final_z=final_z)
        physx_sim.detach_stage()
    report("probe_passed", mode=args.mode)
except Exception as exc:
    exit_status = 1
    report("probe_failed", mode=args.mode, error=str(exc))
    traceback.print_exc()
finally:
    report("closing", exit_status=exit_status)
    app.close(exit_code=exit_status)
report("closed")
sys.exit(exit_status)
