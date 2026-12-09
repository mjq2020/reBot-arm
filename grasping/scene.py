"""Build an isolated training copy of the user's room, arm and wrist camera."""

from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics


def wrist_camera_mount(env, env_index=0):
    """Authored transform from the wrist link to the USD optical frame."""
    suffix = env.camera.cfg.prim_path.split("/Room/")[1]
    camera = env.scene.stage.GetPrimAtPath(env.scene.env_prim_paths[env_index] + "/Room/" + suffix)
    return (np.array(UsdGeom.Xformable(camera.GetParent()).GetLocalTransformation()).T
            @ np.array(UsdGeom.Xformable(camera).GetLocalTransformation()).T)


def configure_wrist_camera(camera_prim, implementation):
    """Apply optional lens geometry in end_link coordinates to the isolated USD scene."""
    from pxr import Gf

    tilt = implementation.get("camera_mount_tilt_deg")
    optics = implementation.get("camera_optics")
    if tilt is None and optics is None:
        return
    mount = UsdGeom.Xformable(camera_prim.GetParent())
    pose = mount.GetLocalTransformation()
    if tilt is not None:
        angle = np.deg2rad(tilt)
        forward = Gf.Vec3d(float(np.cos(angle)), 0, -float(np.sin(angle)))
        center = pose.ExtractTranslation()
        pose = Gf.Matrix4d().SetLookAt(center, center + forward, Gf.Vec3d(0, 0, 1)).GetInverse()
    if optics is not None:
        camera = UsdGeom.Camera(camera_prim)
        lens_in_mount = camera.GetLocalTransformation().ExtractTranslation()
        meters_per_unit = UsdGeom.GetStageMetersPerUnit(camera_prim.GetStage())
        lens_in_end = Gf.Vec3d(*optics["optical_center_in_end_m"]) / meters_per_unit
        pose.SetTranslateOnly(lens_in_end - pose.TransformDir(lens_in_mount))
        units_per_mm = 0.01 / meters_per_unit
        width, height = optics["sensor_window_mm"]
        camera.GetFocalLengthAttr().Set(optics["focal_length_mm"] * units_per_mm)
        camera.GetHorizontalApertureAttr().Set(width * units_per_mm)
        camera.GetVerticalApertureAttr().Set(height * units_per_mm)
    mount.ClearXformOpOrder()
    mount.AddTransformOp().Set(pose)


def prepare_scene(source: Path, destination: Path, spec: dict | None = None) -> dict:
    """Flatten a snapshot without modifying the live WebRTC scene or vendor assets."""
    original = Usd.Stage.Open(str(source))
    original.Flatten().Export(str(destination))
    from pxr import PhysxSchema
    stage = Usd.Stage.Open(str(destination))
    for prim in list(stage.GetPseudoRoot().GetChildren()):
        if prim.GetPath() != "/World":
            stage.RemovePrim(prim.GetPath())
    for name in ("Physics", "Objects", "Cameras"):
        stage.RemovePrim("/World/" + name)
    robot = stage.GetPrimAtPath("/World/Robot")
    if (spec or {}).get("implementation", {}).get("finger_collision") == "segmented":
        from grasping.variation import repair_finger_collisions
        repair_finger_collisions(stage, robot)
    # URDF import placed the articulation API on base_link while the world
    # joint is its sibling. Mark their common ancestor so PhysX recognizes a
    # fixed-base articulation and clones do not share an external world anchor.
    for prim in Usd.PrimRange(robot):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            for attr in prim.GetAttributes():
                if attr.GetName().startswith("physxArticulation:"):
                    robot.CreateAttribute(attr.GetName(), attr.GetTypeName()).Set(attr.Get())
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            prim.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
            prim.RemoveAppliedSchema("NewtonArticulationRootAPI")
    UsdPhysics.ArticulationRootAPI.Apply(robot)
    PhysxSchema.PhysxArticulationAPI.Apply(robot)
    # Persist physical contact reporting on each link for training and validation.
    for prim in Usd.PrimRange(robot):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
            rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            rb.CreateSolverPositionIterationCountAttr(16)
            rb.CreateSolverVelocityIterationCountAttr(4)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            collision.CreateContactOffsetAttr(0.001)
            collision.CreateRestOffsetAttr(0.0)
    cameras = [p for p in stage.Traverse() if p.IsA(UsdGeom.Camera)]
    camera = next(p for p in cameras if p.GetName() == "RGB")
    configure_wrist_camera(camera, (spec or {}).get("implementation", {}))
    end = next(p for p in Usd.PrimRange(robot) if p.GetName() == "end_link")
    fingers = {}
    for p in Usd.PrimRange(robot):
        if p.HasAPI(UsdPhysics.RigidBodyAPI) and "finger" in p.GetName():
            fingers[p.GetName()] = str(p.GetPath()).removeprefix("/World")
    stage.GetRootLayer().Save()
    return {
        "scene": str(destination),
        "camera": str(camera.GetPath()).removeprefix("/World"),
        "end": str(end.GetPath()).removeprefix("/World"),
        "fingers": fingers,
    }


def make_config(spec: dict, paths: dict, num_envs: int, seed: int, device: str):
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
    from isaaclab.envs import DirectRLEnvCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import CameraCfg, ContactSensorCfg
    from isaaclab.utils import configclass
    from isaaclab_physx.physics import PhysxCfg
    from isaaclab_physx.renderers import IsaacRtxRendererCfg

    prefix = "{ENV_REGEX_NS}/Room"
    render_wh = spec["observation"].get("camera_render_size_wh", spec["observation"]["training_image_size_wh"])
    home = dict(spec["scripted_cycle"]["observation_joint_positions_rad"])
    # Stage C1 starts at a reachable downward-looking pose. Rotating the wrist
    # vertically at the display scene's higher pose exceeds joint 4's limit.
    home.update(dict(zip([f"joint{i}" for i in range(1, 7)], spec["implementation"]["training_start_joint_positions_rad"])))
    home.update(spec["scripted_cycle"]["observation_finger_positions_m"])
    hardware = spec["implementation"].get("hardware_servo") or {}
    finger_stiffness = hardware.get("finger_stiffness_n_m", 400.)
    finger_paths = paths["fingers"]
    left = next(v for k, v in finger_paths.items() if "left" in k)
    right = next(v for k, v in finger_paths.items() if "right" in k)

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        room = AssetBaseCfg(prim_path=prefix, spawn=sim_utils.UsdFileCfg(usd_path=paths["scene"]))
        robot = ArticulationCfg(
            prim_path=prefix + "/Robot", spawn=None,
            init_state=ArticulationCfg.InitialStateCfg(pos=(-0.43, 0.08, 0.772), joint_pos=home),
            actuators={
                "arm": ImplicitActuatorCfg(
                    joint_names_expr=["joint[1-6]"], stiffness=500.0, damping=35.0,
                    joint_effort_limit={"joint[1-3]": 27.0, "joint[4-6]": 7.0},
                    joint_velocity_limit=1.5,
                ),
                "fingers": ImplicitActuatorCfg(
                    joint_names_expr=["finger_.*"], stiffness=finger_stiffness, damping=12.0,
                    joint_effort_limit=8.0, joint_velocity_limit=0.08,
                ),
            },
        )
        object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            spawn=sim_utils.CuboidCfg(
                size=tuple(spec["implementation"]["object_size_xyz_m"]),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                mass_props=sim_utils.MassCfg(mass=spec["implementation"]["object_mass_kg"]),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.9, dynamic_friction=0.75, restitution=0.0),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.7, 0.04, 0.02)),
                activate_contact_sensors=True,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(-0.10, 0.08, 0.776)),
        )
        left_contact = ContactSensorCfg(
            prim_path=prefix + left, update_period=0.0, history_length=120,
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
        )
        right_contact = ContactSensorCfg(
            prim_path=prefix + right, update_period=0.0, history_length=120,
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
        )
        object_contact = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Object", history_length=1,
            filter_prim_paths_expr=[prefix + left, prefix + right],
        )
        arm_contact = ContactSensorCfg(
            prim_path=prefix + "/Robot/Geometry/(link[1-6]|end_link|finger_.*_link)",
            history_length=1, filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
        )
        camera = CameraCfg(
            prim_path=prefix + paths["camera"], spawn=None,
            width=render_wh[0], height=render_wh[1],
            data_types=["rgb"], update_period=1 / 30,
            renderer_cfg=IsaacRtxRendererCfg(enable_scene_partitioning=False),
        )

    @configclass
    class EnvCfg(DirectRLEnvCfg):
        decimation = 12
        episode_length_s = spec["task"]["policy_timeout_s"]
        action_space = 5
        observation_space = 27
        state_space = 45
        compute_final_obs = True
        num_rerenders_on_reset = 2
        scene = SceneCfg(num_envs=num_envs, env_spacing=5.5, replicate_physics=True, clone_in_fabric=False)
        sim = sim_utils.SimulationCfg(
            dt=1 / 120, render_interval=4, device=device, use_fabric=False,
            physics=PhysxCfg(min_position_iteration_count=16, min_velocity_iteration_count=4,
                             solve_articulation_contact_last=True),
        )

    cfg = EnvCfg()
    policy_state_dims = {"full": 27, "gripper": 2, "gripper_z": 3, "gripper_z0_z": 4, "gripper_z_dyaw": 5}
    cfg.observation_space = policy_state_dims[spec["observation"].get("policy_state", "full")]
    if (spec["observation"].get("near_focus_blur") or {}).get("episode_probability", 0):
        cfg.scene.camera.data_types.append("distance_to_image_plane")
    if spec["implementation"].get("visibility_control"):
        from grasping.visibility_control import TARGET_RGBA
        cfg.action_space = 6
        cfg.scene.object.spawn.semantic_tags = [("class", "grasp_target")]
        cfg.scene.camera.data_types.append("semantic_segmentation")
        cfg.scene.camera.renderer_cfg.semantic_segmentation_mapping = {"class:grasp_target": TARGET_RGBA}
    if spec["implementation"].get("sim_to_real"):
        # PhysX must parse each separately authored material and body mass.
        cfg.scene.replicate_physics = False
    history = max(1, round(spec["success"]["hold_duration_s"] / cfg.sim.dt))
    cfg.scene.left_contact.history_length = cfg.scene.right_contact.history_length = history
    cfg.seed = seed
    if spec.get("randomization", {}).get("enabled", False):
        from grasping.variation import make_object_spawner
        cfg.scene.object.spawn = make_object_spawner(spec, num_envs, seed)
        cfg.scene.replicate_physics = False
    return cfg
