"""Installation variation, actuator response and wrist RGB for grasp experiments."""
import numpy as np
import torch
from pxr import Gf, UsdGeom
from scipy.spatial.transform import Rotation


class TransferVariation:
    def __init__(self, scene, cfg, settings, stress=None):
        self.settings = settings
        camera_path = "/Room/" + cfg.scene.camera.prim_path.split("/Room/", 1)[1]
        self.installations = []
        self.rngs = []
        self.materials = []
        self.object_physics = []
        collection = getattr(cfg.scene.object, "rigid_objects", None)
        self.single_block = collection is None
        self.rgb_delay = None
        self.delay_probabilities = stress["rgb_delay_probabilities"] if stress else None
        self.max_delay = (len(self.delay_probabilities) - 1 if stress else
                          int(settings.get("rgb_one_step_delay_probability", 0.) > 0))
        nominal_physics = {}
        for i, path in enumerate(scene.env_prim_paths):
            rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, i, 7901]))
            self.rngs.append(rng)
            camera = scene.stage.GetPrimAtPath(path + camera_path)
            mount = UsdGeom.Xformable(camera.GetParent()).GetOrderedXformOps()[0]
            wood = scene.stage.GetPrimAtPath(path + "/Room/Materials/HoneyWood/diff").GetAttribute("inputs:scale")
            wall = scene.stage.GetPrimAtPath(path + "/Room/Materials/SageWall/Surface").GetAttribute("inputs:diffuseColor")
            if i == 0:
                nominal = np.array(mount.Get()).T.copy()
                self.wood_rgb = np.array(wood.Get())[:3]
                self.wall_rgb = np.array(wall.Get())
            def symmetric(key):
                return rng.uniform(-settings[key], settings[key], 3)
            shift = symmetric("camera_translation_m")
            angles = symmetric("camera_rotation_deg")
            if stress:
                angles[0] += stress["camera_local_x_probe_deg"] * (1 if i % 2 else -1)
            matrix = nominal.copy()
            matrix[:3, 3] += shift
            matrix[:3, :3] = nominal[:3, :3] @ Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
            mount.Set(Gf.Matrix4d(matrix.T.tolist()))
            self.materials.append((wood, wall))
            self.installations.append(dict(camera_shift_m=shift.tolist(), camera_rpy_deg=angles.tolist(),
                                           tcp_bias_m=symmetric("tcp_calibration_m").tolist()))
            physics_rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, i, 7902]))
            physical_objects = {}
            for index, name in enumerate(("block",) if self.single_block else collection):
                if self.single_block:
                    obj = scene.stage.GetPrimAtPath(path + "/Object")
                    mat = obj.GetChild("geometry").GetChild(cfg.scene.object.spawn.physics_material_path)
                else:
                    obj = scene.stage.GetPrimAtPath(f"{path}/Objects/Obj_{index:02d}")
                    mat = obj.GetChild("ContactMaterial")
                mass = obj.GetAttribute("physics:mass")
                static = mat.GetAttribute("physics:staticFriction")
                dynamic = mat.GetAttribute("physics:dynamicFriction")
                if i == 0:
                    nominal_physics[name] = mass.Get(), static.Get(), dynamic.Get()
                mass_kg, static_mu, dynamic_mu = nominal_physics[name]
                mass_kg *= 1 + physics_rng.uniform(-1, 1) * settings["object_mass_fraction"]
                friction = 1 + physics_rng.uniform(-1, 1) * settings["object_friction_fraction"]
                mass.Set(mass_kg)
                static.Set(static_mu * friction)
                dynamic.Set(dynamic_mu * friction)
                physical_objects[name] = dict(mass_kg=mass_kg, static_friction=static_mu * friction,
                                              dynamic_friction=dynamic_mu * friction)
            self.object_physics.append(physical_objects)

    def initialize_robot(self, env):
        self.kp = env.robot.data.joint_stiffness.torch.clone()
        self.kd = env.robot.data.joint_damping.torch.clone()
        self.tcp_offset = env.tcp_offset + env.tcp_offset.new_tensor([r["tcp_bias_m"] for r in self.installations])
        self.home_q = env.robot.data.default_joint_pos.torch.clone()
        self.rgb_gain = env.actions.new_ones(env.num_envs, 3, 1, 1)
        if self.max_delay:
            self.rgb_delay = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self.last_reset = [None] * env.num_envs
        expected = env.actions.new_tensor([[p["mass_kg"] for p in lane.values()] for lane in self.object_physics])
        asset = env.object if self.single_block else env.pool
        measured = asset.data.body_mass.torch.reshape_as(expected)
        if not torch.allclose(measured, expected, rtol=1e-4, atol=1e-7):
            raise RuntimeError("Spawned object masses disagree with sampled masses")

    def reset(self, env, ids, home):
        records = []
        settings = self.settings
        for i in ids.tolist():
            rng = self.rngs[i]
            def scale(key, size=None):
                amount = settings[key]
                return rng.uniform(1 - amount, 1 + amount, size)
            wood, wall = self.materials[i]
            wood_rgb = self.wood_rgb * scale("wood_gain_fraction", 3)
            wall_rgb = self.wall_rgb * scale("wall_gain_fraction", 3)
            wood.Set(Gf.Vec4f(*wood_rgb, 1.))
            wall.Set(Gf.Vec3f(*wall_rgb))
            angle = settings["home_joint_offset_deg"]
            records.append(dict(**self.installations[i], home_joint_offset_rad=np.deg2rad(rng.uniform(-angle, angle, 6)).tolist(),
                                stiffness_factor=scale("drive_stiffness_fraction"), damping_factor=scale("drive_damping_fraction"),
                                rgb_gain=(scale("rgb_exposure_fraction") * scale("rgb_channel_gain_fraction", 3)).tolist(),
                                wood_scale=wood_rgb.tolist(), wall_color=wall_rgb.tolist()))
            if self.rgb_delay is not None:
                records[-1]["rgb_delay_steps"] = (int(rng.choice(len(self.delay_probabilities), p=self.delay_probabilities))
                                                  if self.delay_probabilities is not None else
                                                  int(rng.random() < settings["rgb_one_step_delay_probability"]))
            self.last_reset[i] = records[-1]
        def values(key):
            return home.new_tensor([r[key] for r in records])
        home[:, env.arm_ids] += values("home_joint_offset_rad")
        limits = env.robot.data.joint_pos_limits.torch[ids]
        home.clamp_(min=limits[..., 0], max=limits[..., 1])
        self.home_q[ids] = home
        joints = env.arm_ids if self.single_block or env.visibility is not None else None
        kp = self.kp[ids][:, joints] if joints is not None else self.kp[ids]
        kd = self.kd[ids][:, joints] if joints is not None else self.kd[ids]
        env.robot.write_joint_stiffness_to_sim_index(stiffness=kp * values("stiffness_factor")[:, None],
                                                    env_ids=ids, joint_ids=joints)
        env.robot.write_joint_damping_to_sim_index(damping=kd * values("damping_factor")[:, None],
                                                  env_ids=ids, joint_ids=joints)
        if self.rgb_delay is not None:
            self.rgb_delay[ids] = values("rgb_delay_steps").long()
        self.rgb_gain[ids] = values("rgb_gain")[:, :, None, None]
        return records

    def camera_rgb(self, rgb):
        noise = torch.randn_like(rgb, dtype=torch.float32) * self.settings["rgb_noise_std_8bit"]
        return (rgb * self.rgb_gain + noise).round_().clamp_(0, 255).to(torch.uint8)
