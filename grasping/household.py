"""RGB grasp attempts in episode-randomized household scenes.

Every environment owns a stable pool of training identities. Resets activate a
new subset; actors are never attached or moved while a grasp is being attempted.
In this base environment PPO episodes end at a verified grasp. TableClearingEnv
adds physical transfer, retries and a full-table terminal condition for C5.
"""
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import warp as wp
from pxr import Usd, UsdGeom, UsdPhysics

from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_conjugate, quat_mul
from grasping.env import GraspEnv
from grasping.object_library import EpisodeObjectSampler, sample_separated_layout
from grasping.appearance import set_object_appearance

ROOT = Path(__file__).resolve().parents[1]


def configure_household(cfg, spec, seed):
    import isaaclab.sim as sim
    from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg
    settings = spec["household_training"]
    sampler = EpisodeObjectSampler(ROOT / settings["library"], seed, split=settings["split"])
    entries = sampler.entries
    objects = {}
    for i, item in enumerate(entries):
        objects[item["id"]] = RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Objects/Obj_{i:02d}",
            spawn=sim.UsdFileCfg(
                usd_path=str(ROOT / item["usd"]), scale=(item["scale"],) * 3,
                rigid_props=[sim.UsdPhysicsRigidBodyCfg(),
                             PhysxRigidBodyCfg(linear_damping=.1, angular_damping=1.)],
                mass_props=sim.MassCfg(mass=item["mass_kg"]), activate_contact_sensors=True),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(3 + .2 * (i % 10), 3 + .2 * (i // 10), 10.)))
        if spec["implementation"].get("visibility_control"):
            objects[item["id"]].spawn.semantic_tags = [("class", "grasp_target")]
    cfg.scene.object = RigidObjectCollectionCfg(rigid_objects=objects)
    if spec["implementation"].get("visibility_control"):
        # Temporal antialiasing can leave the previous identity superimposed
        # on the first wrist image after a tabletop reset.
        cfg.scene.camera.renderer_cfg.antialiasing_mode = "FXAA"
        cfg.num_rerenders_on_reset = settings.get("reset_render_frames", cfg.num_rerenders_on_reset)
    filters = [v.prim_path for v in objects.values()]
    cfg.scene.left_contact.filter_prim_paths_expr = filters
    cfg.scene.right_contact.filter_prim_paths_expr = filters
    if spec["success"].get("pad_contact"):
        for sensor in (cfg.scene.left_contact, cfg.scene.right_contact):
            sensor.track_contact_points = True
            sensor.max_contact_data_count_per_prim = 64
    cfg.scene.arm_contact.filter_prim_paths_expr = filters
    cfg.scene.object_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Objects/Obj_.*", history_length=1)
    cfg.scene.replicate_physics = False
    return cfg


def geometry_points(item):
    """Collider vertices and interior references; use convex components, not a
    whole-object bounding-box center that may lie in the hole of a curved mesh.
    """
    stage = Usd.Stage.Open(str(ROOT / item["usd"]))
    cache = UsdGeom.XformCache()
    parts = []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
            transform = np.asarray(cache.GetLocalToWorldTransform(prim))
            points = (np.c_[points, np.ones(len(points))] @ transform)[:, :3] * item["scale"]
            parts.append(points)
    if not parts:
        raise ValueError(f"No physical collider for {item['id']}")
    # The mean of vertices is inside each convex collider. Avoid tiny end caps
    # when choosing a diagnostic grasp point or dense reach reward reference.
    refs = np.stack([p.mean(0) for p in parts])
    vertices = np.concatenate(parts)
    if len(parts) > 3:
        extent = np.ptp(vertices, axis=0)
        axis = int(np.argmax(extent[:2]))
        center = (vertices.min(0) + vertices.max(0)) / 2
        middle = np.abs(refs[:, axis] - center[axis]) <= .25 * extent[axis]
        if middle.any():
            refs = refs[middle]
    from scipy.spatial import ConvexHull
    vertices = vertices[ConvexHull(vertices).vertices]
    return vertices.astype(np.float32), refs.astype(np.float32)


class TargetData:
    def __init__(self, env):
        self.env = env

    @property
    def root_link_pose_w(self):
        e = self.env
        return SimpleNamespace(torch=e.pool.data.body_link_pose_w.torch[e.rows, e.target])

    @property
    def root_link_vel_w(self):
        e = self.env
        return SimpleNamespace(torch=e.pool.data.body_link_vel_w.torch[e.rows, e.target])


class HouseholdGraspEnv(GraspEnv):
    def _setup_scene(self):
        super()._setup_scene()
        settings = self.spec["household_training"].get("domain_randomization")
        if settings:
            from grasping.transfer import TransferVariation
            self.transfer = TransferVariation(self.scene, self.cfg, settings)

    def __init__(self, cfg, spec, **kwargs):
        super().__init__(cfg, spec, **kwargs)
        self.pool = self.object
        self.settings = spec["household_training"]
        if self.transfer is not None:
            self.transfer.initialize_robot(self)
        self.pad_settings = spec["success"].get("pad_contact")
        if self.pad_settings:
            self.pad_links = self.robot.find_bodies(["finger_left_link", "finger_right_link"], preserve_order=True)[0]
            self.pad_history = torch.zeros_like(self.hold_valid)
            self.orientation_history = self.hold_relative.new_zeros(self.num_envs, self.hold_valid.shape[1], 4)
        self.samplers = [EpisodeObjectSampler(ROOT / self.settings["library"], cfg.seed, env_id=i,
                         count_range=(1, 8), split=self.settings["split"]) for i in range(self.num_envs)]
        self.items = self.samplers[0].entries
        self.id_index = {x["id"]: i for i, x in enumerate(self.items)}
        self.rows = torch.arange(self.num_envs, device=self.device)
        self.target = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.active = torch.zeros(self.num_envs, len(self.items), dtype=torch.bool, device=self.device)
        self.gravity_enabled = torch.zeros_like(self.active)
        self.object = SimpleNamespace(data=TargetData(self))
        geometry = [geometry_points(x) for x in self.items]
        self.spawn_sizes = np.stack([2 * np.max(np.abs(v), axis=0) for v, _ in geometry])
        self.spawn_bottoms = np.array([v[:, 2].min() for v, _ in geometry])
        vcount, rcount = max(len(v) for v, _ in geometry), max(len(r) for _, r in geometry)
        vertices = np.zeros((len(self.items), vcount, 3), np.float32)
        refs = np.zeros((len(self.items), rcount, 3), np.float32)
        for i, (v, r) in enumerate(geometry):
            vertices[i] = v[0]; vertices[i, :len(v)] = v
            refs[i] = r[0]; refs[i, :len(r)] = r
        self.vertices = torch.tensor(vertices, device=self.device)
        self.refs = torch.tensor(refs, device=self.device)
        self.reference_index = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.initial_z = torch.zeros_like(self.active, dtype=torch.float32)
        self.records = [{} for _ in range(self.num_envs)]
        self.shape_completed = {x["family"]: deque(maxlen=1000) for x in self.items}
        self.pool_contact_order = [int(n.rsplit("_", 1)[-1]) for n in self.scene["object_contact"].body_names]
        self.contact_inverse = torch.tensor(np.argsort(self.pool_contact_order), device=self.device)
        expected = len(self.items)
        for side in ("left_contact", "right_contact"):
            actual = self.scene[side].data.normal_force_matrix_w.torch.shape[2]
            if actual != expected:
                raise RuntimeError(f"{side}: expected {expected} identity filters, got {actual}")
        self.count_max = 1
        self.episodes_since_promotion = 0
        self.fixed_ids = None
        self.fixed_validation_layout = True
        self.fixed_count = None
        self.approach = None
        if "approach" in spec["reward"]:
            from grasping.approach import ApproachReward
            self.approach = ApproachReward(self, spec["reward"]["approach"])

    def _get_observations(self):
        obs = super()._get_observations()
        if self.spec.get("table_training") and not hasattr(self, "phase"):
            # Grasp-only diagnostics and the WebRTC player run their own macro.
            obs["policy_active"] = torch.ones_like(self.success[:, None])
            obs["table_state"] = self.actions.new_zeros(self.num_envs, 5)
        return obs

    def _world_refs(self):
        pose = self.pool.data.body_link_pose_w.torch
        refs = self.refs[None].expand(self.num_envs, -1, -1, -1)
        rotations = pose[:, :, None, 3:7].expand(-1, -1, refs.shape[2], -1)
        return pose[:, :, None, :3] + quat_apply(rotations.reshape(-1, 4), refs.reshape(-1, 3)).reshape_as(refs)

    def select_target(self):
        if self.visibility is not None:
            # A camera-gated episode owns exactly one object. For concave shapes
            # target a point inside a collision component rather than an empty gap.
            pose = self.object.data.root_link_pose_w.torch
            local_tcp = quat_apply_inverse(pose[:, 3:7], self.tcp_pose()[0] - pose[:, :3])
            nearest = (self.refs[self.target] - local_tcp[:, None]).square().sum(-1).argmin(-1)
            self.reference_index = torch.where(self.was_grasped, self.reference_index, nearest)
            self.initial_object_z = self.initial_z[self.rows, self.target]
            return
        refs = self._world_refs()
        distance = (refs - self.tcp_pose()[0][:, None, None]).norm(dim=-1)
        best_distance, best_ref = distance.min(-1)
        best_distance.masked_fill_(~self.active, torch.inf)
        forces = torch.stack([self.scene[s].data.normal_force_matrix_w.torch[:, 0].norm(dim=-1)
                              for s in ("left_contact", "right_contact")], -1)
        bilateral = (forces > self.contact_threshold).all(-1) & self.active
        selected = best_distance.argmin(-1)
        contacting = bilateral.any(-1)
        selected = torch.where(contacting, (forces.min(-1).values * bilateral).argmax(-1), selected)
        # Once lifted, track that exact object until reset; do not credit switching.
        locked = self.was_grasped if not hasattr(self, "phase") else self.was_grasped | (self.phase != 0)
        selected = torch.where(locked, self.target, selected)
        changed = selected != self.target
        self.hold_valid[changed] = False
        self.samples[changed] = 0
        self.target = selected
        ref = best_ref[self.rows, selected]
        self.reference_index = torch.where(locked, self.reference_index, ref)
        self.initial_object_z = self.initial_z[self.rows, selected]

    def grasp_reference_world(self):
        pose = self.object.data.root_link_pose_w.torch
        return pose[:, :3] + quat_apply(pose[:, 3:7], self.refs[self.target, self.reference_index])

    def finger_forces(self, history=False):
        name = "normal_force_matrix_w_history" if history else "normal_force_matrix_w"
        values = []
        for side in ("left_contact", "right_contact"):
            value = getattr(self.scene[side].data, name).torch
            values.append(value[self.rows, :, 0, self.target].norm(dim=-1) if history
                          else value[self.rows, 0, self.target].norm(dim=-1))
        return torch.stack(values, -1)

    def external_object_contact(self):
        net = self.scene["object_contact"].data.net_normal_forces_w.torch[:, self.contact_inverse]
        external = net[self.rows, self.target].clone()
        for side in ("left_contact", "right_contact"):
            # Sensor forces act on the fingers, so their reaction on the object
            # has the opposite sign. Subtract that reaction from object net force.
            external += self.scene[side].data.normal_force_matrix_w.torch[self.rows, 0, self.target]
        return external.norm(dim=-1)

    def grasp_geometry(self):
        pose = self.object.data.root_link_pose_w.torch
        tcp, quat = self.tcp_pose()
        relative = quat_apply_inverse(quat, self.grasp_reference_world() - tcp)
        vertices = self.vertices[self.target]
        rotated = quat_apply(pose[:, None, 3:7].expand(-1, vertices.shape[1], -1).reshape(-1, 4),
                             vertices.reshape(-1, 3)).reshape_as(vertices)
        bottom = pose[:, 2] + rotated[:, :, 2].amin(-1) - self.scene.env_origins[:, 2]
        grip = (relative.abs() < self.inside_bounds).all(-1)
        if self.pad_settings:
            grip &= self.pad_contact()
        else:
            grip &= (self.finger_forces() > self.contact_threshold).all(-1)
        lift = pose[:, 2] - self.scene.env_origins[:, 2] - self.initial_object_z
        return relative, bottom, grip, lift

    def pad_contact(self):
        from grasping.pad_contact import inner_pad_pair
        points, forces = [], []
        poses = self.robot.data.body_link_pose_w.torch[:, self.pad_links]
        for side in ("left_contact", "right_contact"):
            data = self.scene[side].data
            points.append(data.contact_pos_w.torch[self.rows, 0, self.target])
            forces.append(data.normal_force_matrix_w.torch[self.rows, 0, self.target])
        rot = poses[..., 3:].reshape(-1, 4)
        points = quat_apply_inverse(rot, (torch.stack(points, 1) - poses[..., :3]).reshape(-1, 3))
        forces = quat_apply_inverse(rot, torch.stack(forces, 1).reshape(-1, 3))
        opening = self.robot.data.joint_pos.torch[:, self.finger_ids]
        return inner_pad_pair(points.reshape(-1, 2, 3), forces.reshape(-1, 2, 3), opening[:, 0] - opening[:, 1],
                              self.pad_settings, self.spec["success"]["minimum_normal_contact_force_per_finger_n"])

    def _record_hold(self, relative, grip):
        if self.pad_settings:
            wrist = self.robot.data.body_link_pose_w.torch[:, self.ee_id, 3:]
            obj = self.object.data.root_link_pose_w.torch
            self.pad_history[:, self.hold_cursor] = grip
            self.orientation_history[:, self.hold_cursor] = quat_mul(quat_conjugate(wrist), obj[:, 3:])
            relative = self.local_object()
        super()._record_hold(relative, grip)

    def _hold_contacts(self):
        if self.pad_settings:
            return self.pad_history.roll(-self.hold_cursor, dims=1)
        return super()._hold_contacts()

    def potential(self):
        relative, _, grip, lift = self.grasp_geometry()
        return self.grasp_potential(relative.norm(dim=-1), grip, lift)

    def _pre_physics_step(self, actions):
        self.select_target()
        if self.approach is not None:
            self.approach.before_action(self)
        super()._pre_physics_step(actions)

    def _get_rewards(self):
        reward = super()._get_rewards()
        if self.approach is not None:
            shaping = self.approach.reward(self)
            reward += shaping
            self.episode_return += shaping
        return reward

    def _get_dones(self):
        terminated, timeout = super()._get_dones()
        if self.pad_settings:
            dot = (self.orientation_history * self.orientation_history[:, self.hold_cursor, None]).sum(-1)
            self.success &= dot.abs().amin(-1) >= np.cos(np.deg2rad(self.pad_settings["max_relative_rotation_deg"]) / 2)
            self.extras["log"]["Grasp/inner_pad_coverage"] = self.pad_history.float().mean()
        if self.visibility is not None:
            self.extras["log"]["Scene/active_objects"] = self.active.sum(-1).float().mean()
            return terminated, timeout
        positions = self.pool.data.body_link_pose_w.torch[:, :, :3] - self.scene.env_origins[:, None]
        fallen = self.active & ((positions[:, :, 2] < .735) | (positions[:, :, 0].abs() > .6)
                                | (positions[:, :, 1].abs() > .35))
        self.unsafe |= fallen.any(-1)
        self.success &= ~self.unsafe
        self.extras["log"]["Scene/active_objects"] = self.active.sum(-1).float().mean()
        self.extras["log"]["Scene/curriculum_max_objects"] = float(self.count_max)
        if self.validation_mode:
            return terminated, timeout
        return self.unsafe | self.lost | self.success, timeout & ~self.unsafe

    def _camera_object_layout(self, ids):
        from grasping.visible_spawn import InstalledCameraSpawns

        if self.count_max != 1 or self.fixed_count not in (None, 1):
            raise ValueError("Camera-gated mesh placement expects exactly one object")
        selected = []
        for lane in ids.tolist():
            item = self.samplers[lane].sample(1)[0]
            if self.fixed_ids:
                item = self.items[self.id_index[self.fixed_ids[lane % len(self.fixed_ids)]]]
            selected.append(self.id_index[item["id"]])
        if self.visible_spawn is None:
            self.visible_spawn = InstalledCameraSpawns(self)
            self.camera.reset(ids)
        heights = self.spec["scripted_cycle"]["table_top_world_z_m"] + .001 - self.spawn_bottoms[selected]
        rng = np.random.default_rng(torch.randint(2**32, (), device=self.device).item())
        poses = self.visible_spawn.sample_reset(self, ids, heights, rng, self.fixed_reset_xy, self.spawn_sizes[selected])
        self.visibility.place(self, ids, poses, rng)
        return selected, poses, heights

    def _reset_idx(self, env_ids):
        if not hasattr(self, "pool"):
            DirectRLEnv._reset_idx(self, env_ids)
            return
        if env_ids is None:
            env_ids = self.rows
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if self.approach is not None:
            self.approach.reset(env_ids)
        finished = env_ids[self.episode_length_buf[env_ids] > 0]
        if hasattr(self, "table_done"):
            finished = finished[self.table_done[finished]]
        if self.visibility is not None and len(finished):
            from grasping.visibility_control import VISIBLE
            stages = (self.first_lift.had_bilateral, self.was_grasped) if self.first_lift is not None else ()
            self.visibility.finish(finished, self.success, stages)
            finished = finished[self.visibility.mode[finished] == VISIBLE]
        if len(finished):
            results = self.success[finished].tolist()
            self.completed.extend(results)
            self.total_episodes += len(results)
            self.episodes_since_promotion += len(results)
            self.total_successes += sum(results)
            self.extras.setdefault("log", {}).update({"Episode/success_rate": self.success[finished].float().mean(),
                                                     "Episode/return": self.episode_return[finished].mean()})
            if not hasattr(self, "table_done"):
                for i, passed in zip(finished.tolist(), results):
                    self.shape_completed[self.items[int(self.target[i])]["family"]].append(passed)
        DirectRLEnv._reset_idx(self, env_ids)
        for threshold, maximum in self.settings["count_curriculum_policy_steps"]:
            if maximum <= self.count_max:
                continue
            enough_data = self.episodes_since_promotion >= self.settings["promotion_min_episodes"]
            rate = sum(self.completed) / max(1, len(self.completed))
            if self.common_step_counter >= threshold and enough_data and rate >= self.settings["promotion_success_rate"]:
                self.count_max = maximum
                self.episodes_since_promotion = 0
                self.completed.clear()
            break
        q, variation = self.reset_robot(env_ids)
        camera_layout = self._camera_object_layout(env_ids) if self.visibility is not None else None
        if camera_layout is not None:
            from grasping.visibility_control import EMPTY
            empty = (self.visibility.mode[env_ids] == EMPTY).tolist()
        poses = self.pool.data.default_body_pose.torch[env_ids].clone()
        poses[:, :, :3] += self.scene.env_origins[env_ids, None]
        self.active[env_ids] = False
        for row, eid in enumerate(env_ids.tolist()):
            sampler = self.samplers[eid]
            if camera_layout is not None:
                indices, xy_yaw, heights = camera_layout
                chosen = [] if empty[row] else [self.items[indices[row]]]
                layout = [(xy_yaw[row, :2], xy_yaw[row, 2])]
                self.target[eid] = indices[row]
            else:
                count = int(sampler.rng.integers(1, self.count_max + 1))
                if self.fixed_count is not None:
                    count = self.fixed_count
                chosen = sampler.sample(count)
                if self.fixed_ids is not None:
                    chosen = [self.items[self.id_index[self.fixed_ids[eid % len(self.fixed_ids)]]]]
                edge = self.spec.get("table_training", {})
                band = None
                if edge and sampler.rng.random() < edge["edge_table_probability"]:
                    band = edge["edge_band_fraction"]
                layout = sample_separated_layout(chosen, sampler.rng, self.settings["xy_min"],
                                                 self.settings["xy_max"], edge_band=band,
                                                 yaw_range=self.settings.get("object_yaw_limits_rad", (-np.pi, np.pi)))
            for item, (xy, angle) in zip(chosen, layout):
                index = self.id_index[item["id"]]
                if camera_layout is None and self.fixed_ids is not None and self.fixed_validation_layout:
                    xy = np.array([-.10, .08]); angle = 0.
                height = float(heights[row]) if camera_layout is not None else .7602 + item["size_m"][2] / 2
                local = [*xy, height]
                poses[row, index, :3] = torch.tensor(local, device=self.device) + self.scene.env_origins[eid]
                poses[row, index, 3:7] = torch.tensor([0., 0., np.sin(angle/2), np.cos(angle/2)], device=self.device)
                self.initial_z[eid, index] = height - (.001 if camera_layout is not None else .0002)
                self.active[eid, index] = True
            self.records[eid] = {"env": eid, "episode": sampler.episode, "count": len(chosen),
                                 "ids": [x["id"] for x in chosen], "objects": []}
            if self.transfer is not None:
                self.records[eid]["variation"] = variation[row]
            active_set = {self.id_index[x["id"]] for x in chosen}
            if camera_layout is None:
                for i in range(len(self.items)):
                    prim = self.scene.stage.GetPrimAtPath(f"/World/envs/env_{eid}/Objects/Obj_{i:02d}")
                    UsdGeom.Imageable(prim).GetVisibilityAttr().Set("inherited" if i in active_set else "invisible")
            # For the camera-gated task the other actors are physically parked
            # 10 m above the table with gravity disabled. Swapping USD visibility
            # as well can leave stale semantic masks on the Fabric render path.
            for i in sorted(active_set):
                item = self.items[i]
                prim = self.scene.stage.GetPrimAtPath(f"/World/envs/env_{eid}/Objects/Obj_{i:02d}")
                appearance = set_object_appearance(prim, sampler.rng, self.settings["appearance"])
                self.records[eid]["objects"].append({"id": item["id"], "appearance": appearance,
                    "pose_local": (poses[row, i] - torch.cat((self.scene.env_origins[eid],
                                          torch.zeros(4, device=self.device)))).tolist()})
                if self.transfer is not None:
                    self.records[eid]["objects"][-1]["physics"] = self.transfer.object_physics[eid][item["id"]]
        self.pool.write_body_pose_to_sim_index(body_poses=poses, env_ids=env_ids)
        self.pool.write_body_velocity_to_sim_index(body_velocities=torch.zeros(len(env_ids), len(self.items), 6,
                                                                              device=self.device), env_ids=env_ids)
        self.gravity_enabled[env_ids] = self.active[env_ids]
        flags = self.pool.root_view.get_disable_gravities()
        wp.to_torch(flags).reshape(len(self.items), self.num_envs).copy_((~self.gravity_enabled).T.to(torch.uint8).cpu())
        view_ids = wp.array(np.arange(self.num_envs * len(self.items)), dtype=wp.uint32, device="cpu")
        self.pool.root_view.set_disable_gravities(flags, view_ids)
        self.pool.root_view.wake_up(view_ids)
        self.actions[env_ids] = 0; self.previous_actions[env_ids] = 0
        self.yaw[env_ids] = 0; self.opening[env_ids] = .044
        self.success[env_ids] = False; self.unsafe[env_ids] = False; self.lost[env_ids] = False
        self.was_grasped[env_ids] = False; self.hold_valid[env_ids] = False
        if self.first_lift is not None:
            self.first_lift.reset(env_ids)
        self.hold_relative[env_ids] = 0; self.samples[env_ids] = 0
        self.episode_return[env_ids] = 0; self.history_new[env_ids] = True
        if self.visibility is not None:
            self.sim.forward()
            self.camera.reset(env_ids)
            self.visibility.reset(self, env_ids, q)
        self.select_target()
