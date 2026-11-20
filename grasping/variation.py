"""C2 geometry, appearance and contact corrections; C1 remains reproducible."""

import colorsys
from pathlib import Path

import numpy as np
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade, Sdf

ROOT = Path(__file__).resolve().parents[1]


def repair_finger_collisions(stage, robot):
    """Replace the whole-finger hull, which bridges the empty gripping region.

    The supplied MuJoCo assets already split the black finger into three convex
    pieces. Keep carriage, stop and rack collisions, using their visual meshes
    separately so the crossed racks cannot enlarge the gripping surface.
    """
    import trimesh
    base = ROOT / "third-party/reBot-DevArm/Rebot_Arm_description/DM/meshes"
    fingers = [p for p in Usd.PrimRange(robot)
               if p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetName().startswith("finger_")]
    for finger in fingers:
        side = "left" if "left" in finger.GetName() else "right"
        stage.RemovePrim(finger.GetPath().AppendChild(f"{side}_finger"))
        parts = [(part, base / f"mujoco_collision/{side}_finger_{part}.stl")
                 for part in ("front", "mid", "rear")]
        parts += [(part, base / folder / f"colored_{side}_finger_{name}.stl")
                  for part, folder, name in [("carriage", "shared", "carriage_grey"),
                                             ("stop", "shared", "travel_stop_yellow"),
                                             ("rack", "visual", "rack_metal")]]
        for name, path in parts:
            data = trimesh.load(path, force="mesh")
            mesh = UsdGeom.Mesh.Define(stage, finger.GetPath().AppendChild("contact_" + name))
            mesh.CreatePointsAttr(data.vertices.tolist())
            mesh.CreateFaceVertexCountsAttr([3] * len(data.faces))
            mesh.CreateFaceVertexIndicesAttr(data.faces.flatten().tolist())
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreateVisibilityAttr("invisible")
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
            contact = PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim())
            contact.CreateContactOffsetAttr(.0005)
            contact.CreateRestOffsetAttr(0.)
    # The original USD uses instance proxies. Deinstance collider containers so
    # the offset overrides below reach the actual shapes (a plain PrimRange
    # silently skips instance children).
    for prim in list(Usd.PrimRange(robot)):
        if prim.IsInstance() and any(p.HasAPI(UsdPhysics.CollisionAPI)
                                     for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())):
            prim.SetInstanceable(False)


def make_object_spawner(spec, num_envs, seed):
    import isaaclab.sim as sim
    from isaaclab_physx.sim.schemas import PhysxCollisionCfg, PhysxRigidBodyCfg
    rng = np.random.default_rng(seed)
    kinds = spec["randomization"]["shapes"]
    order = [kinds[i % len(kinds)] for i in range(num_envs)]
    rng.shuffle(order)
    variants = []
    for kind in order:
        # Every horizontal bounding-box diagonal fits within the conservative
        # 70 mm admission limit, below the commanded 80 mm finger opening.
        width = float(rng.uniform(.024, .038))
        common = dict(
            rigid_props=[sim.UsdPhysicsRigidBodyCfg(),
                         PhysxRigidBodyCfg(linear_damping=.1, angular_damping=1.)],
            collision_props=[sim.UsdPhysicsCollisionCfg(),
                             PhysxCollisionCfg(contact_offset=.0005, rest_offset=0.)],
            mass_props=sim.MassCfg(mass=float(rng.uniform(.025, .055))),
            physics_material=sim.RigidBodyMaterialCfg(static_friction=.9, dynamic_friction=.75, restitution=0.),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=tuple(rng.uniform(.1, .9, 3)), roughness=.65),
            activate_contact_sensors=True,
        )
        if kind == "cube":
            variant = sim.CuboidCfg(size=(width, width, width), **common)
        elif kind == "cuboid":
            variant = sim.CuboidCfg(size=(width, float(rng.uniform(.024, .040)),
                                         float(rng.uniform(.024, .038))), **common)
        elif kind == "cylinder":
            variant = sim.CylinderCfg(radius=width / 2, height=float(rng.uniform(.026, .040)), **common)
        elif kind == "sphere":
            variant = sim.SphereCfg(radius=width / 2, **common)
        elif kind == "capsule":
            variant = sim.CapsuleCfg(radius=width / 2, height=float(rng.uniform(.008, .018)), axis="X", **common)
        else:
            raise ValueError(f"Unsupported graspable shape: {kind}")
        variants.append(variant)
    return sim.MultiAssetSpawnerCfg(assets_cfg=variants, random_choice=False, activate_contact_sensors=True)


class ObjectVariation:
    """Read the actual cloned geometry; randomize independent color per reset.

    Shape/size are sampled across environments at scene creation. They remain
    fixed within each environment to avoid recooking live PhysX bodies. Pose
    and color are resampled each episode. No shape information enters actor obs.
    """
    def __init__(self, env):
        import torch
        self.env = env
        self.rng = np.random.default_rng(env.cfg.seed + 1907)
        self.records, self.colors, self.materials = [], [], []
        for path in env.scene.env_prim_paths:
            obj = env.scene.stage.GetPrimAtPath(path + "/Object")
            for prim in list(Usd.PrimRange(obj)):
                if prim.IsInstance():
                    prim.SetInstanceable(False)
            geom = next(p for p in Usd.PrimRange(obj) if p.IsA(UsdGeom.Gprim))
            kind = geom.GetTypeName().lower()
            half = [0., 0., 0.]
            radius, axial = 0., 0.
            axis = 2
            if kind == "cube":
                scale = Gf.Transform(UsdGeom.Xformable(geom).GetLocalTransformation()).GetScale()
                half = [float(geom.GetAttribute("size").Get()) * abs(s) / 2 for s in scale]
                # Cuboid scale may live on the parent geometry Xform.
                parent_scale = Gf.Transform(UsdGeom.Xformable(geom.GetParent()).GetLocalTransformation()).GetScale()
                half = [a * abs(b) for a, b in zip(half, parent_scale)]
                label = "cube" if max(half) - min(half) < 1e-6 else "cuboid"
                half_z = half[2]
            elif kind in ("sphere", "cylinder", "capsule"):
                label = kind
                radius = float(geom.GetAttribute("radius").Get())
                if kind != "sphere":
                    axial = float(geom.GetAttribute("height").Get()) / 2
                    axis = "XYZ".index(geom.GetAttribute("axis").Get().upper())
                half_z = radius if kind == "sphere" or axis != 2 else axial + (radius if kind == "capsule" else 0)
            else:
                raise RuntimeError(f"Unexpected object geometry: {geom.GetPath()} {kind}")
            self.records.append(dict(env=path, shape=label, half_extents=half,
                                     radius=radius, half_axial=axial, axis=axis, initial_half_z=half_z))
            # A private material prevents one reset from recoloring other clones.
            mat = UsdShade.Material.Define(env.scene.stage, path + "/Object/EpisodeMaterial")
            shader = UsdShade.Shader.Define(env.scene.stage, mat.GetPath().AppendChild("Shader"))
            shader.CreateIdAttr("UsdPreviewSurface")
            color = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
            color.Set(Gf.Vec3f(.5, .5, .5))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.65)
            shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(geom).Bind(mat)
            self.colors.append(color)
            self.materials.append(shader)
        def tensor(key, dtype=torch.float32):
            return torch.tensor([r[key] for r in self.records], device=env.device, dtype=dtype)
        self.half_extents = tensor("half_extents")
        self.radius = tensor("radius")
        self.half_axial = tensor("half_axial")
        self.axis = tensor("axis", torch.long)
        self.initial_half_z = tensor("initial_half_z")
        self.kind = torch.tensor([{"cube": 0, "cuboid": 0, "cylinder": 1, "sphere": 2, "capsule": 3}[r["shape"]]
                                  for r in self.records], device=env.device)

    def randomize_colors(self, env_ids):
        for i in env_ids.cpu().tolist():
            # Include low-saturation, bright and dark objects independently of shape.
            rgb = colorsys.hsv_to_rgb(float(self.rng.random()), float(self.rng.uniform(0., .95)),
                                     float(self.rng.uniform(.12, .95)))
            self.colors[i].Set(Gf.Vec3f(*rgb))
            self.records[i]["last_rgb"] = rgb

    def half_height(self, rotated_basis):
        import torch
        z = rotated_basis[:, :, 2]
        axis_z = z.gather(1, self.axis[:, None]).squeeze(1).abs().clamp(0, 1)
        box = (z.abs() * self.half_extents).sum(-1)
        cylinder = self.half_axial * axis_z + self.radius * (1 - axis_z.square()).clamp(min=0).sqrt()
        capsule = self.half_axial * axis_z + self.radius
        return torch.where(self.kind == 0, box, torch.where(self.kind == 1, cylinder,
                           torch.where(self.kind == 2, self.radius, capsule)))
