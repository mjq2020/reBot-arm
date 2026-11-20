"""Build a reproducible 72-geometry candidate library, not color duplicates.

The 12 source YCB meshes must first be prepared with prepare_grasp_objects.py.
Procedural concavities use separate convex components for visual/contact parity.
"""
import json
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/grasp_objects/procedural"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261118)
catalog = json.loads((ROOT / "assets/grasp_objects/catalog.json").read_text())
scales = dict(banana=.8, bottle=.62, can=.5, carton=.55, marker=.8,
              cracker_box=.32, sugar_box=.4, tuna_can=.5, pudding_box=.5,
              meat_can=.45, cleanser=.45, wood_block=.3)
families = dict(banana="fruit", bottle="bottle", can="can", carton="carton", marker="pen",
                cracker_box="carton", sugar_box="carton", tuna_can="can", pudding_box="carton",
                meat_can="can", cleanser="bottle", wood_block="wood")
entries = []
for name, scale in scales.items():
    c = catalog[name]
    entries.append(dict(id=name, name=name, kind=name, usd=c["usd"], scale=scale,
                        size_m=(np.array(c["size_m"]) * scale).tolist(), mass_kg=c["mass_kg"],
                        family=families[name], source="YCB", source_identity=c["source_asset"],
                        split="holdout" if name in ("cracker_box", "meat_can") else "train",
                        validation="candidate_geometry_only_grasp_pending"))


def box(size, center=(0, 0, 0)):
    m = trimesh.creation.box(size)
    m.apply_translation(center)
    return m


def sphere(radius, center=(0, 0, 0)):
    m = trimesh.creation.icosphere(subdivisions=2, radius=radius)
    m.apply_translation(center)
    return m


def parts_for(family):
    a, b, c = rng.uniform(.025, .052, 3)
    if family == "cuboid":
        return [box([a, b, c])]
    if family == "ellipsoid":
        m = sphere(1.); m.apply_scale([a / 2, b / 2, c / 2]); return [m]
    if family in ("cylinder", "hex_prism"):
        return [trimesh.creation.cylinder(radius=a / 2, height=c,
                                          sections=24 if family == "cylinder" else 6)]
    if family == "capsule":
        r = rng.uniform(.010, .017); length = rng.uniform(.025, .05)
        return [trimesh.util.concatenate([sphere(r, [-length / 2, 0, 0]),
                                           sphere(r, [length / 2, 0, 0])]).convex_hull]
    if family == "rounded_box":
        r = .004
        points = np.concatenate([sphere(r).vertices + np.array([x, y, z])
                                  for x in (-a/2+r, a/2-r) for y in (-b/2+r, b/2-r)
                                  for z in (-c/2+r, c/2-r)])
        return [trimesh.convex.convex_hull(points)]
    if family == "l_block":
        w = rng.uniform(.012, .019)
        return [box([a, w, c * .6], [a/2-w/2, 0, 0]),
                box([w, b, c * .6], [0, b/2-w/2, 0])]
    if family == "t_block":
        w = rng.uniform(.012, .019)
        return [box([a, w, c * .6], [0, b/2, 0]), box([w, b, c * .6])]
    if family == "dumbbell":
        r = rng.uniform(.012, .018); length = rng.uniform(.035, .06)
        stem = trimesh.creation.cylinder(radius=r*.55, height=length, sections=16)
        stem.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2, [0, 1, 0]))
        return [stem, sphere(r, [-length/2, 0, 0]), sphere(r, [length/2, 0, 0])]
    if family == "curved_bar":
        radius = rng.uniform(.035, .055); tube = rng.uniform(.008, .012)
        angle = np.linspace(-1.1, 1.1, 9)
        theta = np.linspace(0, 2*np.pi, 12, endpoint=False)
        rings = []
        for t in angle:
            radial = np.array([np.cos(t), np.sin(t), 0.])
            center = radius * radial
            rings.append(center + tube*(np.cos(theta)[:, None]*radial + np.sin(theta)[:, None]*[0, 0, 1]))
        return [trimesh.convex.convex_hull(np.concatenate([rings[i], rings[i+1]])) for i in range(8)]
    raise ValueError(family)


def save_geometry(name, parts):
    vertices = np.concatenate([p.vertices for p in parts])
    center = (vertices.min(0) + vertices.max(0)) / 2
    for p in parts:
        p.apply_translation(-center)
    path = OUT / (name + ".usda")
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/Object").GetPrim(); stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1.); UsdGeom.SetStageUpAxis(stage, "Z")
    UsdPhysics.RigidBodyAPI.Apply(root)
    mass = float(rng.uniform(.02, .07))
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(mass)
    material = UsdShade.Material.Define(stage, "/Object/Material")
    shader = UsdShade.Shader.Define(stage, "/Object/Material/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.5, .65, .3))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.65)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    contact = UsdShade.Material.Define(stage, "/Object/ContactMaterial")
    physics = UsdPhysics.MaterialAPI.Apply(contact.GetPrim())
    physics.CreateStaticFrictionAttr(.9); physics.CreateDynamicFrictionAttr(.75); physics.CreateRestitutionAttr(0.)
    for i, part in enumerate(parts):
        m = UsdGeom.Mesh.Define(stage, f"/Object/Part{i:02d}")
        m.CreatePointsAttr(part.vertices.tolist()); m.CreateFaceVertexCountsAttr([3] * len(part.faces))
        m.CreateFaceVertexIndicesAttr(part.faces.flatten().tolist()); m.CreateSubdivisionSchemeAttr("none")
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(material)
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(contact, materialPurpose="physics")
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
        m.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
        m.GetPrim().CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(.0005)
        m.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.)
    stage.GetRootLayer().Save()
    return str(path.relative_to(ROOT)), np.ptp(vertices, axis=0).tolist(), mass


for family in ("cuboid", "ellipsoid", "cylinder", "hex_prism", "capsule", "rounded_box",
               "l_block", "t_block", "dumbbell", "curved_bar"):
    for i in range(6):
        name = f"proc_{family}_{i:02d}"
        path, size, mass = save_geometry(name, parts_for(family))
        entries.append(dict(id=name, name=name, kind=name, usd=path, scale=1., size_m=size, mass_kg=mass,
                            family=family, source="procedural", source_identity=name,
                            split="holdout" if i == 5 else "train",
                            validation="candidate_geometry_only_grasp_pending"))
manifest = dict(version=1, seed=20261118, geometry_count=len(entries), household_count=len(scales),
                procedural_count=len(entries)-len(scales),
                counting_rule="distinct meshes; colors, lighting and episode copies do not count as additional objects",
                split_note="YCB source identities are disjoint; procedural holdouts are new dimensions within known families",
                objects=entries)
(ROOT / "assets/grasp_objects/library.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({k:v for k,v in manifest.items() if k != "objects"}, indent=2))
