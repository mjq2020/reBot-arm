"""Prepare local textured household objects with separate convex collision pieces.

Run with .venv-sim62/bin/python. Raw assets are NVIDIA's YCB USDs, with original
texture files retained under assets/ycb. This script does not launch Kit.
"""
import json
import os
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

ROOT = Path(__file__).resolve().parents[1]
YCB = ROOT / "assets/ycb/Axis_Aligned"
OUT = ROOT / "assets/grasp_objects"
OUT.mkdir(parents=True, exist_ok=True)
catalog = {}
for name, source_name, angle, sections, axis, mass in [
    ("banana", "011_banana", np.pi / 2, 14, 0, .07),
    ("bottle", "006_mustard_bottle", 0., 10, 1, .08),
    ("can", "005_tomato_soup_can", np.pi / 2, 4, 2, .045),
    ("carton", "009_gelatin_box", 0., 2, 0, .025),
    ("marker", "040_large_marker", 0., 8, 1, .015),
    ("cracker_box", "003_cracker_box", 0., 2, 1, .025),
    ("sugar_box", "004_sugar_box", 0., 2, 1, .03),
    ("tuna_can", "007_tuna_fish_can", np.pi / 2, 3, 2, .04),
    ("pudding_box", "008_pudding_box", 0., 2, 0, .025),
    ("meat_can", "010_potted_meat_can", 0., 3, 0, .04),
    ("cleanser", "021_bleach_cleanser", 0., 10, 1, .06),
    ("wood_block", "036_wood_block", 0., 2, 1, .035),
]:
    source = Usd.Stage.Open(str(YCB / (source_name + ".usd")))
    original = next(p for p in source.Traverse() if p.IsA(UsdGeom.Mesh))
    mesh = UsdGeom.Mesh(original)
    transform = np.array(UsdGeom.Xformable(original).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    points = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
    points = (np.c_[points, np.ones(len(points))] @ transform)[:, :3]
    rotation = trimesh.transformations.rotation_matrix(angle, [1, 0, 0])[:3, :3]
    points = points @ rotation.T
    center = (points.min(0) + points.max(0)) / 2
    points -= center
    counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
    indices = np.array(mesh.GetFaceVertexIndicesAttr().Get())
    assert np.all(counts == 3)
    shape = trimesh.Trimesh(points, indices.reshape(-1, 3), process=False)
    path = OUT / (name + ".usda")
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, "/Object").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(mass)
    root.AddAppliedSchema("PhysxRigidBodyAPI")
    root.CreateAttribute("physxRigidBody:linearDamping", Sdf.ValueTypeNames.Float).Set(.1)
    root.CreateAttribute("physxRigidBody:angularDamping", Sdf.ValueTypeNames.Float).Set(1.)
    Sdf.CopySpec(source.GetRootLayer(), original.GetPath(), stage.GetRootLayer(), "/Object/Visual")
    visual = UsdGeom.Mesh.Get(stage, "/Object/Visual")
    visual.ClearXformOpOrder()
    visual.CreatePointsAttr(points.tolist())
    visual.CreateExtentAttr([points.min(0).tolist(), points.max(0).tolist()])
    # Let USD recompute smooth normals in the new local frame.
    visual.GetPrim().RemoveProperty("normals")
    visual.CreateSubdivisionSchemeAttr("none")
    mat = UsdShade.Material.Define(stage, "/Object/Material")
    surface = UsdShade.Shader.Define(stage, "/Object/Material/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.65)
    tex = UsdShade.Shader.Define(stage, "/Object/Material/Texture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(os.path.relpath(YCB / "Materials/Textures" / (source_name + "_COLOR.png"), OUT))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    uv = UsdShade.Shader.Define(stage, "/Object/Material/UV")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    surface.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    visual.GetPrim().RemoveProperty("material:binding")
    UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(mat)
    physics_material = UsdShade.Material.Define(stage, "/Object/ContactMaterial")
    props = UsdPhysics.MaterialAPI.Apply(physics_material.GetPrim())
    props.CreateStaticFrictionAttr(.9)
    props.CreateDynamicFrictionAttr(.75)
    props.CreateRestitutionAttr(0.)
    bounds = np.linspace(points[:, axis].min(), points[:, axis].max(), sections + 1)
    normal = np.eye(3)[axis]
    hull_sizes = []
    for i in range(sections):
        piece = shape.slice_plane(normal * bounds[i], normal)
        piece = piece.slice_plane(normal * bounds[i + 1], -normal)
        hull = piece.convex_hull
        collider = UsdGeom.Mesh.Define(stage, f"/Object/Collision/Part{i:02d}")
        collider.CreatePointsAttr(hull.vertices.tolist())
        collider.CreateFaceVertexCountsAttr([3] * len(hull.faces))
        collider.CreateFaceVertexIndicesAttr(hull.faces.flatten().tolist())
        collider.CreateSubdivisionSchemeAttr("none")
        collider.CreateVisibilityAttr("invisible")
        prim = collider.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        prim.AddAppliedSchema("PhysxCollisionAPI")
        prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(.0005)
        prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(physics_material, materialPurpose="physics")
        hull_sizes.append(len(hull.vertices))
    stage.GetRootLayer().Save()
    catalog[name] = {"usd": str(path.relative_to(ROOT)), "source_asset": source_name,
                     "source_url": "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Props/YCB/Axis_Aligned/" + source_name + ".usd",
                     "bounds_m": [points.min(0).tolist(), points.max(0).tolist()],
                     "size_m": np.ptp(points, axis=0).tolist(), "mass_kg": mass,
                     "collision": "sliced convex pieces; approximate; physical grasp validation pending",
                     "hulls": sections, "vertices_per_hull": hull_sizes}
(OUT / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n")
print(json.dumps(catalog, indent=2))
