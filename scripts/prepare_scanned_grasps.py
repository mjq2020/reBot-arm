"""Convert selected Google Scanned Objects (Kubric GSO) to textured grasp candidates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
from urllib.parse import quote

import numpy as np
from PIL import Image
import requests
import trimesh
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from grasping.scanned_grasps import scan_candidate

SOURCE = "https://storage.googleapis.com/kubric-public/assets/GSO/"


def mesh_prim(stage, path, mesh):
    geom = UsdGeom.Mesh.Define(stage, path)
    geom.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(mesh.vertices, dtype=np.float32)))
    geom.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(mesh.faces), 3, np.int32)))
    geom.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(mesh.faces.astype(np.int32).ravel()))
    geom.CreateSubdivisionSchemeAttr("none")
    return geom


def textured(stage, visual, coords, name):
    mat = UsdShade.Material.Define(stage, "/Object/Material")

    def shader(name, kind):
        s = UsdShade.Shader.Define(stage, "/Object/Material/" + name)
        s.CreateIdAttr(kind)
        return s

    types = Sdf.ValueTypeNames
    surf = shader("Surface", "UsdPreviewSurface")
    tex = shader("Texture", "UsdUVTexture")
    uv = shader("UV", "UsdPrimvarReader_float2")
    uv.CreateInput("varname", types.Token).Set("st")
    tex.CreateInput("file", types.Asset).Set(name)
    tex.CreateInput("sourceColorSpace", types.Token).Set("sRGB")
    tex.CreateInput("st", types.Float2).ConnectToSource(uv.CreateOutput("result", types.Float2))
    surf.CreateInput("diffuseColor", types.Color3f).ConnectToSource(tex.CreateOutput("rgb", types.Float3))
    surf.CreateInput("roughness", types.Float).Set(0.65)
    mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput("surface", types.Token))
    pv = UsdGeom.PrimvarsAPI(visual).CreatePrimvar("st", types.TexCoord2fArray, UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(coords, np.float32)))
    UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(mat)


def fetch(asset, cache):
    path = cache / (asset + ".tar.gz")
    if not path.exists():
        url = SOURCE + quote(asset) + ".tar.gz"
        response = requests.get(url, timeout=90)
        response.raise_for_status()
        tmp = path.with_suffix(".partial")
        tmp.write_bytes(response.content)
        tmp.replace(path)
    return path


def convert(job, cache, out):
    family, name = job
    archive = fetch(name, cache)
    with tarfile.open(archive) as tar:
        metadata = json.load(tar.extractfile("data.json"))
        if metadata["id"] != name:
            raise ValueError(name)
        mesh = trimesh.load(
            tar.extractfile("visual_geometry.obj"),
            file_type="obj",
            force="mesh",
            process=False,
            skip_materials=True,
        )
        uv = mesh.visual.uv
        if uv is None or len(uv) != len(mesh.vertices):
            raise ValueError("Missing UV coordinates for " + name)
        # Kubric supplies decomposed convex collision components in the same frame.
        hulls = trimesh.load(
            tar.extractfile("collision_geometry.obj"), file_type="obj", force="mesh", process=True
        ).split(only_watertight=False)
        texture = tar.extractfile("texture.png").read()
    points = np.array(mesh.vertices)
    # Put the flattest stable face on the table. Keep annular products face up.
    hull = mesh.convex_hull
    poses, probs = hull.compute_stable_poses(n_samples=1, sigma=0, threshold=0.005)
    order = np.argsort(-probs)
    if not len(order):
        return name, None
    for index in order if family == "tape_roll" else order[:3]:
        pose = poses[index].copy()
        oriented = trimesh.transform_points(points, pose)
        xy = oriented[:, :2]
        eigen = np.linalg.eigh(np.cov(xy.T))[1][:, -1]
        yaw = trimesh.transformations.rotation_matrix(-np.arctan2(eigen[1], eigen[0]), [0, 0, 1])
        transform = yaw @ pose
        aligned = trimesh.transform_points(points, transform)
        span = np.ptp(aligned, axis=0)
        if family == "tape_roll" and (span[2] > 0.70 * min(span[:2]) or min(span[:2]) < 0.79 * max(span[:2])):
            continue
        scale = min(1.0, 0.11 / span.max(), 0.055 / min(span[:2]), 0.072 / span[2])
        transform[:3, :] *= scale
        transform[:3, 3] -= (aligned.max(0) + aligned.min(0)) * scale / 2
        triangles = trimesh.transform_points(points, transform)[mesh.faces]
        grip = scan_candidate(
            triangles, ring=family == "tape_roll", round_body=family in ("canister", "bottle")
        )
        if grip is not None:
            break
    else:
        return name, None
    mesh.apply_transform(transform)
    for part in hulls:
        part.apply_transform(transform)
    asset = "gso_" + name
    path = out / (asset + ".usdc")
    texname = asset + ".jpg"
    with Image.open(io.BytesIO(texture)) as im:
        im.thumbnail((768, 768))
        im.convert("RGB").save(out / texname, quality=92)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    root = UsdGeom.Xform.Define(stage, "/Object").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(0.045)
    vis = mesh_prim(stage, "/Object/Visual", mesh)
    textured(stage, vis, uv, texname)
    for i, part in enumerate(hulls):
        geo = mesh_prim(stage, f"/Object/Collision/Part{i}", part)
        geo.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(geo.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(geo.GetPrim()).CreateApproximationAttr("convexHull")
    stage.GetRootLayer().Save()
    return name, dict(
        id=asset,
        family=family,
        source="GSO",
        source_identity=name,
        source_url=SOURCE + quote(name) + ".tar.gz",
        license=metadata["license"],
        credit="Google Scanned Objects via Kubric",
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        usd=str(path.relative_to(ROOT)),
        size_m=mesh.extents.tolist(),
        scale=1.0,
        source_to_model_scale=scale,
        grasp_local=grip,
    )


def ring_variants(out):
    # Bevelled rings with independently varying bore, rim thickness and height.
    from pxr import Gf
    rng = np.random.default_rng(8821)
    entries=[]
    for i in range(12):
        inner=rng.uniform(.013,.020)
        outer=inner+rng.uniform(.012,.018)
        half=rng.uniform(.007,.017)
        bevel=rng.uniform(.0005,.0018)
        profile=[[inner+bevel,-half],[outer-bevel,-half],[outer,-half+bevel],
                 [outer,half-bevel],[outer-bevel,half],[inner+bevel,half],[inner,half-bevel],
                 [inner,-half+bevel],[inner+bevel,-half]]
        mesh=trimesh.creation.revolve(profile,sections=48)
        target=scan_candidate(mesh.triangles,ring=True)
        if target is None:
            raise ValueError(f"Invalid annular grasp {i}")
        name=f"annulus_{i:02d}"
        path=out/(name+".usdc")
        stage=Usd.Stage.CreateNew(str(path))
        UsdGeom.SetStageMetersPerUnit(stage,1.)
        UsdGeom.SetStageUpAxis(stage,"Z")
        root=UsdGeom.Xform.Define(stage,"/Object").GetPrim()
        stage.SetDefaultPrim(root)
        UsdPhysics.RigidBodyAPI.Apply(root)
        UsdPhysics.MassAPI.Apply(root).CreateMassAttr(.04)
        visual=mesh_prim(stage,"/Object/Visual",mesh)
        mat=UsdShade.Material.Define(stage,"/Object/Material")
        surface=UsdShade.Shader.Define(stage,"/Object/Material/Surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        surface.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.5,.45,.12))
        mat.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput("surface",Sdf.ValueTypeNames.Token))
        UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(mat)
        for sector in range(16):
            angles=np.arange(sector*3,sector*3+4)*np.pi/24
            vertices=[[radius*np.cos(t),radius*np.sin(t),z] for t in angles for radius,z in profile]
            collider=mesh_prim(stage,f"/Object/Collision/Part{sector}",trimesh.convex.convex_hull(vertices))
            collider.CreateVisibilityAttr("invisible")
            UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(collider.GetPrim()).CreateApproximationAttr("convexHull")
        stage.GetRootLayer().Save()
        entries.append(dict(id=name,family="tape_roll",source="procedural",source_identity=name,
                            usd=str(path.relative_to(ROOT)),size_m=mesh.extents.tolist(),scale=1.,
                            split="holdout" if i>=10 else "train",grasp_local=target))
    return entries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/rebot-grasp-gso")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    base = ROOT / "assets/grasp_objects"
    out = base / "scanned"
    args.cache.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True)
    families = json.loads((base / "gso_candidates.json").read_text())
    jobs = [(key, name) for key, names in families.items() for name in names]
    assert len(set(name for _, name in jobs)) == len(jobs)
    entries = []
    rejected = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, item in pool.map(partial(convert, cache=args.cache, out=out), jobs):
            if item is None:
                rejected.append(name)
            else:
                entries.append(item)
    # Stable protocol separates unseen meshes and entirely unseen household families.
    held = ["mouse", "miniature_furniture"]
    for family in families:
        members = sorted([r for r in entries if r["family"] == family], key=lambda s: s["archive_sha256"])
        for i, item in enumerate(members):
            item["split"] = "holdout" if family in held or (len(members) > 1 and i == 0) else "train"
    for item in entries:
        if item["family"]=="tape_roll":
            item["split"]="holdout"
    entries.extend(ring_variants(out))
    manifest = dict(
        provider="Google Scanned Objects (Kubric)", heldout_families=held, objects=entries, rejected=rejected
    )
    dest = base / "s3_scans.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(dest)
    print(f"Prepared {len(entries)} meshes; {len(rejected)} scans excluded", flush=True)


if __name__ == "__main__":
    main()
