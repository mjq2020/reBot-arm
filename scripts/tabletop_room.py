"""Interactive B601-DM tabletop scene for Isaac Sim 6.2 and WebRTC.

This is a physics scene, not a trained grasping policy. The source robot is
preserved; the generated URDF adds provisional inertias for its two fingers.
"""

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--outdir", required=True)
parser.add_argument("--server-ip", default=os.environ.get("PUBLIC_IP", "127.0.0.1"))
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--no-stream", action="store_true")
parser.add_argument("--validate-only", action="store_true")
parser.add_argument("--test-camera-motion", action="store_true")
args = parser.parse_args()
sys.argv = [sys.argv[0]]
OUT = Path(args.outdir).resolve()
OUT.mkdir(parents=True, exist_ok=True)
ASSETS = ROOT / "assets/tabletop_room"
ASSETS.mkdir(parents=True, exist_ok=True)
stopping = False


def stop(*_):
    global stopping
    stopping = True


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)


def report(event, **data):
    print("TABLETOP " + json.dumps({"event": event, **data}), flush=True)


from isaacsim import SimulationApp

extra = [
    "--/app/settings/persistent=false",
    "--/log/file=" + str(OUT / "kit.log"),
    "--/physics/updateToUsd=true",
    "--/physics/updateVelocitiesToUsd=true",
    "--/physics/suppressReadback=false",
    "--/app/useFabricSceneDelegate=false",
    "--/rtx/hydra/readTransformsFromFabricInRenderDelegate=false",
    "--/renderer/multiGpu/enabled=false",
    "--enable", "isaacsim.asset.importer.urdf",
]
if not args.no_stream:
    extra += [
        "--enable", "omni.kit.livestream.app",
        "--enable", "omni.kit.window.extensions",
        "--enable", "omni.rtx.window.settings",
        "--enable", "omni.kit.renderer.capture",
        "--/exts/omni.kit.livestream.app/primaryStream/publicIp=" + args.server_ip,
        "--/exts/omni.kit.livestream.app/primaryStream/signalPort=49100",
        "--/exts/omni.kit.livestream.app/primaryStream/streamPort=47998",
        "--/exts/omni.kit.livestream.app/primaryStream/streamType=webrtc",
        "--/exts/omni.kit.livestream.app/primaryStream/allowDynamicResize=true",
    ]
app = SimulationApp(
    {"headless": True, "hide_ui": args.no_stream,
     "active_gpu": 0, "physics_gpu": 0,
     "multi_gpu": False, "max_gpu_count": 1, "limit_cpu_threads": 16,
     "width": 1600, "height": 900, "window_width": 1600, "window_height": 900,
     "renderer": "RealTimePathTracing", "enable_crashreporter": False,
     "extra_args": extra},
    experience=str(ROOT / "IsaacLab/apps/isaaclab.python.rendering.kit"),
)
exit_code = 0
try:
    import numpy as np
    import omni.usd
    import omni.timeline
    import omni.physx
    import omni.physics.tensors as tensors
    import omni.kit.viewport.utility as viewport_utils
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, UsdUtils, PhysxSchema
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

    # Work on a generated copy, leaving both third-party repositories untouched.
    source = ROOT / "third-party/reBot-DevArm/Rebot_Arm_description/DM/urdf/ReBot_Arm_DM.urdf"
    tree = ET.parse(source)
    for mesh in tree.findall(".//mesh"):
        mesh.set("filename", os.path.relpath((source.parent / mesh.get("filename")).resolve(), ASSETS))
    for link in tree.findall("link"):
        if link.find("inertial") is None:
            inertial = ET.SubElement(link, "inertial")
            ET.SubElement(inertial, "origin", xyz="-0.055 0 0", rpy="0 0 0")
            ET.SubElement(inertial, "mass", value="0.05")
            ET.SubElement(inertial, "inertia", ixx="0.000015", iyy="0.000070",
                          izz="0.000070", ixy="0", ixz="0", iyz="0")
    prepared = ASSETS / "B601_DM.urdf"
    tree.write(prepared, encoding="utf-8", xml_declaration=True)
    cache_path = ASSETS / "robot_path.txt"
    if cache_path.exists() and (ASSETS / cache_path.read_text().strip()).is_file():
        robot_usd = ASSETS / cache_path.read_text().strip()
    else:
        report("importing_robot", source=str(source))
        robot_usd = URDFImporter(URDFImporterConfig(
            urdf_path=str(prepared), usd_path=str(ASSETS / "robot"),
            fix_base=True, merge_fixed_joints=False, merge_mesh=False,
            allow_self_collision=False, collision_type="Convex Hull",
            joint_drive_type="force", joint_target_type="position",
            override_joint_stiffness=300.0, override_joint_damping=20.0,
            run_multi_physics_conversion=False,
        )).import_urdf()
        if not robot_usd or not Path(robot_usd).exists():
            raise RuntimeError("URDF importer did not produce a robot USD")
        cache_path.write_text(os.path.relpath(robot_usd, ASSETS) + "\n")
    report("robot_imported", usd=str(robot_usd))

    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    stage.SetTimeCodesPerSecond(60)

    def material(name, color, roughness=0.6, metallic=0.0, wood=False):
        mat = UsdShade.Material.Define(stage, "/World/Materials/" + name)
        sh = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Surface"))
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        sh.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        if wood:
            reader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("UV"))
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
            for kind, target, output in [("diff", "diffuseColor", "rgb"), ("rough", "roughness", "r")]:
                texture = ROOT / f"assets/materials/wood_table_worn/wood_table_worn_{kind}_1k.jpg"
                if not texture.exists():
                    raise FileNotFoundError(texture)
                tex = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild(kind))
                tex.CreateIdAttr("UsdUVTexture")
                tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(texture))
                tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB" if kind == "diff" else "raw")
                tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
                tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
                tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
                tex.CreateOutput(output, Sdf.ValueTypeNames.Float3 if output == "rgb" else Sdf.ValueTypeNames.Float)
                sh.GetInput(target).ConnectToSource(tex.ConnectableAPI(), output)
        return mat

    oak = material("Wood", (.45, .28, .13), wood=True)
    table_wood = material("HoneyWood", (.53, .40, .19), wood=True)
    # Warm, light wood: remap the existing grain in linear color space.
    table_color = UsdShade.Shader.Get(stage, table_wood.GetPath().AppendChild("diff"))
    table_color.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set((5.2, 12.0, 23.0, 1.0))
    table_color.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set((.08, .055, .02, 0.0))
    wall = material("WarmPlaster", (.73, .72, .67), .95)
    accent = material("SageWall", (.32, .42, .39), .92)
    floor = material("WarmFloor", (.42, .43, .40), .84)
    metal = material("DarkSteel", (.065, .075, .080), .34, .7)
    trim = material("WhitePaint", (.83, .83, .79), .55)
    ceramic = material("IvoryCeramic", (.82, .78, .65), .3)
    green = material("Leaves", (.095, .22, .075), .8)
    red = material("RedPlastic", (.64, .045, .025), .3)
    blue = material("BluePlastic", (.025, .22, .46), .35)
    yellow = material("Mustard", (.72, .43, .045), .4)
    teal = material("TealPlastic", (.035, .35, .28), .4)

    contact_mat = UsdShade.Material.Define(stage, "/World/Materials/Contact")
    contact = UsdPhysics.MaterialAPI.Apply(contact_mat.GetPrim())
    contact.CreateStaticFrictionAttr(.8)
    contact.CreateDynamicFrictionAttr(.65)
    contact.CreateRestitutionAttr(.05)

    def finish(geom, pos, mat, collision=True, mass=None):
        prim = geom.GetPrim()
        geom.AddTranslateOp().Set(Gf.Vec3d(*pos))
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
        if collision:
            UsdPhysics.CollisionAPI.Apply(prim)
            if prim.IsA(UsdGeom.Mesh):
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
            UsdShade.MaterialBindingAPI(prim).Bind(contact_mat, materialPurpose="physics")
        if mass is not None:
            UsdPhysics.RigidBodyAPI.Apply(prim)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateAngularDampingAttr(.15)
        return prim

    def box(path, pos, size, mat, collision=True, mass=None):
        x, y, z = np.array(size) / 2
        pts = [(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),
               (-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)]
        faces = [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr(pts)
        mesh.CreateFaceVertexCountsAttr([4]*6)
        mesh.CreateFaceVertexIndicesAttr([v for f in faces for v in f])
        mesh.CreateSubdivisionSchemeAttr("none")
        uv = []
        for fi, face in enumerate(faces):
            axes = (0,1) if fi < 2 else ((0,2) if fi in (2,4) else (1,2))
            uv.extend([(pts[v][axes[0]]/.6, pts[v][axes[1]]/.6) for v in face])
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                              UsdGeom.Tokens.faceVarying).Set(uv)
        return finish(mesh,pos,mat,collision,mass)

    def cylinder(path,pos,radius,height,mat,collision=True,mass=None):
        g = UsdGeom.Cylinder.Define(stage,path)
        g.CreateRadiusAttr(radius); g.CreateHeightAttr(height); g.CreateAxisAttr("Z")
        return finish(g,pos,mat,collision,mass)

    def sphere(path,pos,radius,mat,collision=True,mass=None):
        g = UsdGeom.Sphere.Define(stage,path); g.CreateRadiusAttr(radius)
        return finish(g,pos,mat,collision,mass)

    # Full-size room, with a window and a door frame; all dimensions are metres.
    box("/World/Room/Floor",(0,0,-.055),(4.8,4.2,.11),floor)
    box("/World/Room/BackWall",(0,1.85,1.4),(4.8,.12,2.8),accent)
    box("/World/Room/LeftWall",(-2.35,0,1.4),(.12,3.8,2.8),wall)
    box("/World/Room/RightWall",(2.35,0,1.4),(.12,3.8,2.8),wall)
    box("/World/Room/FrontWall",(0,-2.05,1.4),(4.8,.12,2.8),wall)
    box("/World/Room/Ceiling",(0,-.05,2.85),(4.8,4.0,.1),trim)
    box("/World/Room/Skirting",(0,1.77,.055),(4.6,.035,.11),trim)
    box("/World/Room/WindowFrame",(-.70,1.765,1.83),(1.45,.08,1.05),trim,False)
    window_mat = material("DaylightWindow",(.68,.82,.89),.15)
    window_surface = UsdShade.Shader.Get(stage,window_mat.GetPath().AppendChild("Surface"))
    window_surface.CreateInput("emissiveColor",Sdf.ValueTypeNames.Color3f).Set((.4,.55,.65))
    box("/World/Room/WindowGlass",(-.70,1.71,1.83),(1.32,.02,.92),window_mat,False)
    box("/World/Room/WindowMiddle",(-.70,1.69,1.83),(.04,.03,.94),trim,False)
    box("/World/Room/WindowSill",(-.70,1.64,1.29),(1.52,.27,.045),trim,False)
    box("/World/Room/DoorFrame",(1.45,1.765,1.05),(.88,.08,2.1),trim,False)
    box("/World/Room/Door",(1.45,1.71,1.03),(.78,.035,2.02),oak,False)
    box("/World/Room/DoorHandle",(1.16,1.66,1.02),(.11,.04,.025),metal,False)

    top = .76
    box("/World/Table/Top",(0,0,top-.0225),(1.2,.7,.045),table_wood)
    for i,(x,y) in enumerate([(-.52,-.27),(-.52,.27),(.52,-.27),(.52,.27)]):
        box(f"/World/Table/Leg{i}",(x,y,.3575),(.055,.055,.715),metal)
        box(f"/World/Table/Foot{i}",(x,y,.012),(.065,.065,.024),metal)
    for y in [-.27,.27]:
        box(f"/World/Table/Rail{'Front' if y<0 else 'Back'}",(0,y,.67),(1.08,.035,.06),metal)
    box("/World/Table/MountPlate",(-.43,.08,top+.006),(.19,.19,.012),metal)

    # Background furniture gives scale and varied indoor visual context.
    box("/World/Cabinet/Body",(-1.65,1.35,.43),(.72,.55,.86),trim)
    box("/World/Cabinet/Top",(-1.65,1.35,.88),(.76,.59,.04),oak)
    for i in range(3):
        z=.18+i*.25
        box(f"/World/Cabinet/Drawer{i}",(-1.65,1.067,z),(.65,.025,.22),wall)
        box(f"/World/Cabinet/Handle{i}",(-1.65,1.045,z+.025),(.18,.025,.012),metal,False)
    cylinder("/World/Plant/Pot",(-1.65,1.30,1.01),.095,.22,ceramic)
    cylinder("/World/Plant/Stem",(-1.65,1.30,1.22),.008,.28,green,False)
    for i in range(7):
        a=i*2.4
        leaf=sphere(f"/World/Plant/Leaf{i}",(-1.65+.08*np.cos(a),1.30+.08*np.sin(a),1.18+.022*i),1,green,False)
        UsdGeom.Xformable(leaf).AddScaleOp().Set(Gf.Vec3f(.08,.035,.055))

    robot = UsdGeom.Xform.Define(stage,"/World/Robot")
    robot.GetPrim().GetReferences().AddReference(str(robot_usd))
    robot.GetPrim().GetVariantSet("Physics").SetVariantSelection("physx")
    base_pos=(-.43,.08,top+.012)
    robot.AddTranslateOp().Set(Gf.Vec3d(*base_pos))
    for prim in Usd.PrimRange(robot.GetPrim()):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            PhysxSchema.PhysxArticulationAPI.Apply(prim).CreateEnabledSelfCollisionsAttr(False)
        if prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.PrismaticJoint):
            drive_kind = "angular" if prim.IsA(UsdPhysics.RevoluteJoint) else "linear"
            effort = prim.GetAttribute("urdf:limit:effort").Get()
            if effort is not None:
                UsdPhysics.DriveAPI(prim, drive_kind).CreateMaxForceAttr(float(effort))
        if prim.IsA(UsdPhysics.FixedJoint):
            joint=UsdPhysics.FixedJoint(prim)
            if not joint.GetBody0Rel().GetTargets():
                joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*base_pos))
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(contact_mat,materialPurpose="physics")

    from recamera_hq_poe import ReCameraHQ
    recamera = ReCameraHQ(stage, robot, ROOT / "assets/recamera_hq_poe/config.json",
                         material, box, cylinder)
    report("camera_mounted", camera=recamera.camera_path, payload=recamera.payload_info)

    # Non-overlapping random arrangements, all initially above the tabletop.
    rng=np.random.default_rng(args.seed)
    objects=[]; occupied=[]
    types=["red_block","blue_block","yellow_cylinder","green_cube","small_ball","tin","bottle","wood_block"]
    for i,kind in enumerate(types):
        for _ in range(300):
            xy=rng.uniform([-.10,-.24],[.46,.24])
            if all(np.linalg.norm(xy-q)>.12 for q in occupied):break
        else:raise RuntimeError("Unable to place non-overlapping objects")
        occupied.append(xy)
        path=f"/World/Objects/Object{i:02d}"
        if kind in ["red_block","blue_block","green_cube","wood_block"]:
            size=[(.055,.04,.045),(.07,.035,.025),(.045,.045,.045),(.065,.035,.035)][["red_block","blue_block","green_cube","wood_block"].index(kind)]
            mat={"red_block":red,"blue_block":blue,"green_cube":teal,"wood_block":oak}[kind]
            prim=box(path,(*xy,top+size[2]/2+.035),size,mat,mass=.06)
            UsdGeom.Xformable(prim).AddRotateZOp().Set(float(rng.uniform(-45,45)))
            halfheight=size[2]/2
        elif kind=="small_ball":
            halfheight=.026;prim=sphere(path,(*xy,top+.065),halfheight,yellow,mass=.035)
        else:
            halfheight={"yellow_cylinder":.032,"tin":.035,"bottle":.055}[kind]
            radius=.023 if kind!="bottle" else .022
            prim=cylinder(path,(*xy,top+halfheight+.035),radius,2*halfheight,
                          {"yellow_cylinder":yellow,"tin":blue,"bottle":ceramic}[kind],mass=.08)
            if kind=="bottle":
                # Cap moves with the bottle body; only the parent has a rigid body.
                cylinder(path+"/Cap",(0,0,halfheight+.007),.016,.014,teal,False)
        objects.append({"path":path,"kind":kind,"half_height":halfheight,"initial_xy":xy.tolist()})

    physics=UsdPhysics.Scene.Define(stage,"/World/Physics")
    physics.CreateGravityDirectionAttr((0,0,-1)); physics.CreateGravityMagnitudeAttr(9.81)
    phys=PhysxSchema.PhysxSceneAPI.Apply(physics.GetPrim())
    phys.CreateEnableGPUDynamicsAttr(False)
    phys.CreateBroadphaseTypeAttr("SAP")
    phys.CreateTimeStepsPerSecondAttr(120)
    phys.CreateSolverTypeAttr("TGS")

    dome=UsdLux.DomeLight.Define(stage,"/World/Lights/Ambient")
    dome.CreateIntensityAttr(150);dome.CreateColorAttr((.82,.89,1))
    for name,pos,size,intensity in [
        ("Ceiling",(0,-.15,2.65),(1.6,1.0),1100),
        ("Window",(-.65,1.45,2.1),(1.3,1.0),1800),
    ]:
        light=UsdLux.RectLight.Define(stage,"/World/Lights/"+name)
        light.CreateWidthAttr(size[0]);light.CreateHeightAttr(size[1]);light.CreateIntensityAttr(intensity)
        light.CreateColorAttr((1,.93,.82) if name=="Ceiling" else (.82,.91,1))
        matrix=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*pos),Gf.Vec3d(0,0,.7),Gf.Vec3d(0,1,0)).GetInverse()
        UsdGeom.Xformable(light).AddTransformOp().Set(matrix)
    box("/World/Room/LightPanel",(0,-.15,2.72),(1.65,1.05,.025),trim,False)

    cameras={"Overview":((1.65,-1.85,1.65),(-.10,.20,1.02),26),
             "TableCloseup":((1.05,-1.20,1.55),(-.06,.03,1.02),32),
             "RoomView":((1.95,-1.75,1.85),(-.25,.4,1.0),20)}
    for name,(eye,target,focal) in cameras.items():
        c=UsdGeom.Camera.Define(stage,"/World/Cameras/"+name)
        c.CreateFocalLengthAttr(focal);c.CreateClippingRangeAttr((.03,100))
        c.CreateHorizontalApertureAttr(36)
        c.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse())
    viewport=viewport_utils.get_active_viewport()
    viewport.camera_path="/World/Cameras/Overview"
    viewport.set_texture_resolution((1600,900))
    recamera.start_rgb()
    if not args.no_stream:
        import omni.ui as ui
        viewport_window = viewport_utils.get_active_viewport_window()
        camera_window = viewport_utils.create_viewport_window(
            "reCamera RGB", width=640, height=360, camera_path=recamera.camera_path)
        camera_window.viewport_api.fill_frame = False
        camera_window.viewport_api.set_texture_resolution((960,540))
        # Keep the editor controls visible alongside the two live views.
        for panel in ("Layer", "Render Settings", "Content", "Console"):
            ui.Workspace.show_window(panel, False)
        for panel in ("Stage", "Property"):
            ui.Workspace.show_window(panel, True)
        for _ in range(5):
            app.update()
        viewport_panel = ui.Workspace.get_window(viewport_window.title)
        camera_panel = ui.Workspace.get_window(camera_window.title)
        stage_panel = ui.Workspace.get_window("Stage")
        property_panel = ui.Workspace.get_window("Property")
        if viewport_panel and stage_panel and property_panel:
            stage_panel.dock_in(viewport_panel, ui.DockPosition.RIGHT, .23)
            property_panel.dock_in(stage_panel, ui.DockPosition.BOTTOM, .55)
            if camera_panel:
                camera_panel.dock_in(viewport_panel, ui.DockPosition.BOTTOM, .44)

    timeline=omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(3):app.update()
    physx = omni.physx.get_physx_interface()
    physx_sim = omni.physx.get_physx_simulation_interface()
    # Isaac Lab's experience leaves physics stepping to the application.
    stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
    physx_sim.attach_stage(stage_id)
    physx.start_simulation()
    physx.update_simulation(1/120, 0.0)
    physx_sim.fetch_results()
    sim_view=tensors.create_simulation_view("numpy")
    sim_view.set_subspace_roots("/")
    roots=[str(p.GetPath()) for p in Usd.PrimRange(robot.GetPrim()) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(roots)!=1:raise RuntimeError(f"Expected one articulation, got {roots}")
    arm=sim_view.create_articulation_view(roots[0])
    names=list(arm.shared_metatype.dof_names)
    # Raised observation pose: stock lens is about 0.57 m from table centre.
    home={"joint1":0.,"joint2":-1.177341,"joint3":-1.597423,"joint4":.941704,"joint5":0.,"joint6":0.,
          "finger_left":.022,"finger_right":-.022}
    q=np.array([[home[n] for n in names]],dtype=np.float32)
    idx=np.array([0],dtype=np.uint32)
    arm.set_dof_positions(q,idx)
    arm.set_dof_velocities(np.zeros_like(q),idx)
    arm.set_dof_position_targets(q,idx)
    # Use physically bounded drives. These are provisional scene gains, not calibrated hardware gains.
    arm.set_dof_stiffnesses(np.array([[500. if n.startswith('joint') else 200. for n in names]],dtype=np.float32),idx)
    arm.set_dof_dampings(np.array([[35. if n.startswith('joint') else 8. for n in names]],dtype=np.float32),idx)
    object_views={o['path']:sim_view.create_rigid_body_view(o['path']) for o in objects}
    def step_frame():
        if timeline.is_playing():
            for _ in range(4):
                physx_sim.simulate(1/120, 0.0)
                physx_sim.fetch_results()
            physx.update_transformations(False, True, True, False)
        app.update()

    report("physics_running",robot_dofs=names,objects=len(objects))
    for _ in range(240):
        step_frame()
    settled=[]
    for o in objects:
        transform=object_views[o['path']].get_transforms()[0]
        if not np.isfinite(transform).all() or not .73<float(transform[2])<.95:
            raise RuntimeError(f"Object did not settle on table: {o['kind']} {transform}")
        settled.append({**o,"settled_position":transform[:3].tolist()})
    joints_now=arm.get_dof_positions()
    if not np.isfinite(joints_now).all() or np.max(np.abs(joints_now-q))>.25:
        raise RuntimeError(f"Robot is not holding its pose: {joints_now}")
    # Exercise the real rendered RGB buffer used by a future policy, rather
    # than assuming a visible camera mesh means a functioning camera sensor.
    from PIL import Image
    pixels = recamera.read_rgb()
    if float(pixels.std()) < 5:
        raise RuntimeError("Camera returned an empty/flat RGB image")
    camera_validation = {"rgb_shape": list(pixels.shape), "rgb_std": float(pixels.std())}
    if args.validate_only:
        camera_validation["grasp_visibility"] = recamera.validate_grasp_view(
            box, material, step_frame, OUT)
        pixels = recamera.read_rgb()
    if args.validate_only or args.test_camera_motion:
        before = pixels
        relative_before = recamera.relative_matrix()
        world_before = recamera.world_matrix()
        moved_target = q.copy()
        moved_target[0, names.index("joint1")] += .12
        arm.set_dof_position_targets(moved_target, idx)
        for _ in range(90):
            step_frame()
        after = recamera.read_rgb()
        attachment_error = float(np.max(np.abs(recamera.relative_matrix()-relative_before)))
        travel = float(np.linalg.norm(recamera.world_matrix()[3,:3]-world_before[3,:3]))
        image_difference = float(np.abs(after.astype(np.float32)-before.astype(np.float32)).mean())
        if attachment_error > 1e-5 or travel < .01 or image_difference < 1:
            raise RuntimeError(f"Camera motion test failed: {attachment_error=}, {travel=}, {image_difference=}")
        Image.fromarray(after).save(OUT/"recamera_rgb_moved.png")
        arm.set_dof_position_targets(q, idx)
        for _ in range(120):
            step_frame()
        pixels = recamera.read_rgb()
        camera_validation.update(attachment_max_error=attachment_error,
                                 camera_travel_m=travel, motion_rgb_mean_difference=image_difference)
    Image.fromarray(pixels).save(OUT/"recamera_rgb.png")
    camera_info = recamera.info()
    camera_info.update(validation=camera_validation, rgb_preview=str(OUT/"recamera_rgb.png"))
    (OUT/"camera-info.json").write_text(json.dumps(camera_info,indent=2)+'\n')
    report("camera_rgb_ready", **camera_validation)
    export_layer = Sdf.Layer.CreateAnonymous()
    export_layer.TransferContent(stage.GetRootLayer())
    UsdUtils.ModifyAssetPaths(export_layer, lambda path: os.path.relpath(path, ASSETS)
                             if Path(path).is_absolute() else path)
    export_layer.Export(str(ASSETS / "tabletop_room.usda"))
    screenshot=OUT/"overview.png"
    capture=viewport_utils.capture_viewport_to_file(viewport,str(screenshot))
    for _ in range(120):
        step_frame()
        if screenshot.exists():break
    if not screenshot.exists():
        raise RuntimeError("Scene viewport capture did not complete")
    gui_screenshot = None
    if not args.no_stream:
        import omni.kit.renderer_capture
        gui_screenshot = OUT / "editor.png"
        omni.kit.renderer_capture.acquire_renderer_capture_interface().capture_next_frame_swapchain(str(gui_screenshot))
        for _ in range(120):
            step_frame()
            if gui_screenshot.exists():
                break
    result={"status":"ready","robot":"reBot B601-DM","robot_source":str(source),
            "robot_usd":str(robot_usd),"scene_usd":str(ASSETS/"tabletop_room.usda"),
            "table_dimensions_m":[1.2,.7,.76],"table_finish":"light honey wood",
            "robot_dof_names":names,
            "camera":camera_info,
            "joint_positions":joints_now.tolist(),"objects":settled,"seed":args.seed,
            "preview":str(screenshot),"streaming":not args.no_stream,
            "gui_visible":not args.no_stream,
            "gui_preview":str(gui_screenshot) if gui_screenshot and gui_screenshot.exists() else None,
            "server_ip":args.server_ip,"signal_port":49100,"stream_port":47998,
            "provisional_parameters":{"finger_mass_kg":.05,"finger_inertias":"estimated",
                "finger_single_side_travel_m":.05,"joint_gains":"scene-only; not calibrated"},
            "trained_grasping_policy":False}
    (OUT/"scene-status.json").write_text(json.dumps(result,indent=2)+'\n')
    report("ready",scene=str(ASSETS/"tabletop_room.usda"),preview=str(screenshot))
    next_health=time.monotonic()+30
    while app.is_running() and not stopping and not args.validate_only:
        start=time.monotonic()
        step_frame()
        if time.monotonic()>=next_health:
            report("heartbeat",timeline_playing=timeline.is_playing())
            next_health=time.monotonic()+30
        time.sleep(max(0,1/30-(time.monotonic()-start)))
    recamera.close()
except Exception as exc:
    exit_code=1
    report("failed",error=str(exc))
    traceback.print_exc()
finally:
    app.close(exit_code=exit_code)
