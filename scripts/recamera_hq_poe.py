"""Dimension-matched reCamera HQ PoE and RGB sensor for the tabletop scene.

Import after SimulationApp starts. Units are metres and kilograms. This is a
nominal pinhole model, not a calibrated digital twin of the optics or ISP.
"""

import json
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics


def _box_inertia(mass, size):
    x, y, z = np.asarray(size)
    return np.diag([y*y+z*z, x*x+z*z, x*x+y*y]) * mass / 12


def _merge_payload(link, payloads):
    """Rigidly attach payloads by updating the link's composite mass/inertia.

    Payloads are (mass, COM in link frame, inertia about that COM in link frame).
    USD uses row-vector matrices; eigenvectors below use column vectors.
    """
    api = UsdPhysics.MassAPI(link)
    old_mass = float(api.GetMassAttr().Get())
    old_com = np.array(api.GetCenterOfMassAttr().Get(), dtype=float)
    axes = api.GetPrincipalAxesAttr().Get()
    rotation = np.array(Gf.Matrix3d(Gf.Quatd(axes.GetReal(), Gf.Vec3d(axes.GetImaginary())))).T
    inertia = rotation @ np.diag(api.GetDiagonalInertiaAttr().Get()) @ rotation.T
    parts = [(old_mass, old_com, inertia), *payloads]
    mass = sum(p[0] for p in parts)
    com = sum(m * np.asarray(c) for m, c, _ in parts) / mass
    combined = np.zeros((3, 3))
    for m, c, moment in parts:
        d = np.asarray(c) - com
        combined += moment + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    diagonal, axes = np.linalg.eigh(combined)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    if np.min(diagonal) <= 0:
        raise ValueError("Nonphysical payload inertia")
    quat = Gf.Matrix3d(*axes.T.flatten().tolist()).ExtractRotation().GetQuat()
    api.CreateMassAttr(mass)
    api.CreateCenterOfMassAttr(Gf.Vec3f(*com.tolist()))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*diagonal.tolist()))
    api.CreatePrincipalAxesAttr(Gf.Quatf(quat.GetReal(), Gf.Vec3f(quat.GetImaginary())))
    return {"original_link_mass_kg": old_mass, "combined_link_mass_kg": mass,
            "combined_center_of_mass_m": com.tolist(),
            "combined_principal_inertia_kg_m2": diagonal.tolist()}


class ReCameraHQ:
    def __init__(self, stage, robot, config_path, material, box, cylinder):
        self.stage = stage
        self.config = json.loads(Path(config_path).read_text())
        cfg = self.config
        links = [p for p in Usd.PrimRange(robot.GetPrim())
                 if p.GetName() == cfg["mount"]["parent_link"] and p.HasAPI(UsdPhysics.RigidBodyAPI)]
        if len(links) != 1:
            raise RuntimeError(f"Expected one rigid camera mounting link, got {links}")
        self.link = links[0]
        path = str(self.link.GetPath()) + "/reCameraHQ"
        mount = UsdGeom.Xform.Define(stage, path)
        center = Gf.Vec3d(*cfg["mount"]["body_center_in_link_m"])
        transform = Gf.Matrix4d().SetLookAt(
            center, center + Gf.Vec3d(*cfg["mount"]["forward_in_link"]),
            Gf.Vec3d(*cfg["mount"]["up_in_link"])).GetInverse()
        mount.AddTransformOp().Set(transform)
        mount.GetPrim().SetCustomDataByKey("model", cfg["model"])
        mount.GetPrim().SetCustomDataByKey("geometry", "simplified; nominal envelope dimensions")

        black = material("reCameraBlack", (.018, .021, .025), .4)
        aluminum = material("reCameraAluminum", (.55, .58, .61), .28, .85)
        glass = material("reCameraLensGlass", (.015, .035, .06), .12, .4)
        green = material("reCameraPowerLED", (.02, .6, .08), .25)
        width, height, depth = cfg["body_size_m"]
        # One compound body collider under the end_link rigid body; trim is visual.
        collider = box(path+"/HousingCollider", (0, 0, 0), (width, height, depth), black)
        UsdGeom.Imageable(collider).CreateVisibilityAttr("invisible")
        box(path+"/FrontCover", (0, 0, -depth/2+.004), (width, height, .008), black, False)
        box(path+"/RearCover", (0, 0, depth/2-.007), (width, height, .014), black, False)
        box(path+"/HeatSink", (0, 0, -.002), (.038, .038, .024), aluminum, False)
        for i in range(8):
            z = -.013 + i * .003
            for side in (-1, 1):
                box(path+f"/FinX_{i}_{'L' if side<0 else 'R'}",
                    (side*.0197, 0, z), (.0006, .038, .001), aluminum, False)
                box(path+f"/FinY_{i}_{'L' if side<0 else 'R'}",
                    (0, side*.0197, z), (.038, .0006, .001), aluminum, False)
        front = -depth/2
        protrusion = cfg["lens_protrusion_m"]
        cylinder(path+"/M12Lens", (0, 0, front-protrusion/2), .008,
                 protrusion, black)
        cylinder(path+"/LensGlass", (0, 0, front-protrusion+.0002), .0055,
                 .0004, glass, False)
        for i, (x, y) in enumerate([(-.016, -.016), (.016, -.016), (-.016, .016), (.016, .016)]):
            cylinder(path+f"/Screw{i}", (x, y, front-.0001), .0017, .0002, aluminum, False)
        box(path+"/EthernetSocket", (0, -.006, depth/2+.0001), (.014, .012, .0002), black, False)
        cylinder(path+"/PowerLED", (.014, -.014, depth/2+.0001), .001, .0002, green, False)

        # The upper plate tilts with the enclosure and touches its underside.
        # +X is tool forward, +Z is above the gripper in end_link coordinates.
        cx, cy, cz = np.array(center)
        rotation = np.array(transform)[:3, :3].T
        plate_center = np.array(center) + rotation @ np.array([0., -height/2-.002, 0.])
        bracket = [((cx, cy, .025), (.048, .030, .004), np.eye(3)),
                   ((plate_center[0], plate_center[1], (.027+plate_center[2])/2),
                    (.004, .030, plate_center[2]-.027), np.eye(3)),
                   (plate_center, (.042, .004, .046), rotation)]
        volumes = np.array([np.prod(size) for _, size, _ in bracket])
        if np.min(volumes) <= 0:
            raise ValueError("Camera underside must leave space above the mounting foot")
        masses = cfg["mount"]["bracket_mass_kg"] * volumes / volumes.sum()
        payloads = [(cfg["mass_kg"], np.array(center),
                     rotation @ _box_inertia(cfg["mass_kg"], (width, height, depth+protrusion)) @ rotation.T)]
        for i, ((pos, size, orientation), mass) in enumerate(zip(bracket, masses)):
            prim = box(str(self.link.GetPath())+f"/reCameraBracket/Part{i}", pos, size, aluminum)
            quat = Gf.Matrix3d(*orientation.T.flatten().tolist()).ExtractRotation().GetQuat()
            UsdGeom.Xformable(prim).AddOrientOp().Set(Gf.Quatf(quat.GetReal(), Gf.Vec3f(quat.GetImaginary())))
            payloads.append((float(mass), np.array(pos), orientation @ _box_inertia(mass, size) @ orientation.T))
        self.payload_info = _merge_payload(self.link, payloads)

        self.camera_path = path + "/RGB"
        camera = UsdGeom.Camera.Define(stage, self.camera_path)
        # OpenUSD camera -Z is forward, +Y is up. Approximate optical centre just
        # ahead of the front glass avoids rendering the lens surface itself.
        camera.AddTranslateOp().Set(Gf.Vec3d(0, 0, front-protrusion-.0005))
        camera.CreateProjectionAttr("perspective")
        w, h = cfg["resolution"]
        focal = cfg["focal_length_mm"]
        aperture = 2 * focal * np.tan(np.deg2rad(cfg["horizontal_fov_deg"])/2)
        # Camera focal/aperture units are tenths of a stage unit, not mm.
        mm_to_camera_units = .001 / (.1 * UsdGeom.GetStageMetersPerUnit(stage))
        camera.CreateFocalLengthAttr(float(focal * mm_to_camera_units))
        camera.CreateHorizontalApertureAttr(float(aperture * mm_to_camera_units))
        camera.CreateVerticalApertureAttr(float(aperture * h/w * mm_to_camera_units))
        camera.CreateClippingRangeAttr(Gf.Vec2f(.005, 20))
        camera.CreateFocusDistanceAttr(cfg["focus_distance_m"])
        camera.CreateFStopAttr(0)  # Explicit ideal pinhole; no uncalibrated blur.
        camera.GetPrim().SetCustomDataByKey("nominalFNumber", cfg["nominal_f_number"])
        # Orbit/scroll in this preview must not change the physical mount pose.
        camera.GetPrim().CreateAttribute("omni:kit:cameraLock", Sdf.ValueTypeNames.Bool).Set(True)
        fx = w/(2*np.tan(np.deg2rad(cfg["horizontal_fov_deg"])/2))
        self.intrinsics = [[float(fx), 0, w/2], [0, float(fx), h/2], [0, 0, 1]]
        self.render_product = None

    def start_rgb(self):
        import omni.replicator.core as rep
        # Keep sensor output independent of editor viewport ownership/resizing.
        self.render_product = rep.create.render_product(
            self.camera_path, tuple(self.config["resolution"]), force_new=True, name="reCamera_RGB_1080p")
        self.rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self.rgb.attach([self.render_product])

    def read_rgb(self):
        """Return uint8 HWC RGB observation; call after app.update/render warmup."""
        pixels = np.array(self.rgb.get_data(), copy=True)
        w, h = self.config["resolution"]
        if pixels.shape not in ((h, w, 3), (h, w, 4)) or pixels.dtype != np.uint8:
            raise RuntimeError(f"RGB buffer is not ready: {pixels.shape}, {pixels.dtype}")
        return np.ascontiguousarray(pixels[..., :3])

    def world_matrix(self):
        return np.array(UsdGeom.XformCache().GetLocalToWorldTransform(self.stage.GetPrimAtPath(self.camera_path)))

    def relative_matrix(self):
        link_world = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(self.link))
        return self.world_matrix() @ np.linalg.inv(link_world)

    def project_link_points(self, points):
        """Project end_link-frame metre coordinates to (u, v, optical depth).

        This checks the frustum only; rendered probes must check occlusion.
        """
        link_from_optical = self.relative_matrix().T @ np.diag([1, -1, -1, 1])
        homogeneous = np.column_stack((np.asarray(points), np.ones(len(points))))
        optical = homogeneous @ np.linalg.inv(link_from_optical).T
        projected = optical[:, :3] @ np.array(self.intrinsics).T
        return np.column_stack((projected[:, :2] / projected[:, 2:3], optical[:, 2]))

    def validate_grasp_view(self, box, material, step_frame, outdir):
        """Render a visual-only 20 mm target approaching the finger gap.

        Tests relative target/hand geometry and occlusion, not IK, contact,
        grasp success or real-lens focus. No physical object is moved.
        """
        from itertools import product
        from PIL import Image
        path = str(self.link.GetPath()) + "/CameraVisibilityProbe"
        mat = material("CameraVisibilityProbe", (.9, .005, .8), .55)
        probe = box(path, (0, 0, 0), (.02, .02, .02), mat, False)
        translation = UsdGeom.Xformable(probe).GetOrderedXformOps()[0]
        corners = np.array(list(product([-.01, .01], repeat=3)))
        w, h = self.config["resolution"]
        records = []
        try:
            # The URDF finger pads extend to x=0; use x=-10 mm as a
            # provisional centre between their distal surfaces, not a
            # calibrated physical TCP.
            for distance in (.30, .15, .05, 0.):
                center = np.array([-.01 + distance, 0., 0.])
                translation.Set(Gf.Vec3d(*center.tolist()))
                for _ in range(16):
                    step_frame()
                projected = self.project_link_points(corners + center)
                if (projected[:, 2] <= 0).any() or (projected[:, :2] < 20).any() or \
                        (projected[:, 0] >= w-20).any() or (projected[:, 1] >= h-20).any():
                    raise RuntimeError(f"20 mm target leaves camera frustum at {distance=}")
                pixels = self.read_rgb()
                lo = np.maximum(np.floor(projected[:, :2].min(0)).astype(int)-4, 0)
                hi = np.minimum(np.ceil(projected[:, :2].max(0)).astype(int)+5, [w, h])
                roi = pixels[lo[1]:hi[1], lo[0]:hi[0]].astype(np.float32)
                magenta = (roi[..., 0] > roi[..., 1]*1.4+25) & (roi[..., 2] > roi[..., 1]*1.4+25)
                visible_pixels = int(magenta.sum())
                if visible_pixels < 30:
                    raise RuntimeError(f"Target is occluded or absent at {distance=}: {visible_pixels=}")
                filename = f"visibility_{int(distance*1000):03d}mm.png"
                Image.fromarray(pixels).save(Path(outdir)/filename)
                records.append({"distance_ahead_of_grasp_reference_m": distance,
                                "target_center_in_end_link_m": center.tolist(),
                                "center_pixel": self.project_link_points([center])[0, :2].tolist(),
                                "target_bbox_pixels": [lo.tolist(), hi.tolist()],
                                "visible_target_pixels": visible_pixels, "image": filename})
        finally:
            self.stage.RemovePrim(path)
            self.stage.RemovePrim(mat.GetPath())
            for _ in range(16):
                step_frame()
        return {"method": "rendered relative-approach probe; not a physical grasp test",
                "target_size_m": .02, "grasp_reference_in_end_link_m": [-.01, 0, 0],
                "tcp_calibrated": False, "samples": records}

    def info(self):
        world = self.world_matrix()
        forward = self.config["mount"]["forward_in_link"]
        pitch = np.rad2deg(np.arctan2(-forward[2], np.hypot(forward[0], forward[1])))
        return {"model": self.config["model"], "camera_prim": self.camera_path,
                "mount_downward_pitch_deg": float(pitch),
                "mount_link": str(self.link.GetPath()), "resolution": self.config["resolution"],
                "K": self.intrinsics, "distortion_model": "ideal pinhole; uncalibrated",
                "world_from_optical": (world.T @ np.diag([1, -1, -1, 1])).tolist(),
                "optical_convention": "+X right, +Y down, +Z forward; column vectors; metres",
                "end_link_from_camera_usd_row_matrix": self.relative_matrix().tolist(),
                "payload": self.payload_info, "configuration": self.config}

    def close(self):
        if self.render_product is not None:
            self.rgb.detach([self.render_product])
            self.render_product.destroy()
