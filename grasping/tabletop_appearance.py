"""Episode-stable, lane-local visual materials on the grasping table."""

from pathlib import Path
import math


TEXTURED = ("american_walnut_veneer", "plywood", "terrazzo_tiles")
# Linear reflectance and perceptual roughness of solid laminate finishes.
LAMINATES = {"ivory_laminate": ((.72, .69, .60), .50), "graphite_laminate": ((.07, .075, .085), .70)}
MATERIALS = ("honey_wood", *TEXTURED, *LAMINATES)


def validate_tabletops(settings):
    if not isinstance(settings, dict):
        raise ValueError("tabletop_appearance must be a settings object")
    weights = settings.get("weights")
    if (not isinstance(weights, dict) or not weights or set(weights).difference(MATERIALS)
            or any(type(w) not in (int, float) or not math.isfinite(w) or w < 0 for w in weights.values())
            or not 0 < sum(weights.values()) < math.inf):
        raise ValueError("tabletop_appearance.weights requires supported materials and finite nonnegative weights")
    bounds = settings.get("texture_scale_range")
    if (not isinstance(bounds, list) or len(bounds) != 2 or
            not all(type(v) in (float, int) and math.isfinite(v) for v in bounds) or not 0 < bounds[0] <= bounds[1]):
        raise ValueError("tabletop_appearance.texture_scale_range requires two ordered positive scales")


class TabletopAppearance:
    def __init__(self, scene, seed, settings):
        import numpy as np
        from pxr import Gf, Sdf, UsdShade

        self.names = [name for name, weight in settings["weights"].items() if weight]
        weights = np.array([settings["weights"][name] for name in self.names], dtype=float)
        self.probabilities = weights / weights.sum()
        self.scale_range = settings["texture_scale_range"]
        self.files = {}
        assets = Path(__file__).resolve().parents[1] / "assets/materials"
        for name in self.names:
            if name in TEXTURED:
                paths = [assets / name / f"{name}_{kind}_1k.jpg" for kind in ("diff", "rough")]
                for path in paths:
                    if not path.is_file():
                        raise FileNotFoundError(path)
                self.files[name] = tuple(Sdf.AssetPath(str(p)) for p in paths)
        self.rngs = []
        self.current = []
        self.lanes = []
        for i, prefix in enumerate(scene.env_prim_paths):
            top = scene.stage.GetPrimAtPath(prefix + "/Room/Table/Top")
            binding, _ = UsdShade.MaterialBindingAPI(top).ComputeBoundMaterial()
            if str(binding.GetPath()) != prefix + "/Room/Materials/HoneyWood":
                raise ValueError(f"Expected a local HoneyWood material on {top.GetPath()}")
            diff, rough = [UsdShade.Shader(binding.GetPrim().GetChild(n)) for n in ("diff", "rough")]
            if i == 0:
                originals = [s.GetInput("file").Get() for s in (diff, rough)]
                self.original_files = tuple(Sdf.AssetPath(asset.resolvedPath or asset.path) for asset in originals)
                self.wood_scale = np.array(diff.GetInput("scale").Get(), dtype=float)[:3]
                self.wood_bias = np.array(diff.GetInput("bias").Get(), dtype=float)[:3]
                self.uv = np.array(top.GetAttribute("primvars:st").Get(), dtype=np.float32)
            rough.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(1.))
            rough.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.))
            self.lanes.append((diff, rough, top.GetAttribute("primvars:st")))
            self.current.append(None)
            self.rngs.append(np.random.default_rng(np.random.SeedSequence([seed, i, 7949])))

    def reset(self, lane, gain, *, material=None):
        import numpy as np
        from pxr import Gf, Vt

        rng = self.rngs[lane]
        name = material or str(rng.choice(self.names, p=self.probabilities))
        diff, rough, coords = self.lanes[lane]
        if self.current[lane] != name:
            diffuse_file, rough_file = self.files.get(name, self.original_files)
            diff.GetInput("file").Set(diffuse_file)
            rough.GetInput("file").Set(rough_file)
        uv = self.uv
        scale, bias = gain, np.zeros(3)
        rough_scale, rough_bias = 1., 0.
        if name == "honey_wood":
            scale, bias = self.wood_scale * gain, self.wood_bias
        elif name in LAMINATES:
            color, rough_bias = LAMINATES[name]
            scale, bias, rough_scale = np.zeros(3), gain * color, 0.
        else:
            # Periodic texture coordinates, held fixed through approach and lift.
            uv = self.uv * rng.uniform(*self.scale_range)
            if rng.integers(2):
                uv = uv[:, ::-1] * [-1., 1.]
            uv = uv + rng.random(2)
        coords.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, dtype=np.float32)))
        diff.GetInput("scale").Set(Gf.Vec4f(*scale, 1.))
        diff.GetInput("bias").Set(Gf.Vec4f(*bias, 0.))
        rough.GetInput("scale").Set(Gf.Vec4f(rough_scale, rough_scale, rough_scale, 1.))
        rough.GetInput("bias").Set(Gf.Vec4f(rough_bias, rough_bias, rough_bias, 0.))
        self.current[lane] = name
