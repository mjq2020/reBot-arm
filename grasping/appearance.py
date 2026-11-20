"""Independent per-object USD appearance sampling for the household scene.

Texture pixels are retained. Affine shader tint can introduce any hue, including
channels absent from the original photograph; it is not a calibrated albedo.
"""
import colorsys

from pxr import Gf, Sdf, Usd, UsdShade


def set_object_appearance(prim, rng, config, reference_rgb=None, restore=False):
    if restore:
        rgb = tuple(reference_rgb or [.7, .7, .7])
        roughness, texture_scale, texture_bias = .65, (1., 1., 1.), (0., 0., 0.)
    else:
        rgb = colorsys.hsv_to_rgb(float(rng.random()), float(rng.uniform(*config["saturation"])),
                                 float(rng.uniform(*config["value"])))
        roughness = float(rng.uniform(*config["roughness"]))
        # Brightness variation from the original texture remains visible under
        # a strong, independently sampled tint. Bias permits yellow -> blue etc.
        texture_scale = tuple(config["texture_contrast"] * c for c in rgb)
        texture_bias = tuple(config["texture_floor"] * c for c in rgb)
    textured = False
    for child in Usd.PrimRange(prim):
        if not child.IsA(UsdShade.Shader):
            continue
        shader = UsdShade.Shader(child)
        if shader.GetIdAttr().Get() == "UsdPreviewSurface":
            diffuse = shader.GetInput("diffuseColor")
            if diffuse and not diffuse.HasConnectedSource():
                diffuse.Set(Gf.Vec3f(*rgb))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        elif shader.GetIdAttr().Get() == "UsdUVTexture":
            textured = True
            shader.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*texture_scale, 1.))
            shader.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*texture_bias, 0.))
    return dict(rgb=rgb, roughness=roughness, textured=textured,
                texture_scale=texture_scale, texture_bias=texture_bias, original=restore)
