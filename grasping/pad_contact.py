"""Two opposed inner fingertip contacts in the local frames of the actual finger links."""
import torch


def inner_pad_pair(points, forces, aperture, settings, minimum_force):
    # Both front collider meshes span x=-30..0 mm and z=-10.5..10.5 mm.
    # Their flat inner faces are at local y=0. Left/right link +Y axes coincide.
    lengths = forces.norm(dim=-1)
    tol = settings["inner_face_tolerance_m"]
    on_front = ((points[..., 0] >= -.030 - .001) & (points[..., 0] <= .001)
                & (points[..., 1].abs() <= tol) & (points[..., 2].abs() <= .0115))
    outward = torch.stack((forces[:, 0, 1], -forces[:, 1, 1]), -1)
    opposed = outward >= settings["minimum_outward_normal_cosine"] * lengths
    return ((on_front & opposed & (lengths > minimum_force)).all(-1)
            & (aperture >= settings["minimum_measured_aperture_m"]))
