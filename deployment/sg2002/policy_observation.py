"""Convert armd feedback to the normalized Isaac Lab policy observation."""
import math
import struct


def policy_state(manifest, schema, obs, origin, previous, elapsed_fraction):
    if not obs["feedback_valid"] or obs.get("fault"):
        raise ValueError("Arm feedback unavailable or faulted")
    if len(obs["positions"]) != 7 or len(previous) != 5 or not 0 <= elapsed_fraction <= 1:
        raise ValueError("Invalid arm observation or policy history")
    maps = schema["model_joint_map"]
    angles = [row["sign"] * p + row["offset_rad"] for p, row in zip(obs["positions"][:6], maps)]
    velocities = [row["sign"] * v * .1 for v, row in zip(obs["velocities"][:6], maps)]
    gap = obs["gripper"]["opening_m"]
    if gap is None or not 0 <= gap <= .12:
        raise ValueError("Missing measured or profile-estimated jaw opening")
    w, x, y, z = obs["tcp"]["quat_wxyz"]
    if abs(w*w+x*x+y*y+z*z-1) > .002:
        raise ValueError("Invalid end-link quaternion")
    # The training TCP is 10 mm along the negative local x-axis of end_link.
    axis = [1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)]
    tcp = [base + val - .01 * ax for base, val, ax in zip(origin, obs["tcp"]["xyz_m"], axis)]
    quat = [x,y,z,w] if w >= 0 else [-x,-y,-z,-w]
    values = [*angles, *velocities, gap/2, -gap/2, *tcp, *quat, *previous, elapsed_fraction]
    if len(values) != len(manifest["state_mean"]) or len(values) != len(manifest["state_scale"]):
        raise ValueError("Manifest state dimensions differ")
    normalized = [(v-m)/s for v,m,s in zip(values, manifest["state_mean"], manifest["state_scale"])]
    if len(normalized) != 27 or not all(map(math.isfinite, normalized)):
        raise ValueError("Invalid normalized state")
    return struct.pack("<27f", *normalized), values
