"""Verify set-down and jaw release before allowing a loaded arm to retract."""
import time

import numpy as np


def parked_after_release(obs, schema):
    """Check the six arm axes at rest and the released jaw independently."""
    guard = schema["gripper_policy"]["closing_guard"]
    positions = obs["positions"]
    ages = obs["feedback_age_ms"]
    return (
        obs["safety_state"] == "Idle" and obs["enable_state"] == "Disabled"
        and not obs["is_torqued"] and not obs["disable_pending"] and not obs["fault"]
        and obs["feedback_valid"] and obs["motor_errors"] == [None] * 7
        and len(ages) == 7 and all(age is not None and 0 <= age <= 100 for age in ages)
        and len(positions) == 7 and schema["gripper_joint"] == 6
        and np.all(np.abs(np.asarray(positions[:6]) - schema["home_positions"][:6]) < .02)
        and obs["gripper"]["opening_m"] >= guard["release_opening_m"]
        and abs(obs["torques"][6]) < guard["trip_torque_nm"]
    )


def can_request_guarded_park(obs, guard):
    """Precheck for a park request after interrupted preparation. The device checks it again."""
    ages = obs["feedback_age_ms"]
    return (
        obs["safety_state"] == "Armed" and obs["is_torqued"]
        and obs["enable_state"] == "Enabled" and not obs["disable_pending"]
        and not obs["fault"] and not (obs.get("collision") or {}).get("active")
        and obs["feedback_valid"] and obs["motor_errors"] == [None] * 7
        and len(ages) == 7 and all(age is not None and 0 <= age <= 100 for age in ages)
        and not obs["gripper"]["stalled"]
        and obs["gripper"]["opening_m"] >= guard["release_opening_m"]
        and abs(obs["torques"][6]) < guard["trip_torque_nm"]
    )


def release_at_surface(read, check, move, target_xyz, policy, *, open_m=.065):
    """read returns an armd observation. move waits for the requested joint move."""
    guard = policy["closing_guard"]
    minimum_open = guard["release_opening_m"]
    if not 0 < minimum_open <= open_m:
        raise ValueError("Invalid jaw opening for a verified release")
    motor, widths = np.array(sorted(policy["jaw_opening"]["points"], key=lambda p: p[1])).T
    if not widths[0] <= open_m <= widths[-1]:
        raise ValueError("Release opening exceeds jaw calibration")
    opening = float(np.interp(open_m, widths, motor))

    def wait_settled(require_open):
        deadline = time.monotonic() + 2.
        since = None
        previous = None
        while time.monotonic() < deadline:
            obs = read()
            check(obs)
            error = np.array(obs["tcp"]["xyz_m"]) - target_xyz
            stamp = obs["timestamp"]
            if previous is not None and stamp < previous:
                raise RuntimeError("Arm feedback time moved backwards")
            fresh = max(obs["feedback_age_ms"]) <= 100 and obs["feedback_valid"]
            reached = np.linalg.norm(error[:2]) <= .004 and abs(error[2]) <= .003
            released = (obs["gripper"]["opening_m"] >= minimum_open and
                        abs(obs["torques"][-1]) < guard["trip_torque_nm"])
            if not fresh or not reached or (require_open and not released):
                since = None
            elif previous != stamp:
                if since is None:
                    since = stamp
                elif stamp - since >= .25:
                    return obs
            previous = stamp
            time.sleep(.02)
        raise RuntimeError("Jaw release unconfirmed" if require_open else "Set-down position unconfirmed")

    settled = wait_settled(False)
    q = np.array(settled["positions"])
    segments = max(1, int(np.ceil(abs(q[-1] - opening) / .45)))
    for angle in np.linspace(q[-1], opening, segments + 1)[1:]:
        move(q[:6], angle)
    wait_settled(True)
    return opening
