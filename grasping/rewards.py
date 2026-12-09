"""Potential shaping and terminal priorities for a grasp attempt."""

import torch


def near_yaw_potential(distance, aligned, settings):
    span = settings["end_distance_m"] - settings["full_distance_m"]
    t = ((settings["end_distance_m"] - distance) / span).clamp(0., 1.)
    proximity = t.square() * (3. - 2. * t)
    # Free-yaw objects have aligned == 1. They receive no new approach incentive.
    return -settings["weight"] * proximity * (1. - aligned)


def grasp_potential(distance, grip, lift, weights, lift_height):
    return (weights["reach_weight"] * torch.exp(-distance / weights["reach_distance_scale_m"])
            + weights["grasped_lift_weight"] * grip * (lift / lift_height).clamp(0, 1))


def attempt_reward(settings, phi, previous_phi, action, previous_action, step_dt,
                   terminated, timeout, unsafe, lost, success):
    potential = settings["potential"]
    next_phi = torch.where(terminated, 0., phi)
    reward = potential["weight"] * (potential["gamma"] * next_phi - previous_phi)
    reward += step_dt * settings["time_cost_per_s"]
    reward += settings["action_rate_cost_at_10hz"] * ((action - previous_action) / 2).square().mean(-1)
    # Full-table presets use the grasp-only environment for some diagnostic modes.
    success_key = "stable_grasp_terminal" if "stable_grasp_terminal" in settings else "stable_grasp"
    terminal = torch.where(success, settings[success_key], 0.)
    terminal = torch.where(lost, settings["lost_grasp_before_success_terminal"], terminal)
    reward += torch.where(unsafe, settings["unsafe_collision_or_object_off_table_terminal"], terminal)
    return reward + settings["timeout_truncation"] * timeout.float()
