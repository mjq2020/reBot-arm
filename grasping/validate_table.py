"""Exercise the normal table step/reset paths with a known physical grasp and a timeout lane."""
from unittest.mock import patch

import numpy as np
import torch


@torch.inference_mode()
def validate_table(env):
    if env.num_envs != 2:
        raise ValueError("validate-clear uses two environments")
    from grasping.table import Phase
    fixed = [env.items[env.id_index[i]] for i in ("proc_cuboid_00", "proc_cuboid_01")]
    layout = [(np.array([-.14, .08]), 0.), (np.array([-.065, .15]), 0.)]
    with patch.object(env.samplers[0], "sample", return_value=fixed), patch.object(env.samplers[1], "sample",
            return_value=fixed), patch("grasping.household.sample_separated_layout", return_value=layout):
        env.reset()
    identities = env.active.clone()
    items = identities[0].nonzero().flatten()
    results, events = {}, []
    visited_partial = saw_retry = False
    grasp_point = env.grasp_reference_world().clone()
    for step in range(1000):
        phase_before = env.phase.clone()
        attempt = env.attempt_step[0].item()
        if phase_before[0] == Phase.GRASP and attempt == 0:
            grasp_point = env.grasp_reference_world().clone()
        goal = grasp_point.clone()
        goal[:, 2] += .18 if attempt < 65 else (.003 if attempt < 120 else .13)
        action = torch.zeros(env.num_envs, 5, device=env.device)
        action[0, :3] = ((goal[0] - env.tcp_pose()[0][0]) / .01).clamp(-1, 1)
        action[0, 4] = 1. if attempt < 100 else -1.
        # Lane 1 stays at observation height and never grasps.
        action[1, 4] = 1.
        _, reward, done, timeout, extras = env.step(action)
        assert not timeout.any()
        for i in range(2):
            if str(i) in results:
                continue
            if phase_before[i] != env.phase[i] or done[i]:
                entry = dict(lane=i, step=step, before=int(phase_before[i]), after=int(env.phase[i]),
                             remaining=int(env.active[i].sum()), reward=float(reward[i]), done=bool(done[i]))
                events.append(entry)
                print("TABLE_CHECK", entry, flush=True)
            if done[i]:
                cleared, initial, deposited, attempts, unsafe = extras["table_result"][i].tolist()
                results[str(i)] = dict(cleared=bool(cleared), initial=initial, deposited=deposited,
                                       attempts=attempts, unsafe=bool(unsafe), step=step)
            elif i == 0 and env.active[i].sum() == 1 and env.phase[i] == Phase.GRASP:
                assert env.active[i,items].sum() == 1 and torch.equal(env.gravity_enabled[i], identities[i])
                visited_partial = True
            elif i == 1 and env.phase[i] == Phase.RETRY:
                assert torch.equal(env.active[i], identities[i])
                saw_retry = True
        if len(results) == 2:
            break
    counts = dict(zip(env.counter_names, env.counters.tolist()))
    passed = (visited_partial and saw_retry and results.get("0", {}).get("cleared") is True
              and results.get("1", {}).get("cleared") is False and counts["tables"] == 2
              and counts["cleared"] == 1 and counts["deposited"] == 2 and counts["initial_items"] == 4
              and counts["finished_table_deposits"] == 2 and counts["finished_table_attempts"] == 5
              and counts["last_grasps"] == 1)
    return dict(passed=passed, counters=counts, physical_partial_table_observed=visited_partial, retry_preserved_table=saw_retry,
                results=results, events=events)
