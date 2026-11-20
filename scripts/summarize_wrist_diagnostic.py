"""Summarize completed paired grasp trials. No simulator or GPU required."""

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("run_dir", type=Path)
p = parser.parse_args().run_dir
cases = json.loads((p / "conditions.json").read_text())["cases"]


def early_loss(trace):
    """>=3 consecutive frames with at most 2 target pixels, before bilateral contact
    and with >25 mm XY residual. One or two flickering pixels alone don't count.
    """
    streak = []
    for r in trace:
        if min(r["force_n"]) > 0.1:
            break
        if r["pixels"] <= 2 and r["xy_error_m"] > 0.025:
            streak.append(r)
            if len(streak) == 3:
                evidence = streak[0]
                fraction = evidence["in_frame_fraction"]
                kind = (
                    "out_of_frame"
                    if fraction is not None and fraction < 0.1
                    else "finger_occlusion"
                    if fraction is not None
                    and fraction > 0.5
                    and evidence["finger_over_hull"] > 0.6
                    else "other_or_partial"
                )
                return evidence, kind
        else:
            streak = []
    return None, None


def aperture_motion(trace, max_angle):
    previous, direction = trace[0]["commanded_aperture_m"], 0
    reached = False
    reversals = waiting = longest_wait = 0
    for r in trace:
        if min(r["force_n"]) > .1:
            break
        change = r["commanded_aperture_m"] - previous
        previous = r["commanded_aperture_m"]
        close = (r["xy_error_m"] <= .012 and abs(r["tcp"][2] - r["grasp_point"][2]) <= .015
                 and r["alignment_error_deg"] <= max_angle)
        if not close:
            direction = waiting = 0
            continue
        reached = True
        motion = 1 if change >= .001 else -1 if change <= -.001 else 0
        if motion:
            reversals += direction * motion < 0
            direction = motion
        waiting = waiting + 1 if motion >= 0 else 0
        longest_wait = max(longest_wait, waiting)
    return reached, reversals, longest_wait


def summarize(trace):
    last = trace[-1]
    near = next((r for r in trace if r["tcp"][2] <= 0.81), None)
    loss, kind = early_loss(trace)
    result = {
        "result": last.get("terminal"),
        "steps": last["step"] + 1,
        "near_alignment_deg": near["alignment_error_deg"] if near else None,
        "near_tracking_deg": near["tracking_error_deg"] if near else None,
        "near_axis_deg": near["axis_actual_deg"] if near else None,
        "near_xy_mm": near["xy_error_m"] * 1000 if near else None,
        "near_joint_margin_deg": min(near["joint_margins_deg"]) if near else None,
        "near_fifth_margin_deg": near["joint_margins_deg"][4] if near else None,
        "min_margin_deg": min(min(r["joint_margins_deg"]) for r in trace),
        "early_loss": kind,
        "loss_step": loss["step"] if loss else None,
        "loss_height_mm": (loss["tcp"][2] - 0.76) * 1000 if loss else None,
        "loss_xy_mm": loss["xy_error_m"] * 1000 if loss else None,
        "near_table_far": any(
            r["tcp"][2] < 0.80 and r["xy_error_m"] > 0.05 for r in trace
        ),
    }
    if "commanded_aperture_m" in trace[0]:
        for label, angle in (("near", 90), ("aligned", 25)):
            reached, flips, wait = aperture_motion(trace, angle)
            result.update({f"{label}_reached": reached, f"{label}_aperture_reversals": flips,
                           f"{label}_max_steps_without_closing": wait})
    return result


def aggregate(rows):
    grid = [r for r in rows if r["theta"] is not None]

    def results(key):
        return {
            k: dict(Counter(r["result"] for r in grid if r[key] == k))
            for k in dict.fromkeys(r[key] for r in grid)
        }

    def med(key):
        values = [r[key] for r in grid if r[key] is not None]
        return round(statistics.median(values), 2) if values else None

    result = {
        "grid": dict(Counter(r["result"] for r in grid)),
        "locations": results("place"),
        "shapes": results("item"),
        "angles": results("theta"),
        "near_n": sum(r["near_tracking_deg"] is not None for r in grid),
        "near_tracking": med("near_tracking_deg"),
        "near_alignment": med("near_alignment_deg"),
        "near_xy_mm": med("near_xy_mm"),
        "loss": dict(Counter(r["early_loss"] or "none" for r in grid)),
        "loss_failed": sum(
            bool(r["early_loss"]) and r["result"] != "success" for r in grid
        ),
        "near_table_far": sum(r["near_table_far"] for r in grid),
        "residual": [
            (r["item"], r["result"], r["early_loss"])
            for r in rows
            if r["theta"] is None
        ],
    }
    if "near_reached" in grid[0]:
        for label in ("near", "aligned"):
            result[f"{label}_closure"] = {
                "reached": sum(r[f"{label}_reached"] for r in grid),
                "at_least_two_reversals": sum(r[f"{label}_aperture_reversals"] >= 2 for r in grid),
                "at_least_five_steps_without_closing": sum(r[f"{label}_max_steps_without_closing"] >= 5 for r in grid),
            }
    return result


summary = {}
trials = []
for mode in ("policy", "yaw_only", "xy_only", "xy_yaw", "scripted", "hold_after_lift"):
    f = p / f"{mode}.jsonl"
    if not f.exists():
        continue
    bycase = defaultdict(list)
    for line in f.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        bycase[r["case"]].append(r)
    if len(bycase) != len(cases) or any(
        not trace[-1]["terminal"] for trace in bycase.values()
    ):
        continue
    rows = []
    for i, t in sorted(bycase.items()):
        c = cases[i]
        rows.append(
            dict(
                mode=mode,
                case=i,
                item=c["item"],
                place=c["place"],
                theta=c["theta"],
                **summarize(t),
            )
        )
    trials += rows
    summary[mode] = aggregate(rows)
if trials:
    target = p / "trial-summary.csv"
    with target.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=trials[0])
        writer.writeheader()
        writer.writerows(trials)
(p / "summary.json").write_text(json.dumps(summary, indent=2))
for mode, s in summary.items():
    print(mode, json.dumps(s))
