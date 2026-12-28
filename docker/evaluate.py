#!/usr/bin/env python3
"""Overtaking metrics (paper Table II and IV) from the topics recorded by record.py."""
import json
import sys

import numpy as np

STATES = ("GB_TRACK", "TRAILING", "OVERTAKE", "FTGONLY")
OVERTAKE = STATES.index("OVERTAKE")
# Contact limits of the race_stack's own obstacle_publisher/collision_detector.py.
FRONT_S, FRONT_D, BACK_S, BACK_D = 0.55, 0.35, 0.25, 0.30
RATE = 40.0  # [Hz] resampling for the derivatives = controller rate


def step_interp(t, tp, values):
    """Last value at or before t."""
    return values[np.clip(np.searchsorted(tp, t, side="right") - 1, 0, len(tp) - 1)]


def align(rec):
    """Put everything on the time line of /car_state/odom_frenet."""
    length = float(rec["track_length"])
    ego, opp, odom = rec["frenet"], rec["obstacle"], rec["odom"]
    keep = (ego[:, 0] >= opp[0, 0]) & (ego[:, 0] <= opp[-1, 0])
    ego = ego[keep]
    t = ego[:, 0]
    laps = np.concatenate([[0], np.cumsum(np.diff(opp[:, 1]) < -length / 2)])
    s_opp = np.interp(t, opp[:, 0], opp[:, 1] + laps * length)
    gap = (s_opp - ego[:, 1] + length / 2) % length - length / 2  # > 0: the opponent is ahead
    lateral = np.abs(np.interp(t, opp[:, 0], opp[:, 2]) - ego[:, 2])
    contact = ((gap >= 0) & (gap < FRONT_S) & (lateral < FRONT_D)) | (
        (gap < 0) & (gap > -BACK_S) & (lateral < BACK_D))
    wall = np.zeros(len(t), dtype=bool)
    if len(rec["wall"]):
        wall = step_interp(t, rec["wall"][:, 0], rec["wall"][:, 1]) > 0.5
    state = step_interp(t, rec["state"][:, 0], rec["state"][:, 1]).astype(int)
    xy = np.column_stack([np.interp(t, odom[:, 0], odom[:, k]) for k in (1, 2)])
    return {"t": t, "gap": gap, "lat": lateral, "contact": contact, "wall": wall, "state": state,
            "d": ego[:, 2], "xy": xy, "s": ego[:, 1]}


def overtake_start(a, k):
    """Start of the OVERTAKE episode that led to sample k; breaks under 0.5 s are bridged."""
    is_ot = a["state"] == OVERTAKE
    last = k
    while last > 0 and not is_ot[last]:
        last -= 1
        if a["t"][k] - a["t"][last] > 2.0:
            return None
    first, j = last, last
    while j > 0:
        j -= 1
        if is_ot[j]:
            first = j
        elif a["t"][first] - a["t"][j] > 0.5:
            break
    return first


def manoeuvre(rec, a, i, j):
    """Length, duration and smoothness between samples i and j."""
    t0, t1 = a["t"][i], a["t"][j]
    grid = np.arange(t0, t1, 1.0 / RATE)
    speed = np.interp(grid, rec["odom"][:, 0], rec["odom"][:, 3])
    steer = np.interp(grid, rec["drive"][:, 0], rec["drive"][:, 2])
    jerk = np.abs(np.diff(speed, 2)) * RATE ** 2
    return {"t0": float(t0), "T": float(t1 - t0),
            "l": float(np.sum(np.linalg.norm(np.diff(a["xy"][i:j + 1], axis=0), axis=1))),
            "jerk": float(np.mean(jerk)) if len(jerk) else None,
            "steer_rate": float(np.mean(np.abs(np.diff(steer))) * RATE) if len(steer) > 1 else None,
            "min_clearance_d": float(np.min(a["lat"][i:j + 1][np.abs(a["gap"][i:j + 1]) < 0.55]))
            if np.any(np.abs(a["gap"][i:j + 1]) < 0.55) else None}


def events(rec):
    """One outcome per encounter: the first of contact, wall hit, or pass and return to the race line."""
    a = align(rec)
    out, armed, passed, hit = [], True, None, -np.inf
    t, gap = a["t"], a["gap"]
    for k in range(1, len(t)):
        if not armed:
            # a new encounter starts when the opponent is ahead again and clear, and no wall hit in the last 3 s
            if a["wall"][k] or a["contact"][k]:
                hit = t[k]
            if gap[k] > 3.0 and t[k] - hit > 3.0:
                armed, passed = True, None
            continue
        near = -8.0 < gap[k] < 8.0
        if a["contact"][k] or (a["wall"][k] and near):
            start = overtake_start(a, k)
            out.append({"kind": "crash", "with": "opponent" if a["contact"][k] else "wall",
                        "t": float(t[k]), "s": float(a["s"][k]), "gap": float(gap[k]),
                        "state": STATES[a["state"][k]], "in_overtake": start is not None})
            armed, hit = False, t[k]
        elif passed is None and gap[k - 1] > 0 >= gap[k] and gap[k - 1] - gap[k] < 2.0:
            passed = k
        elif passed is not None and gap[k] > 0 and gap[k] - gap[k - 1] < 2.0:
            passed = None  # the opponent got back in front
        elif passed is not None and a["state"][k] != OVERTAKE and abs(a["d"][k]) < 0.25:
            start = overtake_start(a, passed)
            event = {"kind": "overtake", "t": float(t[passed]), "s": float(a["s"][passed]),
                     "in_overtake": start is not None}
            if start is not None:
                event.update(manoeuvre(rec, a, start, k))
            out.append(event)
            armed = False
    return out


def rates(rec):
    """Achieved rate of the simulator (100 Hz), controller (40 Hz) and state machine (80 Hz) over nominal."""
    result = {}
    for name, nominal in (("odom", 100.0), ("drive", 40.0), ("state", 80.0)):
        stamps = rec[name][:, 0]
        result[name] = float((len(stamps) - 1) / (stamps[-1] - stamps[0]) / nominal)
    return result


def summarise(paths, max_events):
    """Pool the runs of one planner; the first max_events events of each run count."""
    pooled, times, factors, solo_walls = [], [], [], 0
    for path in paths:
        rec = dict(np.load(path))
        factor = rates(rec)
        factors.append(factor)
        run_events = events(rec)[:max_events]
        for event in run_events:
            event["run"] = path.split("/")[-1]
        pooled += run_events
        solo_walls += int(rec["resets"])
        if len(rec["latency"]):
            times.append(rec["latency"][:, 1] * 1e3)
    good = [e for e in pooled if e["kind"] == "overtake"]
    crashes = [e for e in pooled if e["kind"] == "crash"]
    full = [e for e in good if "T" in e]
    latency = np.concatenate(times) if times else np.array([])
    active = latency[latency > 0.5]
    mean = {k: float(np.mean([e[k] for e in full])) if full else None
            for k in ("l", "T", "jerk", "steer_rate")}
    return {"overtakes": len(good), "crashes": len(crashes),
            "success_rate": 100.0 * len(good) / len(pooled) if pooled else None, **mean,
            "latency_all_ms": [float(latency.mean()), float(latency.std())] if len(latency) else None,
            "latency_active_ms": [float(active.mean()), float(active.std())] if len(active) else None,
            "pose_resets": solo_walls, "rates": factors, "events": pooled}


if __name__ == "__main__":
    print(json.dumps(summarise(sys.argv[2:], int(sys.argv[1])), indent=1))
