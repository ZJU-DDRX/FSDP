#!/usr/bin/env python3
"""Table of the recorded sessions beside the paper's Table II / IV and the PASS|FAIL line."""
import glob
import json
import os
import sys

import evaluate

PAPER = {  # success %, l [m], T [s], jerk [m/s3], steering rate [rad/s], planner time [ms]
    "fsdp": (90.90, 22.67, 4.85, 42.72, 0.40, 10.43),
    "predictive_spliner": (81.81, 23.15, 5.23, 93.64, 0.50, 40.17),
    "spliner": (72.72, 22.82, 5.35, 70.13, 0.55, 2.31),
}


def judge(ours, base):
    """The checks C1-C5 fixed before the first run."""
    events = ours["overtakes"] + ours["crashes"]
    checks = {"C1 success rate >= 81.8 %, >= 11 events": events >= 11 and ours["success_rate"] >= 81.8,
              "C2 l and T within 25 % of the paper": ours["T"] is not None
              and 17.0 <= ours["l"] <= 28.3 and 3.64 <= ours["T"] <= 6.06}
    if base and base["success_rate"] is not None and base["T"] is not None and ours["T"] is not None:
        checks["C3 success rate >= Pred. Spliner"] = ours["success_rate"] >= base["success_rate"]
        checks["C4 jerk and steering rate < Pred. Spliner"] = (
            ours["jerk"] < base["jerk"] and ours["steer_rate"] < base["steer_rate"])
        checks["C5 planner time at least 50 % lower"] = (
            ours["latency_all_ms"][0] <= 0.5 * base["latency_all_ms"][0])
    else:
        checks["C3-C5 baseline available"] = False
    return checks


def main(folder):
    results = {}
    limit = int(os.environ.get("EVENTS", 11))
    print(f"{'planner':20s}{'':7s}{'ok/crash':>9s}{'R %':>7s}{'l m':>7s}{'T s':>7s}{'jerk':>8s}"
          f"{'steer':>7s}{'time ms':>9s}")
    for name, paper in PAPER.items():
        paths = sorted(glob.glob(os.path.join(folder, f"{name}_[0-9]*.npz")))
        if not paths:
            continue
        r = results[name] = evaluate.summarise(paths, limit)
        row = (r["success_rate"], r["l"], r["T"], r["jerk"], r["steer_rate"],
               r["latency_all_ms"][0] if r["latency_all_ms"] else None)
        for label, count, values in (("ours", f"{r['overtakes']}/{r['crashes']}", row), ("paper", "", paper)):
            cells = [f"{v:.2f}" if v is not None else "-" for v in values]
            print(f"{name:20s}{label:7s}{count:>9s}{cells[0]:>7s}{cells[1]:>7s}{cells[2]:>7s}"
                  f"{cells[3]:>8s}{cells[4]:>7s}{cells[5]:>9s}")
        walls = [e for e in r["events"] if e.get("with") == "wall"]
        print(f"  crashes: {r['crashes'] - len(walls)} contacts with the opponent, {len(walls)} wall hits,"
              f" {sum(e['gap'] < 0 for e in walls)} of them after the pass")
        print("  rates (achieved/nominal):", [{k: round(v, 2) for k, v in f.items()} for f in r["rates"]],
              "pose resets:", r["pose_resets"])
    with open(os.path.join(folder, "summary.json"), "w") as handle:
        json.dump(results, handle, indent=1)
    if "fsdp" not in results or results["fsdp"]["success_rate"] is None:
        print("[demo] RESULT: FAIL (no decided encounter for FSDP)")
        return 1
    checks = judge(results["fsdp"], results.get("predictive_spliner"))
    slow = min(min(f.values()) for r in results.values() for f in r["rates"]) < 0.8
    if slow:
        print("[demo] a session ran below 0.8 of the nominal rates: not judged")
    for text, good in checks.items():
        print(f"[demo] {'ok  ' if good else 'FAIL'} {text}")
    passed = all(checks.values()) and not slow
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
