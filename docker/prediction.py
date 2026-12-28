#!/usr/bin/env python3
"""RMSE of the predicted opponent path against its true path (the race line), and GP / sparse GP times."""
import re
import sys

import numpy as np


def rmse_per_message(messages):
    """Lap count and distance error; the true opponent drives on the race line, d = 0."""
    return [(m[0, 1], float(np.sqrt(np.mean(m[:, 3] ** 2)))) for m in messages]


def times(log):
    """Times printed by the FSDP node for the d model; it fits both GPs on the same reduced data set."""
    pattern = (r"KmeansGP D Data Size:.*?Method 1.*?Training time: ([\d.]+) s.*?Prediction time: ([\d.]+) s"
               r".*?Method 2.*?Training time: ([\d.]+) s.*?Prediction time: ([\d.]+) s")
    with open(log) as handle:
        return np.array(re.findall(pattern, handle.read(), re.S), dtype=float)


def main():
    last = {"predictions": [], "baseline": []}
    for path in sys.argv[1:]:
        rec = np.load(path)
        for key, label in (("predictions", "FSDP"), ("baseline", "Pred. Spliner")):
            rows = rmse_per_message(rec[key])
            print(f"{path.split('/')[-1]} {label:14s}", " ".join(f"lap {n:.1f}: {e:.4f}" for n, e in rows))
            done = [e for n, e in rows if n <= 3.01]
            if done:
                last[key].append(done[-1])
        t = times(path.replace(".npz", ".h2h.log"))
        if len(t):
            m = t.mean(axis=0)
            print(f"  d model, {len(t)} fits: training GP {m[0]:.4f} s, sparse GP {m[2]:.4f} s;"
                  f" prediction GP {m[1]:.4f} s, sparse GP {m[3]:.4f} s")
    for key, values in last.items():
        print(key, "RMSE at lap 3 [m]:", np.round(values, 4), "mean", np.round(np.mean(values), 4))


if __name__ == "__main__":
    main()
