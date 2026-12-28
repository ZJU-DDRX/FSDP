#!/bin/bash
# FSDP demo: overtaking sessions in the race_stack simulator, then the Table II / Table IV check.
# PLANNERS  planner:opponent-scale pairs     (default "fsdp:0.43 predictive_spliner:0.43")
# SESSIONS  sessions per planner             (default 1)
# EVENTS    encounters per session           (default 11)      DURATION  limit per session in s (default 600)
# SOLVER    ptc (default, as released) or osqp: back-end of the MPC of FSDP, see solver_osqp.patch
# EGO_SCALE ego race line speed scale        (default 0.8)     OUT_DIR   results (default: temporary folder)
set -u
HERE=$(dirname "$(readlink -f "$0")")
PLANNERS=${PLANNERS:-"fsdp:0.43 predictive_spliner:0.43"}
OUT_DIR=${OUT_DIR:-$(mktemp -d)}
export SOLVER=${SOLVER:-ptc} EVENTS=${EVENTS:-11} DURATION=${DURATION:-600} EGO_SCALE=${EGO_SCALE:-0.8}
mkdir -p "$OUT_DIR"
echo "[demo] one session takes up to $((DURATION / 60 + 2)) minutes; the default (one session per planner) about 20 minutes"
echo "[demo] in our runs with the released settings the result was FAIL: the success rate of FSDP was below 81.8 % (C1)"
for ((n = 1; n <= ${SESSIONS:-1}; n++)); do
    for item in $PLANNERS; do
        echo "[demo] === ${item%%:*}, opponent x${item##*:}, ego x$EGO_SCALE, session $n ==="
        "$HERE/session.sh" "${item%%:*}" "${item##*:}" "$OUT_DIR/${item%%:*}_$n.npz"
    done
done
source /ws/devel/setup.bash
python3 "$HERE/report.py" "$OUT_DIR"
