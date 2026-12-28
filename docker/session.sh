#!/bin/bash
# One head-to-head session: session.sh <planner> <opponent speed scale> <output.npz>
# RTF (default 1): simulated clock as a fraction of real time; 1 = wall clock.  DURATION is simulated time.
# planner: fsdp | predictive_spliner | spliner | none (none: ego alone, for the speed check)
set -u
PLANNER=$1 OPP_SCALE=$2 OUT=$3
HERE=$(dirname "$(readlink -f "$0")")
EGO_SCALE=${EGO_SCALE:-0.8} DURATION=${DURATION:-600} EVENTS=${EVENTS:-11} OVERTAKING=${OVERTAKING:-1}
LOG=${OUT%.npz}
if [ "${SOLVER:-ptc}" = osqp ]; then   # the other back-end of solve_qp; changes the copy in this container only
    MPC=$HERE/../src/mpc/mpc_tracking_controller_ca.py NEW=$(mktemp)
    if ! grep -q 'solver_type="osqp"): #' "$MPC"; then
        patch -s -o "$NEW" "$MPC" "$HERE/solver_osqp.patch" && cat "$NEW" > "$MPC" || exit 1
    fi
    echo "[demo] MPC solver: osqp (docker/solver_osqp.patch)"
fi
source /ws/devel/setup.bash
export ROS_MASTER_URI=${ROS_MASTER_URI:-http://localhost:11311}
PIDS=() tries=0
cleanup() {
    for ((i = ${#PIDS[@]} - 1; i >= 0; i--)); do kill -INT "${PIDS[$i]}" 2>/dev/null; done
    for pid in "${PIDS[@]}"; do timeout 25 tail --pid="$pid" -f /dev/null || kill -KILL "$pid" 2>/dev/null; done
}
trap cleanup EXIT

roscore > "$LOG.core.log" 2>&1 &
PIDS+=($!)
until timeout 5 rosparam list > /dev/null 2>&1; do ((++tries < 15)) || exit 1; sleep 1; done
if [ "${RTF:-1}" != 1 ]; then
    rosparam set /use_sim_time true
    python3 "$HERE/slow_clock.py" "${RTF:-1}" &
    PIDS+=($!)
fi
roslaunch "$HERE/headless_base.launch" map_name:=f racecar_version:=SIM > "$LOG.base.log" 2>&1 &
PIDS+=($!)
until timeout 5 rostopic echo -n1 /car_state/odom_frenet > /dev/null 2>&1; do
    kill -0 "${PIDS[-1]}" 2>/dev/null || { echo "[demo] simulator did not start"; exit 1; }
    ((++tries < 30)) || { echo "[demo] simulator gives no odometry"; exit 1; }
done
timeout 90 python3 "$HERE/set_params.py" --ego-scale "$EGO_SCALE" --overtaking "$OVERTAKING" || exit 1
sleep 3
roslaunch "$HERE/headless_h2h.launch" planner:="$PLANNER" > "$LOG.h2h.log" 2>&1 &
PIDS+=($!)
if [ -n "${EXTRA_GP:-}" ]; then   # baseline GP on the same detections, for prediction.sh
    rosrun predictive_spliner gaussian_process_opp_traj.py __name:=gp_baseline \
        /opponent_trajectory:=/opponent_trajectory_baseline \
        /opponent_traj_markerarray:=/opponent_traj_markerarray_baseline > "$LOG.gp.log" 2>&1 &
    PIDS+=($!)
fi
sleep "${SOLO:-60}"    # the ego drives alone first
if [ -n "${NOISE_D:-}" ]; then
    python3 "$HERE/noisy_opponent.py" --scale "$OPP_SCALE" > "$LOG.opp.log" 2>&1 &
elif [ "$OPP_SCALE" != 0 ]; then
    roslaunch obstacle_publisher obstacle_publisher.launch speed_scaler:="$OPP_SCALE" \
        start_s:="${START_S:-40}" > "$LOG.opp.log" 2>&1 &
fi
[ "$OPP_SCALE" = 0 ] || PIDS+=($!)
timeout $((DURATION * 4 + 90)) python3 "$HERE/record.py" --out "$OUT" --duration "$DURATION" --events "$EVENTS"
