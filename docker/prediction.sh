#!/bin/bash
# Prediction test (paper Fig. 3 and 4): the ego trails a noisy opponent (no overtaking); the GP node of FSDP and the one
# of the Predictive Spliner run side by side on the same detections.   prediction.sh <output folder>
set -u
HERE=$(dirname "$(readlink -f "$0")")
OUT=${1:-$(mktemp -d)}
mkdir -p "$OUT"
export NOISE_D=${NOISE_D:-0.05} NOISE_V=${NOISE_V:-0.1} OVERTAKING=0 DURATION=${DURATION:-130} EXTRA_GP=1
for seed in ${SEEDS:-0 1 2}; do
    SEED=$seed "$HERE/session.sh" fsdp 0.43 "$OUT/noise_${NOISE_D}_$seed.npz"
done
source /ws/devel/setup.bash
python3 "$HERE/prediction.py" "$OUT"/noise_*.npz
