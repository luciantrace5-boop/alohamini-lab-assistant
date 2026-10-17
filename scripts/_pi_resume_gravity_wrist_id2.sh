#!/usr/bin/env bash
# 续采：wrist_flex + shoulder_lift（ID4 安全计划）
set -euo pipefail
cd ~/lerobot_alohamini_lite
export PYTHONPATH=.:src
export GRAVITY_AUTO_CONFIRM=1

.venv/bin/python -u scripts/_pi_make_id4safe_pose_plan.py
PLAN=gravity_identification/_auto_pose_plan_10_id4safe.json
STAMP=$(date +%Y%m%d_%H%M%S)

for joint in wrist_flex shoulder_lift; do
  OUT=gravity_identification/${joint}_factorial_auto_${STAMP}.csv
  echo "=== collect $joint -> $OUT ==="
  # wrist 行程紧：缩小偏置/阶跃；ID2 仍用原档
  if [[ "$joint" == "wrist_flex" ]]; then
    BASE="--baseline-offsets=-2,2"
    DELTAS="--deltas=1,2,3"
  else
    BASE="--baseline-offsets=-3,3"
    DELTAS="--deltas=1,2,4"
  fi
  set +e
  .venv/bin/python -u calib/identify_gravity_mapping.py \
    --mode factorial --joint "$joint" \
    --pose-plan "$PLAN" --auto-position --yes \
    $BASE $DELTAS --preload 2 \
    --pose-tolerance-deg 8 --auto-step-deg 2.0 \
    --output "$OUT"
  rc=$?
  set -e
  if [[ "$rc" -ne 0 ]]; then
    echo "FAIL $joint rc=$rc"
    exit "$rc"
  fi
  MODEL=gravity_identification/${joint}_compensation_model_auto_${STAMP}.npz
  .venv/bin/python -u calib/fit_multi_joint_gravity.py "$OUT" --joint "$joint" --output "$MODEL"
  echo "MODEL $MODEL"
done
echo "RESUME_DONE $STAMP"
