#!/usr/bin/env bash
set -eu
ENV=/home/stu1/.config/alohamini/vision.env
if ! grep -q VISION_VERIFY_MODEL "$ENV" 2>/dev/null; then
  cat >> "$ENV" <<'EOF'

# stereo verify (fast)
export VISION_VERIFY_MODEL=Qwen/Qwen3-VL-8B-Instruct
export VISION_VERIFY_TIMEOUT=25
export VISION_VERIFY_DETAIL=low
export ACT_STEREO_SOFT_RESIDUAL_M=0.025
EOF
  echo "appended verify env"
else
  echo "verify env already present"
fi
ROOT=/mnt/sda2/embodied_intelligence/AlohaMini_7-20_deployable_project/lerobot_alohamini_lite
"$ROOT/.venv/bin/python" -m py_compile \
  "$ROOT/lift_target_observer.py" \
  "$ROOT/lift_camera_to_left_view.py" \
  "$ROOT/lab_qa_agent.py" \
  "$ROOT/scripts/diag_stereo_switch.py"
echo COMPILE_OK
