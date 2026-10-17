#!/usr/bin/env bash
# 把不用的标定/过期测距挪到 unused_marked/，并写说明。当前生效文件不动。
set -euo pipefail
CACHE="${HOME}/.cache/lerobot"
CFG="${HOME}/.config/alohamini"
UNUSED="${CACHE}/unused_marked"
mkdir -p "${UNUSED}"
STAMP=$(date +%Y%m%d_%H%M%S)

note() { echo "$1" | tee -a "${UNUSED}/README_不用说明.txt"; }

: > "${UNUSED}/README_不用说明_${STAMP}.txt"
NOTE="${UNUSED}/README_不用说明_${STAMP}.txt"
{
  echo "归档时间 ${STAMP}"
  echo "当前仍在用（勿动）："
  echo "  ${CACHE}/hand_eye_calibration.npz          # 腕手眼 t≈[-100,0,70]mm（z80 已撤销）"
  echo "  ${CACHE}/camera_intrinsics.npz             # 腕相机内参"
  echo "  ${CACHE}/lift_camera_intrinsics.npz        # 升降台内参"
  echo "  ${CFG}/lift_camera_base_calibration.json   # 升降外参实测 stereo_rms≈4px"
  echo "  ${CACHE}/tip_uv.json"
  echo ""
  echo "以下移入本目录并标注不用："
} > "${NOTE}"

move_one() {
  local src="$1" why="$2"
  if [[ -e "$src" ]]; then
    local base
    base=$(basename "$src")
    mv -f "$src" "${UNUSED}/${base}"
    echo "  ${base}  — ${why}" | tee -a "${NOTE}"
  fi
}

move_one "${CACHE}/hand_eye_calibration_z80_undone_20261013.npz" "曾试 z=80mm 后已撤销，与现行 70mm 重复备份"
move_one "${CACHE}/hand_eye_calibration_z70_backup.npz" "与现行 hand_eye_calibration.npz 同内容备份"
move_one "${CACHE}/lift_camera_intrinsics_backup_20261013.npz" "升降内参旧备份，现行用 lift_camera_intrinsics.npz"
# 过期测距：会导致 claw_ahead 为负
if [[ -f "${CACHE}/target_range.json" ]]; then
  mv -f "${CACHE}/target_range.json" "${UNUSED}/target_range_stale_${STAMP}.json"
  echo "  target_range_stale_${STAMP}.json  — 过期双目缓存（姿态/目标已变，禁止再给 act/reach）" | tee -a "${NOTE}"
fi
rm -f /tmp/alohamini_target_range.json 2>/dev/null || true

echo "完成。说明见 ${NOTE}"
ls -la "${UNUSED}" | head -30
