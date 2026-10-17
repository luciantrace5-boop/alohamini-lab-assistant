#!/usr/bin/env bash
# 临时挂上最新升降内参+base 测试标定，跑靠近+按开关，结束后还原旧文件。
set -euo pipefail
cd ~/lerobot_alohamini_lite

LIVE_K="$HOME/.cache/lerobot/lift_camera_intrinsics.npz"
LIVE_BASE="$HOME/.config/alohamini/lift_camera_base_calibration.json"
NEW_K="$HOME/lift_intrinsics_new.npz"
NEW_BASE="$HOME/lift_base_test_newk80.json"
STAMP="$(date +%Y%m%d_%H%M%S)"
BAK_DIR="$HOME/calib_bak_run_${STAMP}"
OUT_DIR="/tmp/newcalib_press_${STAMP}"
mkdir -p "$BAK_DIR" "$OUT_DIR"

if [[ ! -f "$NEW_K" ]]; then
  echo "ERROR: missing $NEW_K"
  exit 1
fi
if [[ ! -f "$NEW_BASE" ]]; then
  echo "ERROR: missing $NEW_BASE"
  exit 1
fi

cp -a "$LIVE_K" "$BAK_DIR/lift_camera_intrinsics.npz"
cp -a "$LIVE_BASE" "$BAK_DIR/lift_camera_base_calibration.json"
cp -a "$NEW_K" "$LIVE_K"
cp -a "$NEW_BASE" "$LIVE_BASE"
echo "已挂上新标定。备份在 $BAK_DIR"
python3 - << PY
import json, numpy as np
from pathlib import Path
home = Path.home()
K = np.load(home/".cache/lerobot/lift_camera_intrinsics.npz")["K"]
base = json.loads((home/".config/alohamini/lift_camera_base_calibration.json").read_text())
T = np.asarray(base["T_base_lift_camera"], float)
hand = np.load(home/".cache/lerobot/hand_eye_calibration.npz")["T_cam2ee"]
print("lift_K fx/fy/cx/cy", [round(float(x),1) for x in (K[0,0],K[1,1],K[0,2],K[1,2])])
print("lift_base_t_mm", (T[:3,3]*1000).round(1).tolist(), "rms", base.get("stereo_rms_px"))
print("handeye_t_mm", (np.asarray(hand,float)[:3,3]*1000).round(1).tolist())
PY

restore() {
  cp -a "$BAK_DIR/lift_camera_intrinsics.npz" "$LIVE_K"
  cp -a "$BAK_DIR/lift_camera_base_calibration.json" "$LIVE_BASE"
  echo "已还原旧标定。"
}
trap restore EXIT

export ACT_NO_PRESS=0
export ACT_LOCK_ONLY=0
unset ACT_NO_PRESS || true

# 全程日志
LOG="$OUT_DIR/full.log"
set +e
bash scripts/_pi_run_open_switch_now.sh 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
set -e

# 汇总距离与锁定
python3 - << PY
import json, re
from pathlib import Path
out = Path("$OUT_DIR")
log = (out / "full.log").read_text(encoding="utf-8", errors="replace")
summary = {
    "exit_code": $rc,
    "calib_backup": "$BAK_DIR",
    "used": {
        "lift_k": "$NEW_K",
        "lift_base": "$NEW_BASE",
        "handeye": "live 80mm translation, rotation unchanged",
    },
    "stereo_lock_success": None,
    "lock_notes": [],
    "distances_mm": [],
    "approach_exit": None,
    "press_exit": None,
}
for m in re.finditer(r"APPROACH_EXIT:(\d+)", log):
    summary["approach_exit"] = int(m.group(1))
for m in re.finditer(r"PRESS_EXIT:(\d+)", log):
    summary["press_exit"] = int(m.group(1))

# lock meta
meta_path = Path("/tmp/approach_from_here/lock_meta.json")
if meta_path.exists():
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    summary["lock_meta"] = {
        k: meta.get(k)
        for k in (
            "ok", "method", "claw_dist_m", "claw_ahead_m",
            "wrist_uv", "lift_uv", "target_id1_m", "error", "reason",
        )
        if k in meta or True
    }
    summary["stereo_lock_success"] = bool(meta.get("ok", True)) and "error" not in str(meta.get("error") or "")
else:
    summary["lock_notes"].append("no lock_meta.json")

# scrape step distances from log
pat = re.compile(
    r"(?:step\s*=?\s*(\d+).*?)?(?:前方|ahead)[=:]?\s*([-+]?\d+(?:\.\d+)?)\s*mm|"
    r"claw_dist=(\d+)mm ahead=(\d+)mm|"
    r"直线距离\s+(\d+)mm|"
    r"深度Z\s+(\d+)mm.*?直线距离\s+(\d+)mm|"
    r"ahead[= ]+([-+]?\d+(?:\.\d+)?)mm",
    re.I,
)
# simpler line-based scrape
for line in log.splitlines():
    if any(k in line for k in ("前方", "ahead", "claw_dist", "直线距离", "深度Z", "双目", "锁定", "stereo", "lock", "拒", "失败", "成功")):
        summary["distances_mm"].append(line.strip()[:240])

# approach report if any
for p in (
    Path("/tmp/approach_from_here/approach_report.json"),
    Path("/tmp/stereo_pair_now/approach_report.json"),
    Path("/tmp/press_from_here/press_report.json"),
):
    if p.exists():
        try:
            summary[p.name] = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            summary[p.name] = {"read_error": str(exc)}

(out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({
    "summary": str(out / "summary.json"),
    "log": str(out / "full.log"),
    "stereo_lock_success": summary["stereo_lock_success"],
    "approach_exit": summary["approach_exit"],
    "press_exit": summary["press_exit"],
    "n_distance_lines": len(summary["distances_mm"]),
}, ensure_ascii=False, indent=2))
PY

# 拷贝关键产物
cp -a /tmp/approach_from_here "$OUT_DIR/approach_from_here" 2>/dev/null || true
cp -a /tmp/press_from_here "$OUT_DIR/press_from_here" 2>/dev/null || true
cp -a /tmp/press_open_approach.log "$OUT_DIR/" 2>/dev/null || true
cp -a /tmp/press_open_nudge.log "$OUT_DIR/" 2>/dev/null || true
echo "OUT=$OUT_DIR"
exit "$rc"
