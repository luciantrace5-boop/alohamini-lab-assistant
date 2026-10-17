#!/usr/bin/env bash
# 直接展示 skill：跳过 AI / 观察 / IBVS；从前姿态缓慢前探贴合 → 短按 → 回退。
# 前提：人手把爪摆到开关前方（腕相机能看见即可），不要从远处再搜。
set -euo pipefail
ROOT=/mnt/sda2/embodied_intelligence/AlohaMini_7-20_deployable_project/lerobot_alohamini_lite
cd "$ROOT"
export PYTHONPATH=.:src
export ACT_SKIP_REACH=1
export ACT_SKIP_TOUCH=1
export ACT_CONTACT_MAX_STEPS=40

pkill -f '[l]ab_qa_agent.py' 2>/dev/null || true
pkill -f '[l]ift_camera_to_left_view.py' 2>/dev/null || true
pkill -f '[l]erobot.robots.alohamini.lekiwi_host' 2>/dev/null || true
sleep 1

echo "=== skills（爪尖贴合相在 touch 内切换）=== "
echo "  1. reach          SKIP"
echo "  2. touch/IBVS     光轴靠近 → 近距爪尖相"
echo "  3. nudge_forward  短按约12mm并略上抬"
echo "  4. retract        回退"
echo "=== START $(date +%H:%M:%S) ==="

.venv/bin/python -u -m lab.verbs 按 --target '光纤光源开关' --execute 2>&1 | tee /tmp/lab_contact_skill.log
echo "EXIT:${PIPESTATUS[0]}"
echo "=== END $(date +%H:%M:%S) ==="
