#!/usr/bin/env python3
"""实验台动词原语：按 / 拨 / 拧 / 推 —— 覆盖面来自动词，不来自仪器名。

全部复用已有程序，本文件只做编排，不复制饲服/底盘实现：
- 到位：approach_touch（测距→底盘）+ lift_camera_to_left_view --stage approach
- 短推/按：爪尖前向小步 + Present_Current 限幅（LeftArmInterface）
- 拨：ID1 小偏航（或爪尖侧向小步）
- 拧：腕偏航/滚转小角（ID5）

调度用法：
  {"name":"act","verb":"press","target":"<控件名>"}
  {"name":"act","verb":"拧","target":"<旋钮名>","deg":15}
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# ── 动词表：别名 → 规范名；参数默认值共用一套管道 ─────────────────
# 打开/关闭 → press，并带瞄准意图（翘板开偏上、关偏下）
PRESS_INTENT_ALIASES: dict[str, str] = {
    "打开": "open",
    "开启": "open",
    "翻开": "open",
    "打开开关": "open",
    "开启开关": "open",
    "关闭": "close",
    "关上": "close",
    "关掉": "close",
    "关闭开关": "close",
}

# 光纤 POWER 翘板标准地标（调度 say 再简也强行写成这两句）
LANDMARK_POWER_ON = "绿色POWER翘板靠近ON可按区"
LANDMARK_POWER_OFF = "绿色POWER翘板靠近OFF可按区"

VERB_SPEC: dict[str, dict[str, Any]] = {
    "press": {
        "aliases": (
            "按",
            "按下",
            "按一下",
            "怼",
            "点按",
            "戳",
            "按下开关",
            "打开",
            "开启",
            "翻开",
            "打开开关",
            "关闭",
            "关上",
            "关掉",
            "关闭开关",
        ),
        # touch 到位后：先 seat 贴实，再 nudge 真正按动（与 _press_forward_up_now 一致）
        "pipeline": ("close_gripper", "reach", "touch", "seat_forward", "nudge_forward", "retract"),
        "nudge_m": 0.024,
        "seat_m": float(os.environ.get("ACT_SEAT_M", "0.020")),
        "press_up_m": 0.0,
        "retract_m": 0.005,
        "claw_clearance_m": 0.005,
        "max_current": int(os.environ.get("ACT_MAX_CURRENT", "320")),
        "contact_current": int(os.environ.get("ACT_CONTACT_CURRENT", "90")),
        "desc": "先闭合夹爪→靠近→贴合→只往前短按",
    },
    "push": {
        "aliases": ("推", "往前推", "顶", "推一下"),
        "pipeline": ("close_gripper", "reach", "touch", "nudge_forward", "retract"),
        "nudge_m": 0.015,
        "press_up_m": 0.003,
        "retract_m": 0.006,
        "claw_clearance_m": 0.005,
        "max_current": int(os.environ.get("ACT_MAX_CURRENT", "320")),
        "contact_current": int(os.environ.get("ACT_CONTACT_CURRENT", "100")),
        "desc": "先闭合夹爪→靠近→前推并略上抬",
    },
    "flip": {
        "aliases": ("拨", "拨动", "拨一下", "拨开", "拨过"),
        "pipeline": ("reach", "touch", "nudge_lateral", "retract"),
        "nudge_m": 0.010,
        "lateral_deg": 8.0,
        "retract_m": 0.004,
        "claw_clearance_m": 0.008,
        "max_current": int(os.environ.get("ACT_MAX_CURRENT", "280")),
        "desc": "贴靠后小幅侧向拨（拨杆/船型开关）",
    },
    "twist": {
        "aliases": ("拧", "旋转", "拧一下", "转动", "拧动"),
        "pipeline": ("reach", "touch", "twist_yaw"),
        "twist_deg": 20.0,
        "claw_clearance_m": 0.010,
        "max_current": int(os.environ.get("ACT_MAX_CURRENT", "300")),
        "desc": "贴靠后拧腕（旋钮）；默认 ID5 偏航",
    },
    "approach": {
        "aliases": ("靠近", "贴上", "贴靠", "凑近"),
        "pipeline": ("reach", "touch"),
        "claw_clearance_m": 0.005,
        "desc": "只到位贴靠，不发力",
    },
}

_ALIAS_TO_VERB: dict[str, str] = {}
for _canon, _spec in VERB_SPEC.items():
    _ALIAS_TO_VERB[_canon] = _canon
    for _a in _spec["aliases"]:
        _ALIAS_TO_VERB[_a] = _canon
        _ALIAS_TO_VERB[_a.lower()] = _canon


def normalize_verb(raw: str) -> str | None:
    text = str(raw or "").strip()
    if not text:
        return None
    if text in _ALIAS_TO_VERB:
        return _ALIAS_TO_VERB[text]
    lower = text.lower()
    if lower in _ALIAS_TO_VERB:
        return _ALIAS_TO_VERB[lower]
    for alias, canon in _ALIAS_TO_VERB.items():
        if alias and alias in text:
            return canon
    return None


def infer_press_intent(verb_raw: str = "", *, intent: str | None = None, target: str = "") -> str | None:
    """从 verb/intent/target 推断 open|close；无法判断则 None。"""
    if intent:
        t = str(intent).strip().lower()
        if t in {"open", "on", "打开", "开启", "翻开"}:
            return "open"
        if t in {"close", "off", "关闭", "关上", "关掉"}:
            return "close"
    raw = str(verb_raw or "").strip()
    if raw in PRESS_INTENT_ALIASES:
        return PRESS_INTENT_ALIASES[raw]
    for alias, val in PRESS_INTENT_ALIASES.items():
        if alias and alias in raw:
            return val
    text = str(target or "")
    if any(k in text for k in ("靠近ON", "ON可按", "上半可按", "打开", "开启", "翻开", "拨到ON")):
        return "open"
    if any(k in text for k in ("靠近OFF", "OFF可按", "下半可按", "关闭", "关上", "关掉", "拨到OFF")):
        return "close"
    return None


def _is_flat_button_task(text: str) -> bool:
    """平按/圆形/方按等：对准按钮本体中心，禁止当成翘板。"""
    t = str(text or "")
    return any(
        k in t
        for k in (
            "平按",
            "平底",
            "平面开关",
            "圆形按钮",
            "方按",
            "按钮本体",
            "按键本体",
            "不是翘板",
            "非翘板",
            "平的开关",
            "扁平",
            "本体中心",
        )
    )


def _is_power_rocker_task(text: str) -> bool:
    """仅在明确翘板/船型 POWER 时强制 ON/OFF 半区地标。

    不再把笼统的「光源+打开开关」一律当成翘板——平按新开关会误瞄 ON/OFF 字。
    """
    t = str(text or "")
    if _is_flat_button_task(t):
        return False
    if "翘板" in t or "船型" in t:
        return True
    tu = t.upper()
    if "绿色POWER翘板" in t or "绿色power翘板" in t.lower():
        return True
    if "POWER" in tu and ("ON可按" in tu or "OFF可按" in tu or "靠近ON" in tu or "靠近OFF" in tu):
        return True
    return False


def force_power_rocker_landmark(
    target: str = "",
    *,
    verb: str = "",
    intent: str | None = None,
    user_text: str = "",
) -> tuple[str, str | None]:
    """只推断开/关意图。地标保持调度写出的 target，不改成固定按钮或翘板。"""
    blob = f"{user_text} {target} {verb}".strip()
    intent_n = infer_press_intent(verb, intent=intent, target=blob)
    return str(target or "").strip(), intent_n


def apply_press_intent_env(intent: str | None) -> None:
    """写入 ACT_PRESS_INTENT，供双目绿瞄/框瞄读取。"""
    if intent in {"open", "close"}:
        os.environ["ACT_PRESS_INTENT"] = intent
    elif "ACT_PRESS_INTENT" in os.environ and not intent:
        # 未指定时不强清，便于脚本预设
        pass


def list_verbs() -> list[dict[str, Any]]:
    return [
        {
            "verb": name,
            "aliases": list(spec["aliases"]),
            "pipeline": list(spec["pipeline"]),
            "desc": spec.get("desc", ""),
        }
        for name, spec in VERB_SPEC.items()
    ]


def _pkill_lekiwi() -> None:
    subprocess.run(
        ["pkill", "-f", "lerobot.robots.alohamini.lekiwi_host"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(1.2)


def _hold_disconnect(arm: Any) -> None:
    """断总线但不关扭矩。任务中途换进程/步骤时必须用这个，禁止默认 disconnect。"""
    try:
        bus = getattr(arm, "bus", None)
        if bus is not None:
            bus.disconnect(disable_torque=False)
            if hasattr(arm, "torque_locked"):
                arm.torque_locked = True
            print("总线已断，扭矩保持。", flush=True)
            return
    except Exception as exc:
        print(f"hold_disconnect 警告：{exc}", flush=True)
    # 没有 bus 时绝不调用 arm.disconnect()（默认会关扭矩松开）


def _ensure_lekiwi_host() -> None:
    """动底盘前保证 lekiwi 在听；动臂用的 _pkill_lekiwi 会干掉它。"""
    script = REPO_ROOT / "scripts" / "_pi_start_lekiwi.sh"
    if not script.is_file():
        print("未找到 _pi_start_lekiwi.sh，跳过拉起 lekiwi", flush=True)
        return
    print("确保 lekiwi_host 运行中…", flush=True)
    subprocess.run(["bash", str(script)], cwd=str(REPO_ROOT), check=False)
    time.sleep(0.5)


def _preturn_id1(delta_deg: float) -> None:
    """只改 ID1。命令加在 Goal 上，ID2 持重偏置不动。"""
    from raise_and_wave_left_arm import LeftArmInterface
    from test_analytic_ibvs import LEFT_ARM_PORT

    _pkill_lekiwi()
    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    try:
        command = arm.get_joint_goals().astype(float)
        lo, hi = arm.joint_limits[0]
        command[0] = float(np.clip(float(command[0]) + float(delta_deg), lo + 2.0, hi - 2.0))
        arm.set_joint_positions(command)
        time.sleep(0.45)
    finally:
        _hold_disconnect(arm)


def _level_claw_before_chassis() -> None:
    """底盘前进前把 ID3 下翻到爪子水平。命令加在 Goal 上，ID2 持重偏置不动。"""
    from raise_and_wave_left_arm import LeftArmInterface
    from test_analytic_ibvs import LEFT_ARM_PORT
    from visual_approach import id3_goal_delta

    _pkill_lekiwi()
    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    try:
        present = arm.get_joint_positions().astype(float)
        # ID2/ID3/ID4 都绕 +Y，增大朝下。三者之和为 0 时，爪子处于模型中位的水平向前。
        pitch = float(present[1] + present[2] + present[3])
        delta = float(np.clip(-pitch, -30.0, 30.0))
        if abs(delta) < 1.0:
            print(f"爪子已接近水平（俯仰和 {pitch:+.1f}°），ID3 不再下翻", flush=True)
            return
        command = arm.get_joint_goals().astype(float)
        lo, hi = arm.joint_limits[2]
        command[2] = float(
            np.clip(float(command[2]) + id3_goal_delta(present, delta), lo + 2.0, hi - 2.0)
        )
        arm.set_joint_positions(command)
        print(
            f"底盘前 ID3 下翻 {delta:+.1f}°，使爪子水平（原俯仰和 {pitch:+.1f}°）",
            flush=True,
        )
        time.sleep(0.6)
    finally:
        _hold_disconnect(arm)


def _lift_id2_up(degrees: float = 10.0) -> None:
    """ID3 下翻之后，ID2 一次上抬。期望实测为负，Goal 基底加重力逆映射。"""
    from gravity_compensation import ShoulderLiftCompensator
    from raise_and_wave_left_arm import GRAVITY_MODEL_PATH, LeftArmInterface
    from test_analytic_ibvs import LEFT_ARM_PORT

    desired = -abs(float(degrees))
    if abs(desired) < 0.4:
        return
    if not GRAVITY_MODEL_PATH.exists():
        print(f"ID2 上抬未动：缺少重力模型 {GRAVITY_MODEL_PATH}", flush=True)
        return
    _pkill_lekiwi()
    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    try:
        present = arm.get_joint_positions().astype(float)
        command = arm.get_joint_goals().astype(float)
        corr = ShoulderLiftCompensator(GRAVITY_MODEL_PATH).inverse_goal_delta(present, desired)
        if not corr.get("action"):
            print(f"ID2 上抬未动：{corr.get('reason') or '逆映射拒绝'}", flush=True)
            return
        goal_delta = float(corr["goal_delta_deg"])
        predicted = float(corr.get("predicted_actual_deg") or 0.0)
        shortfall = desired - predicted
        if abs(shortfall) > 0.5:
            goal_delta += shortfall
        lo, hi = arm.joint_limits[1]
        command[1] = float(np.clip(float(command[1]) + goal_delta, lo + 2.0, hi - 2.0))
        arm.set_joint_positions(command)
        print(
            f"ID3 下翻后 ID2 一步上抬 {abs(desired):.0f}°（期望实测 {desired:+.1f}°，Goal {goal_delta:+.1f}°）",
            flush=True,
        )
        time.sleep(1.2)
    finally:
        _hold_disconnect(arm)


def _research_wrist(target: str) -> dict[str, Any]:
    """腕相机没看到时，按观察位重新寻找同一目标，再交给下一次锁定。"""
    script = REPO_ROOT / "lift_camera_to_left_view.py"
    cmd = [
        sys.executable,
        str(script),
        target,
        "--execute",
        "--auto-confirm",
        "--stage",
        "observe",
        "--observe-mode",
        "wrist7",
        "--return-holding",
        "--skip-lift-detect",
        "--wrist-target",
        target,
    ]
    print("腕相机没看到，重新寻找：" + " ".join(cmd), flush=True)
    completed = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    return {"ok": completed.returncode == 0, "returncode": completed.returncode}


def _step_reach(*, dry_run: bool, extra_m: float, target: str = "") -> dict[str, Any]:
    """复用 approach_touch：测距 → 底盘前进到臂可贴预算内。

    硬性：必须用「当前姿态 + 未过期测距」。拒用隔夜/错姿态的 target_range 缓存
   （否则会出现 claw_ahead 为负——目标被算到爪尖后面）。
    """
    from approach_touch import (
        execute_plan,
        plan_approach_touch,
    )
    from raise_and_wave_left_arm import LeftArmInterface
    from target_range import load_latest
    from test_analytic_ibvs import LEFT_ARM_PORT

    max_age = float(os.environ.get("ACT_RANGE_MAX_AGE_S", "180"))
    report = load_latest(max_age_s=max_age)
    if not report or report.get("target_id1_m") is None:
        return {
            "step": "reach",
            "ok": False,
            "error": (
                f"无可用测距缓存（需 {max_age:.0f}s 内的双目/交会结果）。"
                "请先对**当前开关地标**做 touch/approach 双目锁定，勿复用旧 target_range.json。"
            ),
            "cache": None,
        }

    _pkill_lekiwi()
    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    try:
        q_live = arm.get_joint_positions().astype(float)
    finally:
        _hold_disconnect(arm)

    q_cache = report.get("q_deg")
    if q_cache:
        q_c = np.asarray(q_cache, dtype=float).reshape(-1)
        n = min(4, len(q_c), len(q_live))
        pose_err = float(np.max(np.abs(q_live[:n] - q_c[:n]))) if n else 999.0
        if pose_err > float(os.environ.get("ACT_RANGE_POSE_MAX_ERR_DEG", "12")):
            return {
                "step": "reach",
                "ok": False,
                "error": (
                    f"测距缓存姿态与当前臂差 {pose_err:.1f}°（>阈值），拒绝使用。"
                    f"缓存 q≈{np.round(q_c[:4],1).tolist()} 当前≈{np.round(q_live[:4],1).tolist()}。"
                    "请对本帧开关重新双目测距后再 act。"
                ),
                "cache_updated_at": report.get("updated_at"),
                "pose_err_deg": pose_err,
            }

    landmark = str(target or "")
    meta = {
        "method": report.get("method"),
        "quality": report.get("quality"),
        "wrist_distance_m": report.get("wrist_distance_m"),
        "wrist_depth_m": report.get("wrist_depth_m"),
        "ray_residual_m": report.get("ray_residual_m"),
        "updated_at": report.get("updated_at"),
        "lift_uv": report.get("lift_uv"),
        "wrist_uv": report.get("wrist_uv"),
        "source": "target_range_cache_live_q",
        "soft_range": False,
    }
    # 贴合动作：爪尖前方大于 50mm 就让底盘靠近，走完再测，直到爪子够得到。
    ahead_max = float(os.environ.get("ACT_CLAW_AHEAD_MAX_M", "0.050"))
    os.environ.setdefault("APPROACH_TOUCH_CONFIRM", "DRIVE_FORWARD")
    rounds: list[dict[str, Any]] = []
    plan: dict[str, Any] = {}
    if not dry_run:
        _level_claw_before_chassis()
        _lift_id2_up(float(os.environ.get("ACT_ID2_LIFT_BEFORE_CHASSIS_DEG", "10")))
        from approach_touch import relock_stereo

        print("ID2 抬完后重新测距", flush=True)
        measured = relock_stereo(landmark)
        if not measured.get("ok"):
            return {
                "step": "reach",
                "ok": False,
                "error": f"抬完 ID2 后测距失败：{measured.get('error') or '未知'}",
                "rounds": rounds,
            }
        report = load_latest(max_age_s=max_age) or report
        arm = LeftArmInterface(port=LEFT_ARM_PORT)
        arm.connect()
        try:
            q_live = arm.get_joint_positions().astype(float)
        finally:
            _hold_disconnect(arm)
    for round_i in range(1, 5):
        report = load_latest(max_age_s=max_age) or report
        target_id1 = np.asarray(report["target_id1_m"], dtype=float).reshape(3)
        if round_i > 1:
            arm = LeftArmInterface(port=LEFT_ARM_PORT)
            arm.connect()
            try:
                q_live = arm.get_joint_positions().astype(float)
            finally:
                _hold_disconnect(arm)
        plan = plan_approach_touch(
            q_live,
            target_id1,
            chassis_extra_m=0.0,
            ahead_max_m=ahead_max,
            range_meta=meta,
        )
        ahead = float((plan.get("current") or {}).get("claw_ahead_m") or 0.0)
        print(
            f"贴合测距 第{round_i}次 爪尖前方={ahead*1000:.0f}mm "
            f"阈值={ahead_max*1000:.0f}mm",
            flush=True,
        )
        if ahead < -0.02:
            return {
                "step": "reach",
                "ok": False,
                "error": (
                    f"爪尖前方 ahead={ahead*1000:.0f}mm 为负：三维点相对当前爪尖在后方，"
                    "多半是旧缓存/错目标双目。已拒绝底盘前进；请重新双目锁定同一开关。"
                ),
                "plan": plan,
                "rounds": rounds,
            }
        if ahead <= ahead_max + 0.005:
            print(
                f"爪尖前方 {ahead*1000:.0f}mm 已在 {ahead_max*1000:.0f}mm 内，底盘不再靠近",
                flush=True,
            )
            if dry_run or not rounds:
                out = dict(plan)
                out["step"] = "reach"
                out["chassis_result"] = {"skipped": True, "reason": "ahead_within_threshold"}
                out["rounds"] = rounds
                return out
            return {"step": "reach", "ok": True, "plan": plan, "rounds": rounds}
        if dry_run:
            out = dict(plan)
            out["step"] = "reach"
            out["chassis_result"] = {"skipped": True, "reason": "dry-run"}
            out["rounds"] = rounds
            return out
        from approach_touch import id1_preaim_half_deg

        forward_m = max(0.0, ahead - ahead_max)
        preaim = id1_preaim_half_deg(float(q_live[0]), target_id1, forward_m)
        half = float(preaim["half_deg"])
        if abs(half) >= 0.4:
            _preturn_id1(half)
            q_live = q_live.copy()
            q_live[0] = float(q_live[0] + half)
            print(
                f"靠近前 ID1 预转 {half:+.1f}°"
                f"（开到阈值后对准还需 {preaim['full_deg']:+.1f}°，先走 25%）",
                flush=True,
            )
        done = execute_plan(plan, execute=True, target_name=landmark)
        rounds.append(done)
        chassis_result = done.get("chassis_result") or {}
        if chassis_result.get("skipped") and chassis_result.get("reason") == "delta≈0":
            return {"step": "reach", "ok": True, "plan": plan, "rounds": rounds}
        if done.get("ok") is not True:
            return {"step": "reach", "ok": False, "plan": plan, "rounds": rounds, **done}
        after = (done.get("stereo_after") or {}) if isinstance(done, dict) else {}
        if not after.get("ok"):
            return {
                "step": "reach",
                "ok": False,
                "error": "底盘靠近后双目重锁失败；停止本轮靠近，需重新观察并测距。",
                "stereo_after": after,
                "plan": plan,
                "rounds": rounds,
            }
        try:
            ahead_now = float(after.get("claw_ahead_m"))
        except (TypeError, ValueError, OverflowError):
            ahead_now = float("nan")
        if not np.isfinite(ahead_now):
            return {
                "step": "reach",
                "ok": False,
                "error": "底盘靠近后的双目结果缺少有效爪尖前方距离；停止本轮靠近。",
                "stereo_after": after,
                "plan": plan,
                "rounds": rounds,
            }
        if ahead_now <= ahead_max + 0.005:
            print(
                f"底盘后重新锁定 爪尖前方={ahead_now*1000:.0f}mm "
                f"已在 {ahead_max*1000:.0f}mm 内，直接开始靠近按压",
                flush=True,
            )
            return {"step": "reach", "ok": True, "plan": plan, "rounds": rounds}
        print(
            f"底盘后爪尖前方={ahead_now*1000:.0f}mm "
            f"仍大于 {ahead_max*1000:.0f}mm，不再粗居中，直接再靠近",
            flush=True,
        )
    return {
        "step": "reach",
        "ok": False,
        "error": f"底盘靠近 4 次后爪尖前方仍大于 {ahead_max*1000:.0f}mm",
        "plan": plan,
        "rounds": rounds,
    }


def _light_wrist_center(target: str) -> dict[str, Any]:
    """act 确认地标后的轻微腕上居中：水平还偏才动，只转一次 ID1，最多 2°。不动 ID3。"""
    from pathlib import Path as _Path

    from lift_camera_to_left_view import (
        LEFT_ARM_PORT,
        center_target_level,
        prepare_hold_pose,
    )
    from test_analytic_ibvs import CAMERA_DEVICE, CAMERA_HEIGHT, CAMERA_WIDTH, LeftArmInterface

    debug_dir = _Path("/tmp/lift_to_left_view_debug")
    debug_dir.mkdir(parents=True, exist_ok=True)
    arm = LeftArmInterface(LEFT_ARM_PORT)
    arm.connect()
    try:
        q, _ = prepare_hold_pose(arm.get_joint_positions().astype(float), arm.joint_limits)
        arm.lock_current_pose(q)
        print(f"轻微饲进（act 地标）：{target!r} 需要时只转一次 ID1，最多 2°", flush=True)
        q2, det, meta = center_target_level(
            arm,
            target=target or LANDMARK_POWER_ON,
            left_device=os.environ.get("CAMERA_DEVICE", CAMERA_DEVICE),
            width=int(os.environ.get("CAMERA_WIDTH", CAMERA_WIDTH)),
            height=int(os.environ.get("CAMERA_HEIGHT", CAMERA_HEIGHT)),
            debug_dir=debug_dir,
            arrive_px=80.0,
        )
        return {
            "ok": bool(det.get("found")),
            "detection": det,
            "meta": meta,
            "q_deg": q2.tolist() if hasattr(q2, "tolist") else list(q2),
        }
    finally:
        _hold_disconnect(arm)


def _step_touch(
    target: str,
    *,
    claw_clearance_m: float,
    dry_run: bool,
    bbox_px: list[Any] | None,
    stage: str = "approach",
) -> dict[str, Any]:
    """到位贴靠。

    已在观察位（stage=approach）且未关 ACT_USE_STEREO_APPROACH 时，走实机验证过的
    run_approach_from_here（双目锁定 + 饲进到爪尖相）。否则复用 lift_camera_to_left_view。
    """
    stage = stage if stage in {"observe", "approach", "both"} else "approach"
    use_stereo = (
        stage == "approach"
        and os.environ.get("ACT_USE_STEREO_APPROACH", "1").strip() not in {"0", "off", "false", "no"}
    )
    if use_stereo:
        script = REPO_ROOT / "scripts" / "run_approach_from_here.py"
        env = os.environ.copy()
        default_lm = (
            LANDMARK_POWER_OFF
            if (os.environ.get("ACT_PRESS_INTENT") or "").strip().lower() == "close"
            else LANDMARK_POWER_ON
        )
        env["ACT_STEREO_TARGET"] = env.get("ACT_STEREO_TARGET") or target or default_lm
        # 靠近目标面 = 5mm 空隙 + 5mm = 10mm；测到前方 < 15mm 即认定贴合，准备预按压。
        env["ACT_ARRIVE_AHEAD_M"] = "0.005"
        env["ACT_ACCEPT_STOP_AHEAD_M"] = "0.015"
        env.setdefault("ACT_REQUIRE_RANGE", "1")
        env.setdefault("ACT_FORCE_TIP_PHASE", "1")
        env.setdefault("ACT_CLAW_CLEARANCE_M", f"{claw_clearance_m:.4f}")
        env["ACT_NO_PRESS"] = "1"  # 按压由后续 seat/nudge 步负责
        env["ACT_LOCK_ONLY"] = "0"
        base_cmd = [sys.executable, "-u", str(script)]
        if dry_run:
            return {
                "step": "touch",
                "dry_run": True,
                "cmd": base_cmd,
                "skipped": True,
                "stage": stage,
                "via": "run_approach_from_here",
            }
        approach_out = Path(tempfile.mkdtemp(prefix="alohamini_approach_"))
        env["APPROACH_FROM_HERE_OUT"] = str(approach_out)
        _pkill_lekiwi()
        print("已在阈值内，直接开始靠近按压", flush=True)
        print("启动 touch（双目靠近）：" + " ".join(base_cmd), flush=True)
        completed = subprocess.run(base_cmd, cwd=str(REPO_ROOT), check=False, env=env)
        ahead_m = None
        report_success = False
        report_path = approach_out / "approach_report.json"
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report_success = report.get("success") is True
            raw_ahead = report.get("final_claw_ahead_m")
            if raw_ahead is not None and not isinstance(raw_ahead, bool):
                parsed_ahead = float(raw_ahead)
                if math.isfinite(parsed_ahead) and parsed_ahead >= 0.0:
                    ahead_m = parsed_ahead
        except Exception:
            ahead_m = None
            report_success = False
        ok = (
            completed.returncode == 0
            and report_success
            and ahead_m is not None
            and ahead_m <= 0.015
        )
        return {
            "step": "touch",
            "returncode": completed.returncode,
            "ok": ok,
            "cmd": base_cmd,
            "stage": stage,
            "via": "run_approach_from_here",
            "final_claw_ahead_m": ahead_m,
            "approach_report": str(report_path),
            "report_success": report_success,
        }

    script = REPO_ROOT / "lift_camera_to_left_view.py"
    max_steps = int(os.environ.get("ACT_APPROACH_MAX_STEPS", "20"))
    min_step = float(os.environ.get("ACT_APPROACH_MIN_STEP_DEG", "1.5"))
    base_cmd = [
        sys.executable,
        str(script),
        target or "目标",
        "--stage",
        stage,
        "--observe-mode",
        os.environ.get("ACT_OBSERVE_MODE", "wrist7"),
        "--claw-clearance-m",
        f"{claw_clearance_m:.4f}",
        "--approach-max-steps",
        str(max_steps),
        "--min-step-deg",
        f"{min_step:.3f}",
        "--return-holding",
    ]
    if bbox_px and len(bbox_px) >= 4:
        base_cmd.extend(["--initial-bbox", ",".join(str(int(v)) for v in bbox_px[:4])])
    if dry_run:
        return {"step": "touch", "dry_run": True, "cmd": base_cmd, "skipped": True, "stage": stage}
    _pkill_lekiwi()
    cmd = list(base_cmd)
    # 在 --stage 前插入 execute 标志
    cmd[3:3] = ["--execute", "--auto-confirm"]
    print("启动 touch：" + " ".join(cmd), flush=True)
    completed = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    return {
        "step": "touch",
        "returncode": completed.returncode,
        "ok": completed.returncode == 0,
        "cmd": cmd,
        "stage": stage,
        "via": "lift_camera_to_left_view",
    }


def _joint_currents(arm, joint_names: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for name in joint_names[:4]:
        try:
            # Dynamixel Present_Current 有符号；贴合力可能表现为负电流
            out[name] = abs(int(arm.read_raw_register("Present_Current", name)))
        except Exception:
            out[name] = -1
    return out


def _peak_current(currents: dict[str, int]) -> int:
    vals = [v for v in currents.values() if v >= 0]
    return max(vals) if vals else 0


def _id3_current(currents: dict[str, int], joint_names: list[str]) -> int:
    name = joint_names[2] if len(joint_names) > 2 else ""
    val = currents.get(name, -1)
    return int(val) if val is not None and val >= 0 else _peak_current(currents)


def _step_confirm_contact(
    *,
    contact_current: int,
    max_current: int,
    dry_run: bool,
    target: str = "",
    max_steps: int | None = None,
    step_m: float = 0.003,
) -> dict[str, Any]:
    """缓慢前探直到触到开关；不再用偏高的绝对电流阈值。

    判据（任一连续满足 hold 步即贴合）：
    1) ID3 |Present_Current| 相对空载基线抬升 ≥ ACT_CONTACT_DELTA（默认 28）
    2) 发角后 ID3/ID4 跟不住：|goal-实测| ≥ ACT_CONTACT_LAG_DEG（默认 1.2°）
       ——外力顶住时舵机到不了目标角，比死等 peak≥90 更贴近「已经贴上」。

    contact_current 仅作兼容上限提示；真正阈值改用相对抬升/跟丢。
    """
    del target
    if max_steps is None:
        max_steps = int(os.environ.get("ACT_CONTACT_MAX_STEPS", "40"))
    delta = int(os.environ.get("ACT_CONTACT_DELTA", "28"))
    hold_need = int(os.environ.get("ACT_CONTACT_HOLD_STEPS", "2"))
    lag_deg = float(os.environ.get("ACT_CONTACT_LAG_DEG", "1.2"))
    if dry_run:
        return {
            "step": "confirm_contact",
            "dry_run": True,
            "contact_delta": delta,
            "hold_steps": hold_need,
            "lag_deg": lag_deg,
            "max_steps": max_steps,
            "step_m": step_m,
            "legacy_contact_current": contact_current,
            "dq_sign": {"id3": "-forward", "id4": "+down"},
        }
    from raise_and_wave_left_arm import LeftArmInterface
    from test_analytic_ibvs import JOINT_NAMES, LEFT_ARM_PORT

    _pkill_lekiwi()
    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    try:
        # 空载基线：锁住后、尚未前探时读几次
        baseline_samples = []
        for _ in range(3):
            baseline_samples.append(_id3_current(_joint_currents(arm, JOINT_NAMES), JOINT_NAMES))
            time.sleep(0.08)
        baseline = int(sorted(baseline_samples)[len(baseline_samples) // 2])
        threshold = baseline + delta
        history = []
        contacted = False
        abort = None
        rise_streak = 0
        lag_streak = 0
        print(
            f"confirm_contact：前探 ID3−/ID4+，步长≈{step_m*1000:.0f}mm，最多 {max_steps} 步；"
            f"基线ID3={baseline} 抬升阈值≥{threshold}(+{delta}) 或 跟丢≥{lag_deg}°×{hold_need}；"
            f"过流≥{max_current}",
            flush=True,
        )
        for i in range(max_steps):
            scale = step_m / 0.005
            present = arm.get_joint_positions().astype(float)
            dq3 = -2.0 * scale
            dq4 = 2.0 * scale
            from visual_approach import id3_goal_delta

            dq3_cmd = id3_goal_delta(present, dq3)
            command = arm.get_joint_goals().astype(float)
            command[1] = float(command[1])
            command[0] = float(present[0])
            command[2] = float(present[2]) + dq3_cmd
            command[3] = float(present[3]) + dq4
            for extra_i in (4, 5, 6):
                command[extra_i] = float(present[extra_i])
            arm.set_joint_positions(command)
            time.sleep(0.35)
            measured = arm.get_joint_positions().astype(float)
            after = _joint_currents(arm, JOINT_NAMES)
            peak = _peak_current(after)
            id3_cur = _id3_current(after, JOINT_NAMES)
            err3 = abs(float(command[2] - measured[2]))
            err4 = abs(float(command[3] - measured[3]))
            rise_hit = id3_cur >= threshold
            lag_hit = err3 >= lag_deg or err4 >= lag_deg
            rise_streak = rise_streak + 1 if rise_hit else 0
            lag_streak = lag_streak + 1 if lag_hit else 0
            history.append(
                {
                    "step": i + 1,
                    "peak": peak,
                    "id3_current": id3_cur,
                    "baseline": baseline,
                    "threshold": threshold,
                    "err_deg": {"id3": err3, "id4": err4},
                    "rise_streak": rise_streak,
                    "lag_streak": lag_streak,
                    "dq_deg": {"id3": dq3, "id4": dq4},
                    "current": after,
                }
            )
            print(
                f"  探触步{i + 1}/{max_steps}: 期望ID3={dq3:+.2f}° Goal={dq3_cmd:+.2f}° dq4={dq4:+.2f}° "
                f"id3I={id3_cur}(≥{threshold}?) err3/4={err3:.2f}/{err4:.2f}° "
                f"rise={rise_streak} lag={lag_streak}",
                flush=True,
            )
            if peak >= max_current:
                command[2] -= 0.5 * dq3_cmd
                command[3] -= 0.5 * dq4
                arm.set_joint_positions(command)
                abort = f"探触电流过大 peak={peak} >= {max_current}"
                break
            if rise_streak >= hold_need or lag_streak >= hold_need:
                contacted = True
                why = []
                if rise_streak >= hold_need:
                    why.append(f"电流抬升 id3I={id3_cur}≥{threshold}")
                if lag_streak >= hold_need:
                    why.append(f"关节跟丢 err3/4={err3:.2f}/{err4:.2f}°")
                print(f"  已贴合（{'；'.join(why)}），准备上移后短按", flush=True)
                break
        note = (
            "已检测到贴合，可上移后短按"
            if contacted
            else (
                abort
                or f"探满 {len(history)} 步仍未贴合（抬升阈值 {threshold} / 跟丢 {lag_deg}°）"
            )
        )
        return {
            "step": "confirm_contact",
            "ok": contacted and abort is None,
            "contacted": contacted,
            "aborted": abort,
            "baseline_id3_current": baseline,
            "contact_threshold": threshold,
            "contact_delta": delta,
            "lag_deg": lag_deg,
            "history": history,
            "note": note,
        }
    finally:
        _hold_disconnect(arm)


def _step_nudge_up(
    *,
    distance_m: float,
    max_current: int,
    dry_run: bool,
) -> dict[str, Any]:
    """贴合后爪尖上移一小段（默认 3mm），再短按，避免顶在开关下沿。

    观察/靠近位附近：ID2 减小 ≈ 末端上抬；量级仍按 5mm↔2°。
    """
    distance_m = abs(float(distance_m))
    if dry_run:
        return {
            "step": "nudge_up",
            "dry_run": True,
            "distance_m": distance_m,
            "max_current": max_current,
        }
    from raise_and_wave_left_arm import LeftArmInterface
    from test_analytic_ibvs import JOINT_NAMES, LEFT_ARM_PORT

    _pkill_lekiwi()
    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    try:
        scale = distance_m / 0.005
        dq2 = -2.0 * scale
        before = _joint_currents(arm, JOINT_NAMES)
        command = arm.get_joint_goals().astype(float)
        command[1] += dq2
        lo, hi = arm.joint_limits[1]
        command[1] = float(np.clip(command[1], lo, hi))
        print(f"nudge_up：dq2={dq2:+.2f}° dist_up={distance_m:.3f}m", flush=True)
        arm.set_joint_positions(command)
        time.sleep(0.35)
        after = _joint_currents(arm, JOINT_NAMES)
        peak = _peak_current(after)
        aborted = None
        if peak >= max_current:
            command[1] -= 0.5 * dq2
            command[1] = float(np.clip(command[1], lo, hi))
            arm.set_joint_positions(command)
            aborted = f"Present_Current peak={peak} >= {max_current}"
        return {
            "step": "nudge_up",
            "ok": aborted is None,
            "aborted": aborted,
            "dq_deg": {"id2": dq2},
            "current": after,
            "before_current": before,
            "distance_m": distance_m,
            "peak": peak,
        }
    finally:
        _hold_disconnect(arm)


def _step_close_gripper(*, dry_run: bool) -> dict[str, Any]:
    """按/推前闭合夹爪，使左右末端重叠（接触点取左半爪/重叠尖）。

    目标角取模型标定闭合角 GRIPPER_CLOSED_DEG（实测约 −21.3°）。
    """
    from lerobot.cerebellum.robot_model import AlohaMiniRobotModel

    target_deg = float(AlohaMiniRobotModel.GRIPPER_CLOSED_DEG)
    if dry_run:
        return {
            "step": "close_gripper",
            "dry_run": True,
            "target_deg": target_deg,
            "ok": True,
        }
    from raise_and_wave_left_arm import LeftArmInterface
    from test_analytic_ibvs import JOINT_NAMES, LEFT_ARM_PORT

    _pkill_lekiwi()
    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    try:
        grip_name = "arm_left_gripper"
        grip_i = list(JOINT_NAMES).index(grip_name)
        before = float(arm.get_joint_position(grip_name))
        lo, hi = arm.joint_limits[grip_i]
        goal_deg = float(np.clip(target_deg, lo, hi))
        # 已接近闭合：不写总线，避免无意义打扰其余舵机
        if abs(before - goal_deg) < 0.4:
            print(
                f"close_gripper：已闭合 {before:.1f}°≈{goal_deg:.1f}°，跳过写 Goal",
                flush=True,
            )
            return {
                "step": "close_gripper",
                "ok": True,
                "before_deg": before,
                "after_deg": before,
                "target_deg": target_deg,
                "skipped": True,
            }
        print(
            f"close_gripper：仅写夹爪 {before:.1f}° → {goal_deg:.1f}° "
            f"(标定闭合 {target_deg:.1f}°，不 sync 全臂)",
            flush=True,
        )
        arm.set_joint_position(grip_name, goal_deg)
        time.sleep(0.55)
        after = float(arm.get_joint_position(grip_name))
        return {
            "step": "close_gripper",
            "ok": True,
            "before_deg": before,
            "after_deg": after,
            "target_deg": target_deg,
            "skipped": False,
        }
    finally:
        _hold_disconnect(arm)


def _step_seat_forward(*, distance_m: float, dry_run: bool) -> dict[str, Any]:
    """贴合后先再前顶一截贴实，再交给 nudge 真正按动。只走 ID3−/ID4+，不动 ID2。"""
    distance_m = abs(float(distance_m))
    out = _step_nudge_forward(
        distance_m=distance_m,
        max_current=10_000,
        dry_run=dry_run,
        up_m=0.0,
    )
    if isinstance(out, dict):
        out = dict(out)
        out["step"] = "seat_forward"
        out["seat_m"] = distance_m
    return out


def _step_nudge_forward(
    *,
    distance_m: float,
    max_current: int,
    dry_run: bool,
    up_m: float = 0.0,
) -> dict[str, Any]:
    """沿爪尖前向短推/回退；可选同时上抬（按开关时略上发力）。

    前向：ID3− / ID4+；上抬：额外 ID4−（实测腕上抬为负，不动 ID2）。
    distance_m<0 时反向回退（不上抬）。
    """
    sign = 1.0 if distance_m >= 0 else -1.0
    distance_m = abs(float(distance_m))
    up_m = abs(float(up_m)) if sign > 0 else 0.0
    if dry_run:
        return {
            "step": "nudge_forward",
            "dry_run": True,
            "distance_m": sign * distance_m,
            "up_m": up_m,
            "max_current": max_current,
        }
    from raise_and_wave_left_arm import LeftArmInterface
    from test_analytic_ibvs import JOINT_NAMES, LEFT_ARM_PORT

    _pkill_lekiwi()
    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    try:
        # 5mm ↔ ID3-2° / ID4+2° 前推；上抬 5mm ↔ ID4−2°（2026-10-12 实机确认）
        scale_fwd = distance_m / 0.005
        scale_up = up_m / 0.005 if up_m > 1e-6 else 0.0
        dq3 = sign * (-2.0) * scale_fwd
        dq4_fwd = sign * (2.0) * scale_fwd
        dq4_up = -2.0 * scale_up if sign > 0 else 0.0
        dq4 = dq4_fwd + dq4_up
        before = _joint_currents(arm, JOINT_NAMES)
        q0 = arm.get_joint_positions().astype(float)
        from visual_approach import id3_goal_delta

        dq3_cmd = id3_goal_delta(q0, dq3)
        command = arm.get_joint_goals().astype(float)
        id2_goal = float(command[1])
        command[2] = float(np.clip(float(q0[2]) + dq3_cmd, *arm.joint_limits[2]))
        command[3] = float(np.clip(command[3] + dq4, *arm.joint_limits[3]))
        print(
            f"nudge_forward：期望ID3={dq3:+.2f}° Goal={dq3_cmd:+.2f}° dq4={dq4:+.2f}° "
            f"(fwd={dq4_fwd:+.2f}+up={dq4_up:+.2f}) ID2不变 "
            f"dist={sign*distance_m:.3f}m up={up_m:.3f}m",
            flush=True,
        )
        arm.set_joint_positions(command)
        time.sleep(0.45)
        after = _joint_currents(arm, JOINT_NAMES)
        peak = _peak_current(after)
        aborted = None
        if peak >= max_current:
            command[2] -= 0.5 * dq3_cmd
            command[3] -= 0.5 * dq4
            arm.set_joint_positions(command)
            aborted = f"Present_Current peak={peak} >= {max_current}"
        q1 = arm.get_joint_positions().astype(float)
        g1 = arm.get_joint_goals().astype(float)
        return {
            "step": "nudge_forward",
            "ok": aborted is None,
            "aborted": aborted,
            "dq_deg": {
                "id2": 0.0,
                "id3": dq3,
                "id4": dq4,
                "id4_fwd": dq4_fwd,
                "id4_up": dq4_up,
            },
            "id2_goal_delta": float(g1[1] - id2_goal),
            "id2_present_delta": float(q1[1] - q0[1]),
            "current": after,
            "before_current": before,
            "distance_m": sign * distance_m,
            "up_m": up_m,
            "peak": peak,
        }
    finally:
        _hold_disconnect(arm)


def _step_nudge_lateral(*, deg: float, max_current: int, dry_run: bool) -> dict[str, Any]:
    """侧向拨：复用 ID1 小角度（raise/wave 同款 set_joint_positions）。"""
    if dry_run:
        return {"step": "nudge_lateral", "dry_run": True, "deg": deg, "max_current": max_current}
    from raise_and_wave_left_arm import LeftArmInterface
    from test_analytic_ibvs import JOINT_NAMES, LEFT_ARM_PORT

    _pkill_lekiwi()
    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    try:
        command = arm.get_joint_goals().astype(float)
        command[0] = float(command[0] + deg)
        before = _joint_currents(arm, JOINT_NAMES)
        arm.set_joint_positions(command)
        time.sleep(0.4)
        after = _joint_currents(arm, JOINT_NAMES)
        peak = _peak_current(after)
        aborted = None
        if peak >= max_current:
            command[0] = float(command[0] - 0.5 * deg)
            arm.set_joint_positions(command)
            aborted = f"Present_Current peak={peak} >= {max_current}"
        return {
            "step": "nudge_lateral",
            "ok": aborted is None,
            "aborted": aborted,
            "deg": deg,
            "current": after,
            "before_current": before,
        }
    finally:
        _hold_disconnect(arm)


def _step_twist_yaw(*, deg: float, max_current: int, dry_run: bool) -> dict[str, Any]:
    """拧：默认动 ID5（腕偏航），与现有 JOINT_NAMES 一致。"""
    if dry_run:
        return {"step": "twist_yaw", "dry_run": True, "deg": deg, "max_current": max_current}
    from raise_and_wave_left_arm import LeftArmInterface
    from test_analytic_ibvs import JOINT_NAMES, LEFT_ARM_PORT

    _pkill_lekiwi()
    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    try:
        command = arm.get_joint_goals().astype(float)
        idx = 4 if len(command) > 4 else 0
        command[idx] = float(command[idx] + deg)
        before = _joint_currents(arm, JOINT_NAMES)
        arm.set_joint_positions(command)
        time.sleep(0.45)
        after = _joint_currents(arm, JOINT_NAMES)
        peak = _peak_current(after)
        aborted = None
        if peak >= max_current:
            command[idx] = float(command[idx] - 0.5 * deg)
            arm.set_joint_positions(command)
            aborted = f"Present_Current peak={peak} >= {max_current}"
        return {
            "step": "twist_yaw",
            "ok": aborted is None,
            "aborted": aborted,
            "deg": deg,
            "joint_index": idx,
            "current": after,
            "before_current": before,
        }
    finally:
        _hold_disconnect(arm)


def _step_retract(*, distance_m: float, dry_run: bool) -> dict[str, Any]:
    """按/推后略回退，避免一直顶着。"""
    out = _step_nudge_forward(
        distance_m=-abs(distance_m),
        max_current=10_000,
        dry_run=dry_run,
    )
    out["step"] = "retract"
    return out


def run_verb(
    verb: str,
    *,
    target: str = "",
    dry_run: bool = True,
    bbox_px: list[Any] | None = None,
    nudge_m: float | None = None,
    twist_deg: float | None = None,
    lateral_deg: float | None = None,
    chassis_extra_m: float = 0.02,
    touch_stage: str | None = None,
    intent: str | None = None,
    user_text: str = "",
    pre_effect_observer: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """执行一个动词原语管道。默认 dry_run=True。"""
    canon = normalize_verb(verb)
    if canon is None:
        return {
            "ok": False,
            "error": f"未知动词 {verb!r}",
            "known": list_verbs(),
        }
    target, press_intent = force_power_rocker_landmark(
        target, verb=verb, intent=intent, user_text=user_text
    )
    if canon == "press":
        apply_press_intent_env(press_intent)
    spec = VERB_SPEC[canon]
    params = {
        "nudge_m": float(nudge_m if nudge_m is not None else spec.get("nudge_m", 0.008)),
        "seat_m": float(spec.get("seat_m", float(os.environ.get("ACT_SEAT_M", "0.010")))),
        "press_up_m": float(spec.get("press_up_m", 0.0)),
        "back_m": float(spec.get("back_m", 0.005)),
        "up_m": float(spec.get("up_m", 0.003)),
        "retract_m": float(spec.get("retract_m", 0.004)),
        "claw_clearance_m": float(spec.get("claw_clearance_m", 0.005)),
        "max_current": int(spec.get("max_current", 280)),
        "contact_current": int(spec.get("contact_current", 90)),
        "twist_deg": float(twist_deg if twist_deg is not None else spec.get("twist_deg", 20.0)),
        "lateral_deg": float(
            lateral_deg if lateral_deg is not None else spec.get("lateral_deg", 8.0)
        ),
        "intent": press_intent,
    }
    if os.environ.get("ACT_UP_M", "").strip():
        params["up_m"] = float(os.environ["ACT_UP_M"])
    if os.environ.get("ACT_BACK_M", "").strip():
        params["back_m"] = float(os.environ["ACT_BACK_M"])
    if os.environ.get("ACT_PRESS_UP_M", "").strip() and canon != "press":
        params["press_up_m"] = float(os.environ["ACT_PRESS_UP_M"])
    if os.environ.get("ACT_NUDGE_M", "").strip():
        params["nudge_m"] = float(os.environ["ACT_NUDGE_M"])
    if os.environ.get("ACT_SEAT_M", "").strip():
        params["seat_m"] = float(os.environ["ACT_SEAT_M"])
    if os.environ.get("ACT_CHASSIS_EXTRA_M", "").strip():
        chassis_extra_m = float(os.environ["ACT_CHASSIS_EXTRA_M"])
    stage = touch_stage or os.environ.get("ACT_TOUCH_STAGE", "both")
    report: dict[str, Any] = {
        "ok": True,
        "skill": "act",
        "verb": canon,
        "verb_raw": verb,
        "target": target,
        "intent": press_intent,
        "dry_run": dry_run,
        "params": params,
        "pipeline": list(spec["pipeline"]),
        "touch_stage": stage,
        "steps": [],
    }
    effect_steps = {"seat_forward", "nudge_forward", "nudge_lateral", "twist_yaw"}
    effect_verbs = {"press", "push", "flip", "twist"}
    if not dry_run and canon in effect_verbs and pre_effect_observer is None:
        report.update(
            {
                "ok": False,
                "stopped_at": "pre_effect_capture",
                "error": "真实按压/拨动/旋拧必须先取得操作前视觉基准帧；请通过 LabQaAgent 执行",
            }
        )
        return report
    before_effect_captured = False
    for name in spec["pipeline"]:
        if (
            not dry_run
            and not before_effect_captured
            and name in effect_steps
            and pre_effect_observer is not None
        ):
            capture = pre_effect_observer()
            if not isinstance(capture, dict) or capture.get("ok") is not True:
                report["ok"] = False
                report["stopped_at"] = "pre_effect_capture"
                report["error"] = (
                    str(capture.get("error") or "操作前复核画面不可用")
                    if isinstance(capture, dict)
                    else "操作前复核画面不可用"
                )
                report["steps"].append({"step": "pre_effect_capture", **(capture if isinstance(capture, dict) else {})})
                break
            jpeg = capture.get("jpeg")
            try:
                frame_age_s = float(capture.get("frame_age_s"))
                max_frame_age_s = float(os.environ.get("ACT_REVIEW_MAX_FRAME_AGE_S", "8"))
            except (TypeError, ValueError):
                frame_age_s = math.inf
                max_frame_age_s = -1.0
            if (
                not isinstance(jpeg, (bytes, bytearray))
                or not jpeg
                or not capture.get("camera")
                or not math.isfinite(frame_age_s)
                or frame_age_s < 0
                or not math.isfinite(max_frame_age_s)
                or max_frame_age_s < 0
                or frame_age_s > max_frame_age_s
            ):
                report["ok"] = False
                report["stopped_at"] = "pre_effect_capture"
                report["error"] = "操作前观察必须提供摄像头、非空图像和有效的新鲜帧龄；已停止目标状态改变动作"
                report["steps"].append(
                    {
                        "step": "pre_effect_capture",
                        "ok": False,
                        "camera": capture.get("camera"),
                        "frame_age_s": frame_age_s if math.isfinite(frame_age_s) else None,
                        "image_bytes": len(jpeg) if isinstance(jpeg, (bytes, bytearray)) else 0,
                    }
                )
                break
            before_effect_captured = True
            report["pre_effect_capture"] = {
                key: value for key, value in capture.items() if key != "jpeg"
            }
        if name == "reach":
            if os.environ.get("ACT_SKIP_REACH", "").strip() == "1":
                step = {
                    "step": "reach",
                    "skipped": True,
                    "reason": "ACT_SKIP_REACH=1（底盘已就位，不前进）",
                    "ok": True,
                }
            else:
                step = _step_reach(dry_run=dry_run, extra_m=chassis_extra_m, target=target)
        elif name == "touch":
            if os.environ.get("ACT_SKIP_TOUCH", "").strip() == "1":
                step = {
                    "step": "touch",
                    "skipped": True,
                    "reason": "ACT_SKIP_TOUCH=1（臂已在开关前，不跑观察/IBVS，避免后撤）",
                    "ok": True,
                    "stage": stage,
                }
            else:
                step = _step_touch(
                    target,
                    claw_clearance_m=params["claw_clearance_m"],
                    dry_run=dry_run,
                    bbox_px=bbox_px,
                    stage=stage,
                )
                ahead_left = step.get("final_claw_ahead_m") if isinstance(step, dict) else None
                if ahead_left is not None:
                    gap = max(0.0, float(ahead_left) - float(params["claw_clearance_m"]))
                    seat = float(np.clip(gap, 0.004, 0.020))
                    if canon == "press":
                        seat *= 2.0
                    params["seat_m"] = seat
                    print(
                        f"前方还剩 {float(ahead_left)*1000:.0f}mm，"
                        f"先预按压前进 {params['seat_m']*1000:.0f}mm，"
                        f"再按压 {float(params['nudge_m'])*1000:.0f}mm",
                        flush=True,
                    )
        elif name == "confirm_contact":
            # 保留兼容；press/push 已不再走贴合判定
            step = _step_confirm_contact(
                contact_current=int(params["contact_current"]),
                max_current=int(params["max_current"]),
                dry_run=dry_run,
                target=target,
            )
            if not dry_run and not step.get("contacted"):
                report["ok"] = False
                report["stopped_at"] = name
                report["steps"].append(step)
                report["error"] = step.get("note") or "未贴合，取消按压"
                break
        elif name == "close_gripper":
            step = _step_close_gripper(dry_run=dry_run)
        elif name == "nudge_back":
            step = _step_nudge_forward(
                distance_m=-abs(params["back_m"]),
                max_current=params["max_current"],
                dry_run=dry_run,
            )
            if isinstance(step, dict):
                step = dict(step)
                step["step"] = "nudge_back"
        elif name == "nudge_up":
            step = _step_nudge_up(
                distance_m=params["up_m"],
                max_current=params["max_current"],
                dry_run=dry_run,
            )
        elif name == "seat_forward":
            step = _step_seat_forward(
                distance_m=float(params.get("seat_m") or 0.010),
                dry_run=dry_run,
            )
        elif name == "nudge_forward":
            step = _step_nudge_forward(
                distance_m=params["nudge_m"],
                max_current=params["max_current"],
                dry_run=dry_run,
                up_m=float(params.get("press_up_m") or 0.0),
            )
        elif name == "nudge_lateral":
            step = _step_nudge_lateral(
                deg=params["lateral_deg"],
                max_current=params["max_current"],
                dry_run=dry_run,
            )
        elif name == "twist_yaw":
            step = _step_twist_yaw(
                deg=params["twist_deg"],
                max_current=params["max_current"],
                dry_run=dry_run,
            )
        elif name == "retract":
            step = _step_retract(distance_m=params["retract_m"], dry_run=dry_run)
        else:
            step = {"step": name, "ok": False, "error": "未知管道步"}
        report["steps"].append(step)
        if step.get("ok") is False and not dry_run:
            report["ok"] = False
            report["stopped_at"] = name
            break
    return report


def main() -> int:
    import argparse

    p = argparse.ArgumentParser(description="实验台动词原语（默认 dry-run）")
    p.add_argument("verb", nargs="?", help="按/拨/拧/推/靠近 或 press/flip/twist/push")
    p.add_argument("--target", default="", help="对象名（给 touch 阶段视觉用）")
    p.add_argument("--execute", action="store_true", help="真实运动")
    p.add_argument("--list", action="store_true", help="列出动词")
    p.add_argument("--nudge-m", type=float, default=None)
    p.add_argument("--twist-deg", type=float, default=None)
    p.add_argument("--output", type=Path, default=Path("/tmp/lab_verb_plan.json"))
    args = p.parse_args()
    if args.list or not args.verb:
        text = json.dumps(list_verbs(), ensure_ascii=False, indent=2)
        print(text)
        args.output.write_text(text + "\n", encoding="utf-8")
        return 0
    report = run_verb(
        args.verb,
        target=args.target,
        dry_run=not args.execute,
        nudge_m=args.nudge_m,
        twist_deg=args.twist_deg,
    )
    text = json.dumps(report, ensure_ascii=False, indent=2)
    args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report.get("ok", True) else 2


if __name__ == "__main__":
    raise SystemExit(main())
