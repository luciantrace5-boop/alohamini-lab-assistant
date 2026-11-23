#!/usr/bin/env python3
"""实验台问答调度：模型只出 JSON 技能信封，程序执行并回传结果。

技能：look / detect / show / point / search / act / adjust_view / center_view / range / knowledge / done。
每轮调度前自动抓升降+腕最新帧并附给模型（不经 skill、不另开一轮问答）。
look/show 仅作兼容；日常看图不必再调。接触类动作用 act（按/拨/拧/推），不要为仪器写专用脚本。
search 在用户明确说「找 / 帮我打开（需先找）」时执行（胸前相机原地环顾；没找到才分段沿通道前进）。
目标偏边时用 center_view 收到升降视野中部；高度用 adjust_view，由画面规则驱动，不要猜毫米。
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import select
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from chassis_forward import chassis_forward
from chassis_yaw import chassis_yaw, ensure_lekiwi_host, stop_lekiwi_host

_FULL_LOG = Path(os.environ.get("LAB_QA_FULL_LOG", "/tmp/lab_qa_full.log"))


def _detail_log(text: str) -> None:
    """完整日志只写文件，不进互动界面。"""
    line = text if str(text).endswith("\n") else str(text) + "\n"
    try:
        with _FULL_LOG.open("a", encoding="utf-8") as handle:
            handle.write(line)
    except OSError:
        pass


def _skill_status(name: str, result: dict[str, Any], seconds: float) -> str:
    """互动界面用的一行现状：成败、找到没有、停在哪。"""
    if not isinstance(result, dict):
        return f"技能 {name} {seconds:.1f}s"
    ok = result.get("ok")
    head = f"技能 {name} {seconds:.1f}s {'成功' if ok else '失败'}"
    target = result.get("target")
    if target:
        head += f" 目标={target}"
    if name == "range":
        lift_m = result.get("lift_distance_m")
        ahead_m = result.get("ahead_m")
        if lift_m is not None:
            head += f" 升降={float(lift_m)*1000:.0f}mm"
        if ahead_m is not None:
            head += f" ahead={float(ahead_m)*1000:.0f}mm"
        if result.get("wrist_missing"):
            head += " 腕相机没看到"
    if name == "knowledge":
        answer = str(result.get("answer") or "")
        head += f" 查到={len(answer)}字" if answer else " 无内容"
    if name == "search":
        head += f" 找到={bool(result.get('found'))}"
        if result.get("yaw_deg") is not None:
            head += f" 朝向={result.get('yaw_deg')}°"
        if result.get("pixel_center"):
            head += f" 像素={result.get('pixel_center')}"
        center = result.get("auto_center") or {}
        if isinstance(center, dict) and center:
            if center.get("centered"):
                head += " 已到画面中心"
            elif center.get("error"):
                head += f" 居中失败：{center.get('error')}"
            else:
                head += " 还没到画面正中"
    err = result.get("error")
    note = result.get("note")
    if err:
        head += f" 错误：{err}"
    elif note and name != "search":
        head += f" {note}"
    elif note and name == "search":
        head += f" {note}"
    return head
from lab.lift_axis_nudge import (
    nudge_direction,
    suggest_direction_from_bbox,
    suggest_yaw_from_bbox,
)
from lab.verbs import run_verb
from lift_target_observer import (
    _match_knob_in_column,
    _normalize_detection,
    _normalize_knob_column,
    _vision_chat,
    _vision_request,
    _vision_request_knob_column,
)
from vision_scene_analyzer import capture_jpeg, jpeg_brightness

PROJECT_DIR = Path(__file__).resolve().parent
# 按 USB 序列号固定，避免 /dev/videoN 随插拔顺序漂移
LIFT_DEVICE = os.environ.get(
    "LIFT_CAMERA_DEVICE",
    "/dev/v4l/by-id/usb-170428-_Integrated_Webcam_HD-video-index0",
)
WRIST_DEVICE = os.environ.get(
    "CAMERA_DEVICE",
    "/dev/v4l/by-id/usb-KD-231023-J_Integrated_Webcam_HD-video-index0",
)
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
MAX_TURNS = 10
MAX_SEARCH = int(os.environ.get("MAX_SEARCH", "2"))
FIND_HINT = re.compile(
    r"帮我找|去找|找一下|找一找|帮忙找|帮我打开|帮我开启|打开光纤|开启光纤|找到并打开"
)
# 明确要求动手开/关/按（多轮里只有这类才允许 act）
# 避免「帮我找…开关」误触；需带动手意图（帮我打开 / 打开吧 / 请打开…）
OPEN_ACT_HINT = re.compile(
    r"(帮我|请|麻烦|直接)?(把.{0,24})?(打开|开启|关闭|关掉)|"
    r"(打开|开启|关闭|关掉)(吧|一下|开关|它|这个|那个|电源|光纤)|"
    r"按一下|按下|帮我按|帮我开|帮我关|拧一下|拨一下|"
    r"找到并打开|打开光纤|开启光纤"
)
PART_HINT = re.compile(r"旋钮|按键|按钮|开关|端子|插孔|翘板")
KNOB_COLUMN_HINT = re.compile(r"旋钮|端子|插孔|COARSE|FINE|粗调|细调|电压|电流")
BUTTON_SWITCH_HINT = re.compile(r"按钮|按键|开关|翘板|POWER|可按区|可按")


def user_wants_act(text: str) -> bool:
    return bool(OPEN_ACT_HINT.search(str(text or "")))


USER_AFFIRM_TARGET = re.compile(
    r"就是(这个|它|这台|目标|我说的)|这就是|就是目标|"
    r"对[，, ]*就是|没错|是这个|你认错了|你看错了|我确认|确认就是|这个就是"
)


def say_asks_user(say: str) -> bool:
    """调度 say 在向用户提问时，必须把话筒交回，不能再自动开下一轮技能。"""
    text = str(say or "").strip()
    if not text:
        return False
    if "？" in text or "?" in text:
        return True
    return bool(re.search(r"(吗|呢)[。！!]?$", text))


def _is_knob_column_target(name: str) -> bool:
    """电压/电流旋钮列第二段；电源按钮不算旋钮。"""
    t = name or ""
    if BUTTON_SWITCH_HINT.search(t) and "旋钮" not in t:
        return False
    return bool(KNOB_COLUMN_HINT.search(t))


def _is_button_switch_target(name: str) -> bool:
    t = name or ""
    if _looks_like_blue_knob(t):
        return False
    return bool(BUTTON_SWITCH_HINT.search(t))


def _skill_followup_hint(user_text: str) -> str:
    del user_text
    return (
        "是否动手由你决定，程序不再拦截 act。"
        "要 act 时，同一轮必须先发 range 测距，测距成功后再 act。"
        "range 的 target 用你自己认定的控件名，程序不替你改地标。"
        "腕相机没看到或测距失败：先 point 或 search，不要盲目前探。\n"
    )


def _session_state_hint(agent: "LabQaAgent") -> str:
    """多轮续聊：把已找到缓存/观察位状态写进调度上下文，避免 AI 因本帧抖动失忆。"""
    bits: list[str] = []
    if agent.observe_ready:
        bits.append(f"observe_ready=true parent={agent.observe_parent!r}")
        wt = getattr(agent, "wrist_search_target", "") or ""
        if wt:
            bits.append(f"腕已对准精确地标={wt!r}（act 优先用此，禁止改蓝旋钮）")
    else:
        bits.append("observe_ready=false（腕近景观察位尚未成功）")
    err = getattr(agent, "last_observe_error", "") or ""
    if err:
        bits.append(f"上次观察位失败：{err}")
    cached = []
    for query, det in (agent.detections or {}).items():
        if not isinstance(det, dict) or not det.get("found"):
            continue
        cached.append(
            f"{query!r} cam={det.get('camera')} side={det.get('side')} "
            f"px={det.get('pixel_center')}"
        )
    if cached:
        bits.append("本会话曾找到：" + "；".join(cached))
        bits.append(
            "本帧若再次 detect 失败，只能说「当前视野暂时看不到」，"
            "禁止说「没找到过/升降台没有目标」；应 search/center 恢复后继续任务。"
        )
    else:
        bits.append("本会话尚无成功检测缓存")
    affirmed = getattr(agent, "user_target_affirmation", "") or ""
    if affirmed:
        bits.append(
            f"用户已明确确认目标={affirmed!r}。"
            "定位器再说不是时，你有权不采信：detect 带 hint 与 trust_user=true，"
            "程序会改由调度模型出框。"
        )
    return "[会话状态] " + " | ".join(bits)
PLAN_PATH = Path("/tmp/lift_to_left_view_plan.json")
WRIST_AFTER = Path("/tmp/lift_to_left_view_debug/left_after_observe.jpg")
# 两颗相似旋钮中心距小于此像素，或 IoU 过大，视为分不清。
PART_MIN_SEP_PX = float(os.environ.get("PART_MIN_SEP_PX", "55"))
PART_MAX_IOU = float(os.environ.get("PART_MAX_IOU", "0.25"))
# 底盘 search：先左转完 0/30/60/90，再回到 0 看右边 -30/-60/-90。单步 30°。
SEARCH_YAW_WAYPOINTS_DEG = (0.0, 30.0, 60.0, 90.0, 0.0, -30.0, -60.0, -90.0)
SEARCH_MAX_YAW_DEG = float(os.environ.get("SEARCH_MAX_YAW_DEG", "90"))
SEARCH_STEP_DEG = float(os.environ.get("SEARCH_STEP_DEG", "30"))
SEARCH_FORWARD_STEP_M = min(0.20, max(0.05, float(os.environ.get("SEARCH_FORWARD_STEP_M", "0.12"))))
SEARCH_FORWARD_MAX_STEPS = min(6, max(0, int(os.environ.get("SEARCH_FORWARD_MAX_STEPS", "4"))))
SEARCH_FORWARD_VEL_MPS = min(0.08, max(0.04, float(os.environ.get("SEARCH_FORWARD_VEL_MPS", "0.06"))))
SEARCH_APPROACH_MAX_STEPS = min(6, max(0, int(os.environ.get("SEARCH_APPROACH_MAX_STEPS", "4"))))
SEARCH_APPROACH_STOP_HEIGHT_PX = max(80, int(os.environ.get("SEARCH_APPROACH_STOP_HEIGHT_PX", "120")))
SEARCH_APPROACH_STOP_BOTTOM_PX = min(470, max(350, int(os.environ.get("SEARCH_APPROACH_STOP_BOTTOM_PX", "410"))))
SEARCH_PATH_CLEAR_CONFIDENCE = min(1.0, max(0.5, float(os.environ.get("SEARCH_PATH_CLEAR_CONFIDENCE", "0.75"))))
SEARCH_BEHIND_RE = re.compile(r"身后|背后|后面|后边|你后面|在后面")
SEARCH_MIN_CONF = float(os.environ.get("SEARCH_MIN_CONF", "0.70"))
# 升降台画面已居中后，底盘再额外偏航（度）：正=左转。center_view 固定再向右转 8°。
CHASSIS_YAW_BIAS_DEG = float(os.environ.get("CHASSIS_YAW_BIAS_DEG", "-8"))
SEARCH_AUTO_CENTER = os.environ.get("SEARCH_AUTO_CENTER", "1").strip() not in {
    "0",
    "false",
    "no",
    "off",
}
LIVE_IMAGE_DETAIL = os.environ.get("LIVE_IMAGE_DETAIL", "high")
AUTO_LIVE_VIEWS = os.environ.get("LAB_QA_AUTO_LIVE_VIEWS", "1").strip() != "0"

SYSTEM_PROMPT = """你是实验台具身助教的调度器。根据用户原话、本轮实时画面和技能回传，决定下一步。
认不出仪器、控件或用户在问设备事实时，用 knowledge 查知识库，再根据回传回答。知识库是你的资料工具，不是动作步骤。
只输出一个 JSON 对象，不要 Markdown，不要解释：
{
  "say": "给用户听的中文，可空字符串",
  "skills": [{"name": "look|detect|show|point|search|act|adjust_view|center_view|range|knowledge|done", ...}]
}

画面：
- 每一轮决策前，程序已自动附带升降台(lift)与腕部(wrist)最新照片，并写明亮度。
- 禁止为了「看一眼」再调用 look 或 show（会空转、浪费轮次）。直接根据附带图片理解现场。
- look/show 仅兼容旧逻辑；调用也不再单独回传照片。

推荐总流程（用户要找并打开光纤光源开关时按此编排，顺序硬性）：
A. 看本轮附带的 lift + wrist 两张图：谁看不见目标，就必须先解决「让它看见」。
   · 升降台没看到：search。程序只在 search 开始时打开底盘服务，转到画面中心后才关闭，中间不要再开关。
     先左转完 0°、30°、60°、90°，再回到 0° 转右边 -30°、-60°、-90°。看到后朝目标在画面里的那一侧再转 15°，搜索到此结束。画面正中由你在 search 之后自己加 center_view。
     用户明确说目标在身后/后面/背后：程序先转 180° 再按同样四档搜。
     四档都没找到：程序转回原朝向。这时 say 问「是不是在我身后？」且 skills 只能是 done，禁止马上再 search。
   · 腕相机没看到：必须 point 整机观察位（程序会动臂把腕相机转过去），禁止跳过 point 直接 act。
   · point 观察位连续失败：禁止同一轮空转反复 point；say 说明后 done，把话筒交回用户。
   · 测距缓存按任务隔离：新任务禁止读旧 target_range；须对本任务开关重新双目后再 act。
   · 两个都没看到：先 search/center_view 让升降看见，再 point 让腕看见。
   · 双目测距需要 lift∩wrist 同时看见同一目标；缺一侧就禁止进入靠测距的 act 贴近。
B. 升降台**已经**看到整机：禁止再 search、禁止无故转底盘、**禁止再 adjust_view 动升降柱**。
   腕只看到面板顶边/开关没进画面：直接 point 精确开关（先摆到固定观察位，再按画面微调并扫 ID7），不要动升降台舵机。
   只有升降画面里目标真贴顶/贴底（相机高度不够）才允许 adjust_view/center_view。
   不要反问用户「要不要调整」；用户要打开就直接 point。
C. point 观察位（腕相机必看得到才算成功）。程序内动作顺序固定：
   ① 你根据画面决定要锁的控件，point/range/act 都用这个名字，程序不改写成固定地标；
   ② 把左臂摆到固定观察位；升降画面偏上则 ID2 略抬，偏下则 ID3 略往下翻，然后看一眼；没看到先扫 ID7；
   ③ 腕相机按你锁定的控件去找，找到后轻居中；两边取色块重心做双目。
   你 point 整机或你认定的控件即可；成功后由你决定是否 act。
D. 开关是什么、该按哪里，由你看画面判断。程序不规定「打开电源必须按红色按钮」。
   你认出哪个控件是开关，就把那个控件写成锁定目标。
E. act 前必须先 range 测距。act 内再用这次距离决定要不要底盘靠近，然后爪尖相靠近 → seat → 短按。
   腕相机看不到目标时先 point 或 search，不要盲目前探。

技能参数（target/objects 必须来自用户原话或 detect/point 回传，禁止编造、禁止复用本提示里的占位写法）：
- detect: {"name":"detect","objects":["<整机或部件名>"],"camera":"lift|wrist","hint":"<你看到的外观和位置，可选>","trust_user":false}。只回框，不回照片。默认用 lift；观察位近景用 wrist。用户已确认目标后 trust_user=true，并用 hint 帮助定位器。
- point: {"name":"point","target":"<整机名>"}；第二段可用 target="<印刷字或部件名>"。
- range: {"name":"range","target":"<要测的地标>"}。
  双目重新锁定并测距，不移动底盘。act 之前必须先调用，同一轮里放在 act 前面。
  按你认定的控件测距。程序不把目标改写成「红色按钮」。
  回传升降距离和爪尖前方距离。腕相机没看到则失败，先 point 或 search 再测。
- knowledge: {"name":"knowledge","question":"<要查的设备或操作问题>"}。
  查阿里云知识库。认不出开关、仪器型号、面板含义，或用户在问设备事实时先调用。
  本轮 say 留空。下一轮用回传的 answer 回答；库里没有的不要编。
  要不要动手、按哪一个，仍由你看画面决定。
- act: {"name":"act","verb":"按|打开|关闭|拨|拧|推|靠近","target":"<地标描述>","intent":"open|close|可选"}。
  动词覆盖动作类型，不是仪器名。可选 nudge_m / deg / intent。程序会走到位→贴靠→贴实→短推/拨/拧（电流限幅）。
  **target 用你看画面后认定的控件**。程序按这个名字锁定和测距，不另换成红色按钮或翘板。
- adjust_view: {"name":"adjust_view","direction":"up|down|auto","target":"<可选>","delta_mm":25}。
  只挪升降柱（相机高度），不改底盘。auto=按升降画面目标框竖直位置决定升/降。
- center_view: {"name":"center_view","target":"<整机或地标>"}。
  把目标收到升降台画面中部：先 auto 升降，再必要时底盘原地小偏航。找到目标后、point/act 前优先用。
- search: {"name":"search","target":"<用户要找的整机名>"}
- done: {"name":"done"}
- look / show: 兼容保留，日常不要用。

硬规则：
1. 已有本轮实时画面时，直接 detect，不要先 look；不要先 point。
2. 「哪个是 / 在哪 / 画面中有没有」且没有「帮我找/去找/找一下/帮我打开」：只用当前附带画面。没有就 say 没看见，禁止 search。detect 已够。
3. 「帮我找一下 / 去找 / 找一找 / 帮我打开光纤…」：
   升降没有 → 先 search + center_view；腕没有 → 再 point（ID4抬尖→ID3小臂竖直→ID7扫）。
   禁止升降没有就 point；禁止腕没有就 act。search=底盘停-看-判转向+升降高度遍历；找到就停。
4. 一句里多个物体要分别处理。用户明确要指的那个才 point；只是问「有没有」的物体只写进 say，不要 search。
5. 同一轮 skills 按顺序执行。若还缺信息，可再输出一轮（下一轮会再附新照片）。可同轮 center_view 再 point。
6. 准备把话筒交回用户时输出 done，并在 say 里用中文说清现状/下一步建议。say 里不要写 JSON。
   你有明确疑问、需要用户选择或确认时（问号、二选一、要不要、是不是）：
   say 写清问题，skills 只能是 [{"name":"done"}]。
   禁止问完还 point/act/search/detect。程序会停下来等用户下一句，不会自己再循环。
   看不清、同一动作失败、或拿不准下一步时，不要说「请稍等」然后重复同一技能；改成问用户并 done。
7. 没收到 detect 且 found=true 之前，say 里禁止说物体在左/中/右或具体位置。
8. 实时画面 meta 里 too_dark=true：say 说明现场太暗看不清，禁止 point，直接 done。
9. 本轮 skills 里还有 detect 或 knowledge 时，say 必须是空字符串（等结果回来再答）。
10. 面板部件：
   · 电压/电流旋钮：两段式（先 point 整机，再 point 旋钮名走旋钮列）。
   · 电源开关：你从画面判断控件后，point 整机或直接 point 该控件；observe 成功后由你决定是否 act。
     不要用旋钮列去找电源开关。
11. 不依赖画面、也不依赖设备资料就能答的话，不要空转技能。设备事实先 knowledge。只问整机在哪时，point 整机即可，不必进入第二段。
12. 用户要按/打开/关闭/拨/拧/推某个控件：
   detect（看 lift+wrist）→ 缺 lift 则 search → center_view → 缺 wrist 则 point → range 测距成功后再 act。
   禁止没 range 就 act；禁止未完成观察位（腕仍看不见）就 act；禁止发明仪器专用 skill 名。
   「打开/开启」用 verb=打开 或 intent=open；「关闭/关掉」用 verb=关闭 或 intent=close。
   打开哪一个控件由你看画面决定，写进 target。程序不会改成「必须按红色按钮」。
13. 升降高度：仅当升降画面目标贴顶/贴底才 adjust_view(auto)/center_view。
   升降已见整机、只是腕视角差 → 只 point，禁止 adjust_view。不要连续狂调升降柱。
14. 双目交会：act 靠测距前，say/技能编排必须保证 lift 与 wrist 都能看到目标；
    任一相机看不到就先 search 或 point，不要盲目前探。
    测距 target 用你锁定的那个控件名。不要让定位器去框旁边的印刷字或显示屏。
15. 多轮对话意图分流（硬性）：
   · 是否 act 由你决定，程序不再因为用户没说「打开/关闭」就拦截。
   · 每次 act 之前必须先 range。没测距不要 act。
   · 用户只说「找/看看/在哪」时，找到后可以 say 汇报并提问，也可以在 range 成功后自己 act。
   · 上一轮已找到、本轮要动手：
     禁止说「从没找到/升降台没有目标」——应承认此前已找到。
     若本帧 live detect 丢失（常见于观察位失败后臂挡视野/看地）：say 说明「刚才找到过，当前视野丢了」，
     再 search/center_view 恢复升降视野，然后补完成 point，再 act。不要假装第一次找。
     若 observe 已成功且缓存仍在：不要无故重新 search，直接确认地标后 act。
16. 定位器（detect / 观察位 VLM）可能把目标认成别的，或说「不是目标」。你看实时画面，可以不采信它：
   · 你认为画面里就是用户要的，定位器说不是：先 say 问用户「画面里这个是不是你要的？」并 done，等用户回复。
   · 用户明确说「就是这个 / 就是目标 / 你认错了」之后：你有权相信用户。下一轮 detect 带
     hint（你看到的外观和大概位置）和 trust_user=true。
     程序会把你的描述喂给定位器；定位器仍否定时，改用你自己出框，以你和用户为准。
   · 用户还没确认时，不要把定位器的否定改成 found。
"""


def _json_object(value: str) -> dict[str, Any]:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", value, re.DOTALL)
    candidate = fenced.group(1) if fenced else value
    match = re.search(r"\{.*\}", candidate, re.DOTALL)
    if match:
        candidate = match.group(0)
    result = json.loads(candidate)
    if not isinstance(result, dict):
        raise ValueError("模型没有返回 JSON 对象")
    return result


def _scheduler_model() -> str:
    """调度读图模型。默认可强于定位用的 VISION_MODEL。"""
    return (
        os.environ.get("LAB_QA_SCHEDULER_MODEL")
        or os.environ.get("VISION_SCHEDULER_MODEL")
        or os.environ.get("VISION_MODEL")
        or ""
    )


def _chat_call(messages: list[dict[str, Any]]) -> dict[str, Any]:
    url = os.environ.get("VISION_API_URL", "").rstrip("/")
    key = os.environ.get("VISION_API_KEY", "")
    model = _scheduler_model()
    if not url or not key or not model:
        raise RuntimeError("请先 source ~/.config/alohamini/vision.env")
    endpoint = url if url.endswith("/chat/completions") else f"{url}/chat/completions"
    # Qwen3.5 等默认思考模式会拖到几十秒；调度要秒级，默认关闭。
    enable_thinking = os.environ.get("LAB_QA_ENABLE_THINKING", "").strip() == "1"
    print(f"调度模型：{model}", file=sys.stderr)
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 700,
        "stream": False,
        "messages": messages,
        "enable_thinking": enable_thinking,
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=float(os.environ.get("VISION_API_TIMEOUT", "120"))) as response:
            api_result = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"调度 API 请求失败: {exc}") from exc
    message = api_result["choices"][0]["message"]
    content = message.get("content")
    if content in (None, ""):
        content = message.get("reasoning_content") or ""
    if isinstance(content, list):
        content = "".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
    return _json_object(str(content))


def _retry_line_ready() -> str | None:
    """调度等待时看一眼键盘。没有整行就返回 None。"""
    if not sys.stdin.isatty():
        return None
    try:
        ready, _, _ = select.select([sys.stdin], [], [], 0.25)
    except (OSError, ValueError):
        return None
    if not ready:
        return None
    raw = sys.stdin.buffer.readline()
    for enc in ("utf-8", "gbk", "cp936", "gb18030"):
        try:
            return raw.decode(enc).strip()
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace").strip()


def _chat(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """请求调度模型。等待时输入 r 回车，放弃这次请求并重新调度。"""
    while True:
        box: dict[str, Any] = {}

        def run() -> None:
            try:
                box["ok"] = _chat_call(messages)
            except Exception as exc:
                box["err"] = exc

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        print("调度中。觉得 API 超时就输入 r 回车，重新调度。", flush=True)
        retry = False
        if not sys.stdin.isatty():
            worker.join()
        while worker.is_alive():
            line = _retry_line_ready()
            if line is None:
                continue
            if line.lower() in {"r", "/retry", "retry"}:
                print("已放弃这次调度请求，重新调度。", flush=True)
                retry = True
                break
            if line:
                print("仍在等这次调度。输入 r 回车才重新调度。", flush=True)
        if retry:
            continue
        worker.join(timeout=1.0)
        if "err" in box:
            raise box["err"]
        if "ok" in box:
            return box["ok"]
        raise RuntimeError("调度没有返回结果")


def _scheduler_localize(
    jpeg: bytes,
    target: str,
    *,
    hint: str = "",
    user_affirmation: str = "",
) -> dict[str, Any]:
    """定位器否定后，用调度模型自己出框。用户已确认时不得再判成不是目标。"""
    url = os.environ.get("VISION_API_URL", "").rstrip("/")
    key = os.environ.get("VISION_API_KEY", "")
    model = _scheduler_model()
    if not url or not key or not model:
        raise RuntimeError("请先 source ~/.config/alohamini/vision.env")
    endpoint = url if url.endswith("/chat/completions") else f"{url}/chat/completions"
    prompt = f"""你是实验台调度视觉模型，负责在定位器认错时亲自框出目标。
目标：{target!r}
你之前看到的：{hint or "无补充"}
用户原话确认：{user_affirmation or "无"}
只输出 JSON，不要 Markdown：
{{"found":true,"label":"...","confidence":0.0,"bbox_norm":[left,top,right,bottom],"reason":"..."}}
bbox_norm 为 0..1000。框住用户要的那一个物体或控件，不要框整张桌子。
若用户已确认、且画面里确实有该物体：不要因型号犹豫而 found=false。
画面里根本没有该物体时仍 found=false，不要硬框背景。"""
    print(f"定位器未接受目标，改由调度模型出框：{model}", file=sys.stderr)
    return _vision_chat(endpoint, key, model, prompt, jpeg, max_tokens=400)


def _side_word(u: float, width: int) -> str:
    if u < width / 3:
        return "左边"
    if u > width * 2 / 3:
        return "右边"
    return "中间"


def _is_part_target(name: str) -> bool:
    return bool(PART_HINT.search(name or ""))


def _looks_like_blue_knob(name: str) -> bool:
    t = name or ""
    if any(k in t for k in ("按钮", "翘板", "POWER", "电源开关")):
        return False
    return any(k in t for k in ("蓝色", "蓝圆", "亮度旋钮", "电压旋钮", "调节旋钮"))


def _heuristic_wrist_target(parent: str, user_text: str) -> str | None:
    """不替调度决定按哪个控件。"""
    del parent, user_text
    return None


def _resolve_precise_wrist_target(
    *,
    parent: str,
    requested: str,
    user_text: str,
    lift_jpeg: bytes | None,
) -> dict[str, Any]:
    """升降看到整机后、腕扫前：确定腕相机要找的精确控件名。"""
    # 用户/调度已点名具体可按部件 → 直接用（拦蓝旋钮）
    if _is_part_target(requested) and not _looks_like_blue_knob(requested):
        if any(k in requested for k in ("按钮", "翘板", "开关", "可按", "POWER", "按键")):
            return {
                "wrist_target": requested.strip(),
                "source": "requested",
                "reason": "point 已指定部件",
            }

    fallback = _heuristic_wrist_target(parent, user_text)
    if not lift_jpeg:
        if fallback:
            return {
                "wrist_target": fallback,
                "source": "heuristic",
                "reason": "无升降图，用任务兜底地标",
            }
        return {
            "wrist_target": parent,
            "source": "parent",
            "reason": "无升降图且无兜底，腕仍搜整机名",
        }

    url = os.environ.get("VISION_API_URL", "").rstrip("/")
    key = os.environ.get("VISION_API_KEY", "")
    model = (
        os.environ.get("LAB_QA_SCHEDULER_MODEL")
        or os.environ.get("VISION_SCHEDULER_MODEL")
        or os.environ.get("VISION_MODEL")
        or ""
    )
    if not url or not key or not model:
        if fallback:
            return {"wrist_target": fallback, "source": "heuristic", "reason": "无 API，兜底"}
        return {"wrist_target": parent, "source": "parent", "reason": "无 API"}

    endpoint = url if url.endswith("/chat/completions") else f"{url}/chat/completions"
    prompt = f"""实验室升降台广角图。整机名：{parent!r}。用户原话：{user_text!r}。
任务：在动腕相机之前，给出腕相机应搜索的精确控件中文名（一个）。
根据画面判断用户要操作的那个控件，不要套固定答案。
wrist_target 必须短、可框选。
只输出 JSON：
{{"wrist_target":"...","act_landmark":"...","kind":"control","reason":"..."}}"""
    b64 = base64.b64encode(lift_jpeg).decode("ascii")
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 220,
        "stream": False,
        "enable_thinking": False,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64}",
                            "detail": "high",
                        },
                    },
                ],
            }
        ],
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        print(f"精确腕目标·问VL model={model} parent={parent!r}", file=sys.stderr)
        with urllib.request.urlopen(
            request, timeout=float(os.environ.get("VISION_API_TIMEOUT", "90"))
        ) as response:
            api_result = json.loads(response.read().decode("utf-8"))
        message = api_result["choices"][0]["message"]
        content = message.get("content") or message.get("reasoning_content") or ""
        if isinstance(content, list):
            content = "".join(
                str(item.get("text", "")) for item in content if isinstance(item, dict)
            )
        parsed = _json_object(str(content))
        wrist = str(parsed.get("wrist_target") or "").strip()
        if not wrist or _looks_like_blue_knob(wrist):
            raise RuntimeError(f"VL 腕目标无效/蓝旋钮: {wrist!r}")
        out = {
            "wrist_target": wrist,
            "act_landmark": str(parsed.get("act_landmark") or wrist).strip(),
            "kind": parsed.get("kind"),
            "reason": parsed.get("reason"),
            "source": "vlm",
        }
        print(
            f"精确腕目标·VL → {wrist!r} kind={out.get('kind')} ({out.get('reason')})",
            file=sys.stderr,
        )
        return out
    except Exception as exc:
        print(f"精确腕目标·VL失败：{exc}；改用兜底", file=sys.stderr)
        if fallback:
            return {
                "wrist_target": fallback,
                "source": "heuristic",
                "reason": f"VL失败: {exc}",
            }
        return {
            "wrist_target": parent,
            "source": "parent",
            "reason": f"VL失败且无兜底: {exc}",
        }


def _sibling_part_names(target: str) -> list[str]:
    """相似旋钮对照名：用来检查两框是否几乎重合。"""
    pairs = [
        ("电压粗调旋钮", "电压细调旋钮"),
        ("电流粗调旋钮", "电流细调旋钮"),
        ("VOLTAGE COARSE", "VOLTAGE FINE"),
        ("CURRENT COARSE", "CURRENT FINE"),
    ]
    text = (target or "").upper()
    out: list[str] = []
    for a, b in pairs:
        a_u, b_u = a.upper(), b.upper()
        if a in target or a_u in text:
            out.append(b)
        if b in target or b_u in text:
            out.append(a)
    uniq = []
    for name in out:
        if name != target and name not in uniq:
            uniq.append(name)
    return uniq


def _infer_parent_name(part: str, detections: dict[str, dict[str, Any]]) -> str | None:
    """部件对应的整机名：优先用已检出的非部件，否则按常见面板启发式。"""
    for query, det in detections.items():
        if det.get("found") and not _is_part_target(query):
            return str(query)
    text = (part or "").upper()
    if any(k in part for k in ("电压", "电流", "旋钮")) or any(
        k in text for k in ("VOLTAGE", "CURRENT", "COARSE", "FINE")
    ):
        return "电源"
    return None


def _center_distance(a: dict[str, Any], b: dict[str, Any]) -> float | None:
    ca = a.get("pixel_center")
    cb = b.get("pixel_center")
    if not (isinstance(ca, list) and isinstance(cb, list) and len(ca) >= 2 and len(cb) >= 2):
        return None
    return ((float(ca[0]) - float(cb[0])) ** 2 + (float(ca[1]) - float(cb[1])) ** 2) ** 0.5


def _bbox_iou(a: dict[str, Any], b: dict[str, Any]) -> float | None:
    ba = a.get("bbox_px")
    bb = b.get("bbox_px")
    if not (isinstance(ba, list) and isinstance(bb, list) and len(ba) == 4 and len(bb) == 4):
        return None
    ax0, ay0, ax1, ay1 = [float(v) for v in ba]
    bx0, by0, bx1, by1 = [float(v) for v in bb]
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    if union <= 0:
        return None
    return inter / union


class LabQaAgent:
    def __init__(
        self,
        *,
        lift_device: str,
        wrist_device: str,
        width: int,
        height: int,
        execute_point: bool,
        allow_search: bool,
    ) -> None:
        self.lift_device = lift_device
        self.wrist_device = wrist_device
        self.width = width
        self.height = height
        self.execute_point = execute_point
        self.allow_search = allow_search
        self.frames: dict[str, bytes] = {}
        self.last_camera = "lift"
        self.detections: dict[str, dict[str, Any]] = {}
        self.search_count = 0
        self.user_text = ""
        self.allow_unprompted_search = False
        self.pending_images: list[bytes] = []
        self.last_shown_camera = ""
        self.observe_ready = False
        self.observe_parent = ""
        self.wrist_search_target = ""
        self.last_live_meta: dict[str, Any] = {}
        self.lift_adjust_count = 0
        self._yaw_bias_applied = False
        self.last_observe_error = ""
        self.observe_fail_streak = 0
        self._realign_fail: dict[str, int] = {}
        self.user_target_affirmation = ""
        self.scheduler_vision_hint = ""

    def reset_turn(self, user_text: str) -> None:
        """单次 utterance 的冷启动：清空观察状态。多轮聊天请用 begin_user_turn。"""
        self.user_text = user_text
        self.frames.clear()
        self.detections.clear()
        self.search_count = 0
        self.last_camera = "lift"
        self.allow_unprompted_search = False
        self.pending_images = []
        self.last_shown_camera = ""
        self.observe_ready = False
        self.observe_parent = ""
        self.wrist_search_target = ""
        self.last_live_meta = {}
        self.lift_adjust_count = 0
        self._yaw_bias_applied = False
        self.last_observe_error = ""
        self.observe_fail_streak = 0
        self._realign_fail = {}
        self.user_target_affirmation = ""
        self.scheduler_vision_hint = ""
        self._publish_vision_override()

    def _publish_vision_override(self) -> None:
        """让同进程和观察位子进程的定位器读到调度提示与用户确认。"""
        if self.user_target_affirmation:
            os.environ["LAB_QA_USER_AFFIRM"] = self.user_target_affirmation
        else:
            os.environ.pop("LAB_QA_USER_AFFIRM", None)
        if self.scheduler_vision_hint:
            os.environ["LAB_QA_VISION_HINT"] = self.scheduler_vision_hint
        else:
            os.environ.pop("LAB_QA_VISION_HINT", None)

    def _note_user_affirmation(self, text: str) -> None:
        if USER_AFFIRM_TARGET.search(str(text or "")):
            self.user_target_affirmation = str(text).strip()
            self._publish_vision_override()
            print(f"用户确认目标，后续可不采信定位器否定：{self.user_target_affirmation}", flush=True)

    def begin_user_turn(self, user_text: str, *, keep_context: bool = False) -> None:
        """多轮聊天：保留 observe/search 进度，只换本轮用户话。"""
        self.user_text = user_text
        self.pending_images = []
        self.allow_unprompted_search = False
        if not keep_context:
            self.reset_turn(user_text)
            self.user_text = user_text
        self._note_user_affirmation(user_text)

    def _device(self, camera: str) -> str:
        if camera == "wrist":
            return self.wrist_device
        return self.lift_device

    def refresh_live_views(self) -> dict[str, Any]:
        """每轮调度前抓升降+腕最新帧，写入 self.frames；不产生 skill 回传问答。"""
        views: list[dict[str, Any]] = []
        for camera in ("lift", "wrist"):
            try:
                jpeg = capture_jpeg(self._device(camera), self.width, self.height)
            except Exception as exc:
                views.append({"camera": camera, "ok": False, "error": str(exc)})
                continue
            self.frames[camera] = jpeg
            light = jpeg_brightness(jpeg)
            views.append(
                {
                    "camera": camera,
                    "ok": True,
                    "bytes": len(jpeg),
                    **light,
                }
            )
        # 观察位完成后若 live 腕图失败，回退到上次 observe 存盘图。
        if self.observe_ready and "wrist" not in self.frames:
            wrist_jpeg = _read_bytes(WRIST_AFTER)
            if wrist_jpeg:
                self.frames["wrist"] = wrist_jpeg
                views.append(
                    {
                        "camera": "wrist",
                        "ok": True,
                        "bytes": len(wrist_jpeg),
                        "source": "observe_file",
                        **jpeg_brightness(wrist_jpeg),
                    }
                )
        self.last_camera = "wrist" if self.observe_ready and "wrist" in self.frames else "lift"
        meta = {"ok": any(v.get("ok") for v in views), "views": views}
        self.last_live_meta = meta
        return meta

    def look(self, camera: str) -> dict[str, Any]:
        if camera not in {"lift", "wrist"}:
            return {"ok": False, "skill": "look", "error": f"未知摄像头 {camera}"}
        try:
            jpeg = capture_jpeg(self._device(camera), self.width, self.height)
        except Exception as exc:
            return {"ok": False, "skill": "look", "camera": camera, "error": str(exc)}
        self.frames[camera] = jpeg
        self.last_camera = camera
        light = jpeg_brightness(jpeg)
        result = {
            "ok": True,
            "skill": "look",
            "camera": camera,
            "bytes": len(jpeg),
            "note": "兼容保留：画面已在每轮自动附带，无需 look。",
            **light,
        }
        if light.get("too_dark"):
            result["note"] = "画面过暗，后续 detect 会跳过视觉识别"
        return result

    def detect(
        self,
        objects: list[str],
        camera: str | None = None,
        *,
        hint: str = "",
        trust_user: bool = False,
    ) -> dict[str, Any]:
        names = [str(x).strip() for x in objects if str(x).strip()]
        if not names:
            return {"ok": False, "skill": "detect", "error": "detect 缺少 objects"}
        cam = camera or self.last_camera
        if cam not in self.frames:
            look = self.look(cam)
            if not look.get("ok"):
                return look
        jpeg = self.frames[cam]
        light = jpeg_brightness(jpeg)
        if light.get("too_dark"):
            return {
                "ok": False,
                "skill": "detect",
                "camera": cam,
                "error": "画面过暗，无法可靠识别",
                **light,
                "results": [
                    {"found": False, "query": query, "camera": cam, "reason": "画面过暗，无法可靠识别"}
                    for query in names
                ],
            }
        results = []
        for query in names:
            prior = None
            if query in self.detections and self.detections[query].get("found"):
                prior = {
                    "query": query,
                    "camera": self.detections[query].get("camera"),
                    "side": self.detections[query].get("side"),
                    "pixel_center": self.detections[query].get("pixel_center"),
                    "label": self.detections[query].get("label"),
                }
            hint_text = (hint or self.scheduler_vision_hint or "").strip()
            affirmation = (self.user_target_affirmation or "").strip()
            if trust_user and not affirmation:
                affirmation = hint_text or "用户已确认画面中的就是该目标"
                self.user_target_affirmation = affirmation
            if hint_text:
                self.scheduler_vision_hint = hint_text
            self._publish_vision_override()
            try:
                raw = _vision_request(
                    jpeg,
                    query,
                    hint=hint_text,
                    user_affirmation=affirmation,
                )
                detection = _normalize_detection(raw, self.width, self.height)
                if not detection.get("found") and (trust_user or affirmation):
                    detector_reason = str(detection.get("reason") or raw.get("reason") or "")
                    override = _normalize_detection(
                        _scheduler_localize(
                            jpeg,
                            query,
                            hint=hint_text,
                            user_affirmation=affirmation,
                        ),
                        self.width,
                        self.height,
                    )
                    if override.get("found"):
                        detection = override
                        detection["override"] = "scheduler"
                        detection["detector_reason"] = detector_reason
                        detection["note"] = (
                            "定位器认为不是目标；已按调度模型画面判断"
                            + ("和用户确认" if affirmation else "")
                            + "接受该目标。"
                        )
                        print(
                            f"调度模型否决定位器：{query!r} detector={detector_reason!r}",
                            file=sys.stderr,
                        )
            except Exception as exc:
                miss = {
                    "found": False,
                    "query": query,
                    "camera": cam,
                    "error": str(exc),
                }
                if prior:
                    miss["prior_hit"] = prior
                    miss["note"] = (
                        "本帧识别失败，但本会话此前已找到过同一目标；"
                        "勿说从没找到，应恢复视野后继续。"
                    )
                results.append(miss)
                continue
            detection["query"] = query
            detection["camera"] = cam
            if detection.get("found") and detection.get("pixel_center"):
                detection["side"] = _side_word(float(detection["pixel_center"][0]), self.width)
                self.detections[query] = detection
            elif prior:
                detection["prior_hit"] = prior
                detection["note"] = (
                    "本帧未检出，但本会话此前已找到过"
                    f"（{prior.get('camera')} {prior.get('side')} px={prior.get('pixel_center')}）；"
                    "勿说从没找到——当前视野可能因观察位失败/臂挡而丢失，应 search/center 恢复。"
                )
                # 保留旧缓存，不因单帧抖动抹掉
            results.append(detection)
        return {"ok": True, "skill": "detect", "camera": cam, "results": results}

    def show(self, camera: str) -> dict[str, Any]:
        """兼容：不再把照片塞进 pending 另开问答；刷新该相机帧即可。"""
        if camera not in {"lift", "wrist"}:
            return {"ok": False, "skill": "show", "error": f"未知摄像头 {camera}"}
        if camera == "wrist" and not self.observe_ready:
            return {
                "ok": False,
                "skill": "show",
                "camera": "wrist",
                "error": "还没有观察位腕部图。请先 point 整机（如「电源」）完成第一段。",
            }
        look = self.look(camera)
        if not look.get("ok"):
            return look
        self.last_shown_camera = camera
        return {
            "ok": True,
            "skill": "show",
            "camera": camera,
            "bytes": look.get("bytes"),
            "note": "兼容保留：下一轮调度会自动附带实时画面，无需 show，也不会因本技能单独再问一轮。",
            **{k: look[k] for k in ("too_dark", "mean", "std") if k in look},
        }

    def _hit(self, target: str) -> dict[str, Any] | None:
        """只认同名或更具体的框。不许用「电源」顶替「电压旋钮」。"""
        if target in self.detections and self.detections[target].get("found"):
            return self.detections[target]
        for query, detection in self.detections.items():
            if not detection.get("found"):
                continue
            label = str(detection.get("label") or "")
            if target == label or (label and target in label) or (query and target in query and target != query):
                return detection
        return None

    def _prefer_camera_for_target(self, target: str) -> str:
        """第二段部件用腕部；第一段整机用升降台。"""
        if _is_part_target(target) and self.observe_ready and "wrist" in self.frames:
            return "wrist"
        return self.last_shown_camera or self.last_camera or "lift"

    def _check_part_ambiguity(
        self, target: str, hit: dict[str, Any], camera: str
    ) -> dict[str, Any] | None:
        """相似旋钮框太近时返回歧义说明。"""
        if not _is_part_target(target):
            return None
        siblings = _sibling_part_names(target)
        if not siblings:
            return None
        rival_name = siblings[0]
        rival = self.detections.get(rival_name)
        rival_pack = None
        if not (rival and rival.get("found") and rival.get("camera") == camera):
            rival_pack = self.detect([rival_name], camera)
            rival = self._hit(rival_name)
            if not rival:
                return None
        dist = _center_distance(hit, rival)
        iou = _bbox_iou(hit, rival)
        too_close = dist is not None and dist < PART_MIN_SEP_PX
        too_overlap = iou is not None and iou >= PART_MAX_IOU
        if not too_close and not too_overlap:
            return None
        detail = []
        if dist is not None:
            detail.append(f"中心距 {dist:.1f}px")
        if iou is not None:
            detail.append(f"IoU {iou:.2f}")
        return {
            "ambiguous": True,
            "camera": camera,
            "distance_px": dist,
            "iou": iou,
            "rival": rival.get("query") or rival.get("label"),
            "rival_center": rival.get("pixel_center"),
            "rival_detect": rival_pack.get("results") if isinstance(rival_pack, dict) else None,
            "message": (
                f"{camera} 画面里 {target!r} 与 {rival.get('query') or rival.get('label')!r} "
                f"{'、'.join(detail)}，无法区分。"
            ),
        }

    def _ingest_wrist_after_observe(self, plan: dict[str, Any], parent: str) -> None:
        wrist_jpeg = _read_bytes(WRIST_AFTER)
        if not wrist_jpeg:
            return
        self.frames["wrist"] = wrist_jpeg
        self.last_camera = "wrist"
        self.observe_ready = True
        self.observe_parent = parent
        stale = [
            key
            for key, det in self.detections.items()
            if det.get("camera") == "lift" and _is_part_target(key)
        ]
        for key in stale:
            del self.detections[key]
        plan["wrist_image"] = str(WRIST_AFTER)
        plan["wrist_bytes"] = len(wrist_jpeg)

    def _release_arm_bus_for_motion(self) -> None:
        """底盘 search 用的 lekiwi_host 会占左臂串口；动臂前先停掉。"""
        try:
            subprocess.run(
                ["pkill", "-f", "lerobot.robots.alohamini.lekiwi_host"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            time.sleep(1.0)
            print("已停止 lekiwi_host，释放左臂串口供指向使用", file=sys.stderr)
        except Exception as exc:
            print(f"停止 lekiwi_host 时出错（继续尝试动臂）：{exc}", file=sys.stderr)

    def _run_observe_motion(
        self,
        motion_target: str,
        *,
        lift_bbox_px: list[Any] | None = None,
        wrist_target: str | None = None,
    ) -> dict[str, Any]:
        self._release_arm_bus_for_motion()
        script = PROJECT_DIR / "lift_camera_to_left_view.py"
        cmd = [
            sys.executable,
            str(script),
            motion_target,
            "--execute",
            "--auto-confirm",
            "--stage",
            "observe",
            "--observe-mode",
            os.environ.get("ACT_OBSERVE_MODE", "wrist7"),
            "--return-holding",
            "--move-steps",
            "5",
            "--lift-device",
            self.lift_device,
            "--left-device",
            self.wrist_device,
        ]
        if lift_bbox_px and len(lift_bbox_px) == 4:
            cmd.extend(
                [
                    "--lift-bbox",
                    ",".join(str(int(float(v))) for v in lift_bbox_px),
                ]
            )
        wt = (wrist_target or "").strip()
        if wt and wt != motion_target:
            cmd.extend(["--wrist-target", wt])
        if os.environ.get("ACT_SKIP_LIFT_DETECT", "").strip() in {"1", "true", "True", "yes"}:
            cmd.append("--skip-lift-detect")
        print("启动：" + " ".join(cmd), file=sys.stderr)
        completed = subprocess.run(cmd, cwd=str(PROJECT_DIR), check=False)
        return {
            "returncode": completed.returncode,
            "executed": completed.returncode == 0,
            "wrist_target": wt or motion_target,
        }

    def _run_knob_align(self, parent: str, bbox_px: list[Any]) -> dict[str, Any]:
        """用腕部已匹配的旋钮框做短距 IBVS 对准（居中+靠近）。"""
        self._release_arm_bus_for_motion()
        script = PROJECT_DIR / "lift_camera_to_left_view.py"
        bbox = ",".join(str(int(v)) for v in bbox_px)
        cmd = [
            sys.executable,
            str(script),
            parent,
            "--execute",
            "--auto-confirm",
            "--stage",
            "approach",
            "--return-holding",
            "--approach-max-steps",
            "8",
            "--initial-bbox",
            bbox,
        ]
        print("启动：" + " ".join(cmd), file=sys.stderr)
        completed = subprocess.run(cmd, cwd=str(PROJECT_DIR), check=False)
        return {"returncode": completed.returncode, "executed": completed.returncode == 0}

    def _point_stage1_parent(self, requested: str, parent: str) -> dict[str, Any]:
        """第一段：point 整机到观察位，拿腕部近景。"""
        if self.observe_fail_streak >= 2:
            return {
                "ok": False,
                "skill": "point",
                "stage": "observe_parent",
                "target": requested,
                "motion_target": parent,
                "error": (
                    f"观察位已连续失败 {self.observe_fail_streak} 次，停止空转重试。"
                    "请 say 说明原因并用 done 交回用户。"
                ),
                "circuit_breaker": True,
            }
        # 动臂前复检；VLM 偶发把 GY-1A 叫成「电源」会 found=false——允许同义再检 + 会话已确认框
        self.look("lift")
        aliases = [parent]
        if "光纤" in parent or "光源" in parent:
            aliases.extend(["GY-1A", "GY-1A 光纤光源", "黑色台式光源仪器"])
        detected: dict[str, Any] = {"results": []}
        hit = None
        used_prior = False
        for name in aliases:
            detected = self.detect([name], "lift")
            for item in detected.get("results") or []:
                if item.get("found") and item.get("pixel_center"):
                    hit = item
                    break
            if hit:
                break
        if not hit:
            prior = self._hit(parent)
            if prior and prior.get("pixel_center") and prior.get("bbox_px"):
                hit = prior
                used_prior = True
                print(
                    f"本帧 VLM 拒识 {parent!r}，改用会话内已确认框 "
                    f"px={prior.get('pixel_center')}（常见：把光纤光源误叫电源）",
                    file=sys.stderr,
                )
        if not hit:
            return {
                "ok": False,
                "skill": "point",
                "stage": "observe_parent",
                "target": requested,
                "motion_target": parent,
                "camera": "lift",
                "error": (
                    f"本帧升降台未框住整机 {parent!r}，且无可用会话框。"
                    f"device={self.lift_device}"
                ),
                "detect": detected.get("results"),
            }
        # 动臂前：用升降图把腕搜索目标从「整机」细化到开关/按钮
        precise = _resolve_precise_wrist_target(
            parent=parent,
            requested=requested,
            user_text=self.user_text,
            lift_jpeg=self.frames.get("lift"),
        )
        wrist_target = str(precise.get("wrist_target") or parent).strip() or parent

        plan = {
            "ok": True,
            "skill": "point",
            "stage": "observe_parent",
            "target": requested,
            "motion_target": parent,
            "wrist_target": wrist_target,
            "precise_resolve": precise,
            "matched": hit.get("query") or hit.get("label"),
            "camera": hit.get("camera"),
            "side": hit.get("side"),
            "pixel_center": hit.get("pixel_center"),
            "bbox_px": hit.get("bbox_px"),
            "lift_device": self.lift_device,
            "executed": False,
            "note": (
                f"两段式第一段：升降已见 {parent!r}；腕将搜索精确地标 {wrist_target!r}"
                f"（来源 {precise.get('source')}），找到后轻居中。"
            ),
            "used_session_prior_bbox": used_prior,
        }
        if used_prior:
            plan["note"] += "（本帧 VLM 拒识，已用会话确认框启动观察位）"
        if requested != parent and requested != wrist_target:
            plan["note"] = (
                f"两段式：部件 {requested!r} → 升降用整机 {parent!r}，"
                f"腕搜 {wrist_target!r}。"
            )
        print(
            f"指向计划（第一段整机）：{parent}（{hit.get('side')}，像素 {hit.get('pixel_center')}）"
            f" wrist_target={wrist_target!r} src={precise.get('source')}"
            f" lift={self.lift_device}"
            f"{' prior_bbox' if used_prior else ''}",
            file=sys.stderr,
        )
        if not self.execute_point:
            plan["note"] += " 未加 --execute，不发送舵机命令。"
            return plan
        if os.environ.get("LAB_QA_AUTO_POINT", "").strip() == "1":
            confirm = "POINT_TARGET"
            print("LAB_QA_AUTO_POINT=1，自动确认观察位指向", file=sys.stderr)
        else:
            confirm = input("输入 POINT_TARGET 执行观察位指向，其他输入取消： ").strip()
        if confirm != "POINT_TARGET":
            plan["note"] = "已取消指向"
            return plan
        bbox = hit.get("bbox_px") if isinstance(hit.get("bbox_px"), list) else None
        motion = self._run_observe_motion(
            parent, lift_bbox_px=bbox, wrist_target=wrist_target
        )
        plan["executed"] = motion["executed"]
        plan["returncode"] = motion["returncode"]
        if plan["executed"]:
            self.observe_fail_streak = 0
            self.wrist_search_target = wrist_target
            self._ingest_wrist_after_observe(plan, parent)
            if plan.get("wrist_image"):
                plan["note"] = (
                    f"第一段完成：升降整机 {parent!r}，腕已对准 {wrist_target!r} 并轻居中。"
                    "请结合 lift+wrist 确认后 act。"
                )
            else:
                plan["ok"] = False
                plan["error"] = "观察位完成但没有读到腕部图"
                self.observe_fail_streak += 1
        else:
            plan["ok"] = False
            plan["error"] = (
                f"观察位运动/复核失败（returncode={motion['returncode']}，"
                f"腕目标 {wrist_target!r}）"
            )
            self.last_observe_error = str(plan["error"])
            self.observe_fail_streak += 1
            plan["note"] = (
                (plan.get("note") or "")
                + f" 观察位未完成（连续失败 {self.observe_fail_streak}）。"
                "禁止空转反复 point；请 say 说明并用 done 交回，或改 search/center 后再试一次。"
            )
        plan["distance"] = _read_distance(PLAN_PATH)
        return plan

    def _point_stage2_part(self, target: str) -> dict[str, Any]:
        """第二段：腕部旋钮列匹配 → 再对准该旋钮观察位 → 复核。"""
        if "wrist" not in self.frames:
            return {
                "ok": False,
                "skill": "point",
                "stage": "point_part",
                "target": target,
                "error": "没有腕部近景，请先完成第一段 point 整机。",
            }

        def _column_match(jpeg: bytes) -> tuple[dict[str, Any], dict[str, Any] | None]:
            raw = _vision_request_knob_column(jpeg)
            column = _normalize_knob_column(
                raw, self.width, self.height, min_sep_px=max(18.0, PART_MIN_SEP_PX * 0.4)
            )
            matched = _match_knob_in_column(target, column) if column.get("found") else None
            return column, matched

        try:
            column, matched = _column_match(self.frames["wrist"])
        except Exception as exc:
            return {
                "ok": False,
                "skill": "point",
                "stage": "point_part",
                "target": target,
                "error": f"腕部旋钮列检测失败：{exc}",
            }
        if not matched:
            return {
                "ok": False,
                "skill": "point",
                "stage": "point_part",
                "target": target,
                "camera": "wrist",
                "error": column.get("reason")
                or f"旋钮列无法匹配 {target!r}",
                "column": {
                    "reason": column.get("reason"),
                    "knobs": [
                        {
                            "order": k.get("order"),
                            "label_en": k.get("label_en"),
                            "label_zh": k.get("label_zh"),
                            "pixel_center": k.get("pixel_center"),
                        }
                        for k in (column.get("knobs") or [])
                    ],
                },
            }

        matched = dict(matched)
        matched["query"] = target
        matched["camera"] = "wrist"
        matched["side"] = _side_word(float(matched["pixel_center"][0]), self.width)
        self.detections[target] = matched
        motion_target = " ".join(
            x for x in (matched.get("label_en"), matched.get("label_zh") or target) if x
        ).strip()

        plan = {
            "ok": True,
            "skill": "point",
            "stage": "point_part",
            "target": target,
            "matched": matched.get("label_zh")
            or matched.get("label_en")
            or matched.get("label")
            or target,
            "match_via": "knob_column",
            "motion_target": motion_target,
            "camera": "wrist",
            "side": matched.get("side"),
            "pixel_center_before": matched.get("pixel_center"),
            "bbox_px_before": matched.get("bbox_px"),
            "label_en": matched.get("label_en"),
            "order": matched.get("order"),
            "executed": False,
            "motion": True,
            "observe_parent": self.observe_parent,
            "column_knobs": [
                {
                    "order": k.get("order"),
                    "label_en": k.get("label_en"),
                    "label_zh": k.get("label_zh"),
                    "pixel_center": k.get("pixel_center"),
                }
                for k in (column.get("knobs") or [])
            ],
            "note": (
                f"两段式第二段：已匹配 {motion_target}，"
                "将对准该旋钮观察位。"
            ),
        }
        print(
            f"指向计划（第二段对准）：{motion_target}（像素 {matched.get('pixel_center')}，腕部）",
            file=sys.stderr,
        )
        if not self.execute_point:
            plan["note"] += " 未加 --execute，不发送舵机命令。"
            return plan
        if os.environ.get("LAB_QA_AUTO_POINT", "").strip() == "1":
            confirm = "POINT_TARGET"
            print("LAB_QA_AUTO_POINT=1，自动确认旋钮对准", file=sys.stderr)
        else:
            confirm = input("输入 POINT_TARGET 执行旋钮对准，其他输入取消： ").strip()
        if confirm != "POINT_TARGET":
            plan["note"] = "已取消第二段对准"
            return plan

        motion = self._run_knob_align(
            self.observe_parent or "电源",
            list(matched["bbox_px"]),
        )
        plan["executed"] = motion["executed"]
        plan["returncode"] = motion["returncode"]
        plan["align"] = "wrist_bbox_ibvs"
        if not motion["executed"]:
            print("腕部框对准失败，回退用旋钮名做观察位重瞄。", file=sys.stderr)
            motion = self._run_observe_motion(motion_target)
            plan["align"] = "observe_by_name"
            plan["executed"] = motion["executed"]
            plan["returncode"] = motion["returncode"]
            if not motion["executed"] and self.observe_parent:
                print(
                    f"旋钮名观察失败，回退观察整机 {self.observe_parent!r} 后复检腕部。",
                    file=sys.stderr,
                )
                fallback = self._run_observe_motion(self.observe_parent)
                plan["fallback_parent"] = self.observe_parent
                plan["fallback_returncode"] = fallback["returncode"]
                plan["executed"] = fallback["executed"]
                plan["returncode"] = fallback["returncode"]
            if not plan["executed"]:
                plan["ok"] = False
                plan["error"] = f"第二段对准失败（returncode={plan.get('returncode')}）"
                plan["distance"] = _read_distance(PLAN_PATH)
                return plan

        self._ingest_wrist_after_observe(plan, self.observe_parent or motion_target)
        if "wrist" not in self.frames:
            plan["ok"] = False
            plan["error"] = "对准后没有腕部图"
            plan["distance"] = _read_distance(PLAN_PATH)
            return plan

        try:
            column2, matched2 = _column_match(self.frames["wrist"])
        except Exception as exc:
            plan["ok"] = False
            plan["error"] = f"对准后旋钮列复核失败：{exc}"
            plan["distance"] = _read_distance(PLAN_PATH)
            return plan
        if not matched2:
            plan["ok"] = False
            plan["error"] = column2.get("reason") or f"对准后腕部无法再匹配 {target!r}"
            plan["column_after"] = column2.get("reason")
            plan["distance"] = _read_distance(PLAN_PATH)
            return plan

        matched2 = dict(matched2)
        matched2["query"] = target
        matched2["camera"] = "wrist"
        matched2["side"] = _side_word(float(matched2["pixel_center"][0]), self.width)
        self.detections[target] = matched2
        plan["pixel_center"] = matched2.get("pixel_center")
        plan["bbox_px"] = matched2.get("bbox_px")
        plan["label_en"] = matched2.get("label_en")
        plan["order"] = matched2.get("order")
        plan["column_knobs_after"] = [
            {
                "order": k.get("order"),
                "label_en": k.get("label_en"),
                "label_zh": k.get("label_zh"),
                "pixel_center": k.get("pixel_center"),
            }
            for k in (column2.get("knobs") or [])
        ]
        cx, cy = self.width / 2.0, self.height / 2.0
        before = plan.get("pixel_center_before") or matched["pixel_center"]
        after = matched2["pixel_center"]
        plan["centering_px"] = {
            "before": [round(float(before[0]) - cx, 1), round(float(before[1]) - cy, 1)],
            "after": [round(float(after[0]) - cx, 1), round(float(after[1]) - cy, 1)],
        }
        plan["note"] = (
            f"第二段完成：已对准并复核 {matched2.get('label_en') or matched2.get('label_zh')}，"
            f"像素 {after}。"
        )
        plan["distance"] = _read_distance(PLAN_PATH)
        return plan

    def _point_realign_wrist_control(self, target: str) -> dict[str, Any]:
        """观察位已有时：对电源按钮/开关做腕重瞄（ID3+ID7），绝不走旋钮列。"""
        parent = (
            self.observe_parent
            or _infer_parent_name(target, self.detections)
            or "GY-1A 光纤光源"
        )
        # 腕已能看见该控件且不太偏 → 不动臂，催 act
        if "wrist" in self.frames:
            try:
                probe = self.detect([target], "wrist")
                hits = [
                    x
                    for x in (probe.get("results") or [])
                    if isinstance(x, dict) and x.get("found") and x.get("pixel_center")
                ]
            except Exception:
                hits = []
            if hits:
                cx, cy = [float(v) for v in hits[0]["pixel_center"]]
                if abs(cx - 0.5 * self.width) <= 0.28 * self.width and abs(
                    cy - 0.5 * self.height
                ) <= 0.32 * self.height:
                    self.wrist_search_target = target
                    return {
                        "ok": True,
                        "skill": "point",
                        "stage": "realign_skip_already_visible",
                        "target": target,
                        "motion_target": parent,
                        "wrist_target": target,
                        "executed": False,
                        "skipped_motion": True,
                        "pixel_center": hits[0].get("pixel_center"),
                        "bbox_px": hits[0].get("bbox_px"),
                        "note": (
                            f"腕相机已看见 {target!r} 且接近画面中部，不再重复 point。"
                            "请直接 act（intent=open/close）。"
                        ),
                        "hint": "next=act",
                    }

        fail_key = f"realign:{target}"
        streak = int(getattr(self, "_realign_fail", {}).get(fail_key, 0))
        if streak >= 2:
            return {
                "ok": False,
                "skill": "point",
                "stage": "realign_wrist",
                "target": target,
                "error": (
                    f"腕重瞄 {target!r} 已连续失败 {streak} 次，停止空转。"
                    "请 say 说明并用 done，或改 act 地标后重试。"
                ),
                "circuit_breaker": True,
                "hint": "next=done",
            }

        hit = self._hit(parent)
        bbox = None
        if hit and isinstance(hit.get("bbox_px"), list) and len(hit["bbox_px"]) == 4:
            bbox = hit["bbox_px"]
        plan: dict[str, Any] = {
            "ok": True,
            "skill": "point",
            "stage": "realign_wrist",
            "target": target,
            "motion_target": parent,
            "wrist_target": target,
            "bbox_px": bbox,
            "executed": False,
            "note": f"观察位已有；腕重瞄精确控件 {target!r}（抬ID3+扫ID7，非旋钮列）。",
        }
        print(
            f"指向计划（腕重瞄按钮/开关）：parent={parent!r} wrist_target={target!r}",
            file=sys.stderr,
        )
        if not self.execute_point:
            plan["note"] += " 未加 --execute，不发送舵机命令。"
            return plan
        if os.environ.get("LAB_QA_AUTO_POINT", "").strip() == "1":
            confirm = "POINT_TARGET"
            print("LAB_QA_AUTO_POINT=1，自动确认腕重瞄", file=sys.stderr)
        else:
            confirm = input("输入 POINT_TARGET 执行腕重瞄，其他输入取消： ").strip()
        if confirm != "POINT_TARGET":
            plan["note"] = "已取消腕重瞄"
            return plan

        motion = self._run_observe_motion(
            parent, lift_bbox_px=bbox, wrist_target=target
        )
        plan["executed"] = motion["executed"]
        plan["returncode"] = motion["returncode"]
        if plan["executed"]:
            if not hasattr(self, "_realign_fail"):
                self._realign_fail = {}
            self._realign_fail[fail_key] = 0
            self.wrist_search_target = target
            self.observe_fail_streak = 0
            self._ingest_wrist_after_observe(plan, parent)
            if plan.get("wrist_image"):
                plan["note"] = (
                    f"腕重瞄完成：{target!r} 已进近景并轻居中。请直接 act，不要再 point。"
                )
                plan["hint"] = "next=act"
            else:
                plan["ok"] = False
                plan["error"] = "腕重瞄完成但没有读到腕部图"
                self._realign_fail[fail_key] = streak + 1
        else:
            plan["ok"] = False
            plan["error"] = (
                f"腕重瞄失败（returncode={motion['returncode']}，目标 {target!r}）"
            )
            if not hasattr(self, "_realign_fail"):
                self._realign_fail = {}
            self._realign_fail[fail_key] = streak + 1
            self.last_observe_error = str(plan["error"])
        plan["distance"] = _read_distance(PLAN_PATH)
        return plan

    def point(self, target: str) -> dict[str, Any]:
        if not target:
            return {"ok": False, "skill": "point", "error": "point 缺少 target"}
        # 部件且尚未观察位 → 强制第一段整机。
        if _is_part_target(target) and not self.observe_ready:
            parent = _infer_parent_name(target, self.detections)
            if not parent:
                return {
                    "ok": False,
                    "skill": "point",
                    "stage": "observe_parent",
                    "target": target,
                    "error": "无法推断整机名。请先 detect/point 整机（如「电源」）。",
                }
            return self._point_stage1_parent(target, parent)
        # 电源按钮/开关：已有观察位 → 腕重瞄，禁止误入旋钮列空转
        if self.observe_ready and _is_button_switch_target(target):
            return self._point_realign_wrist_control(target)
        # 电压/电流旋钮列：第二段框选对准
        if self.observe_ready and _is_knob_column_target(target):
            return self._point_stage2_part(target)
        # 其它部件且已有观察位：也走腕重瞄，不走旋钮列
        if _is_part_target(target) and self.observe_ready:
            return self._point_realign_wrist_control(target)
        # 整机：第一段观察。
        return self._point_stage1_parent(target, target)

    def _search_yaw_waypoints(self, origin_deg: float = 0.0) -> list[float]:
        """先左转 0/30/60/90，再经 0 转到右边 -30/-60/-90。"""
        return [round(float(origin_deg) + yaw, 3) for yaw in SEARCH_YAW_WAYPOINTS_DEG]

    def search(self, target: str) -> dict[str, Any]:
        if not target:
            return {"ok": False, "skill": "search", "error": "search 缺少 target"}
        if not FIND_HINT.search(self.user_text) and not self.allow_unprompted_search:
            return {
                "ok": False,
                "skill": "search",
                "error": "用户没有明确说「找」，程序拒绝遍历",
            }
        if self.search_count >= MAX_SEARCH:
            return {"ok": False, "skill": "search", "error": "本轮遍历次数已用完"}
        self.search_count += 1

        if not self.allow_search:
            return {
                "ok": True,
                "skill": "search",
                "target": target,
                "scanned": False,
                "note": "未加 --scan：只查当前升降台画面，不转底盘",
                "lift": self.detect([target], "lift"),
            }

        behind = bool(SEARCH_BEHIND_RE.search(self.user_text or ""))
        origin_deg = 180.0 if behind else 0.0
        waypoints = self._search_yaw_waypoints(origin_deg)
        # 胸前相机已由用户手动抬高；搜索固定当前高度，避免触碰升降机构。
        # 仅当现场明确设置正值时才启用旧的高度遍历。
        lift_mm = max(0.0, float(os.environ.get("SEARCH_LIFT_STEP_MM", "0")))
        steps_log: list[dict[str, Any]] = []
        current_yaw = 0.0
        height_offset = 0.0
        found_hit: dict[str, Any] | None = None
        lift_height_moved = False
        result_returned = False
        result_return_error = ""
        forward_steps = 0
        approach_steps = 0
        target_lost_during_approach = False
        path_checks = 0
        path_blocked = False
        path_blocker = ""
        # --scan 本身就是对底盘搜索动作的明确开关；不要求无关的 --execute。
        dry = False

        # 硬性：当前升降台已看到 → 绝不启 lekiwi / 转底盘 / 归零升降柱
        self.look("lift")
        pre = self.detect([target], "lift")
        pre_hit = None
        for item in pre.get("results") or []:
            if item.get("found") and float(item.get("confidence") or 0) >= SEARCH_MIN_CONF:
                pre_hit = item
                break
        if pre_hit:
            bbox = pre_hit.get("bbox_px") or []
            target_height_px = float(bbox[3]) - float(bbox[1]) if len(bbox) == 4 else 0.0
            target_bottom_px = float(bbox[3]) if len(bbox) == 4 else 0.0
            if (
                target_height_px >= SEARCH_APPROACH_STOP_HEIGHT_PX
                or target_bottom_px >= SEARCH_APPROACH_STOP_BOTTOM_PX
                or not bbox
            ):
                print(
                    f"search 停止：{target!r} 已到近距观察阈值 "
                    f"(bbox_h={target_height_px:.0f}px bottom={target_bottom_px:.0f}px)",
                    file=sys.stderr,
                )
                return {
                    "ok": True,
                    "skill": "search",
                    "target": target,
                    "scanned": False,
                    "skipped_motion": True,
                    "scheme": "already_visible_safe_standoff",
                    "found": True,
                    "near_target": True,
                    "hit": pre_hit,
                    "side": pre_hit.get("side"),
                    "pixel_center": pre_hit.get("pixel_center"),
                    "steps": [{"detect": pre.get("results"), "found": True}],
                    "note": (
                        f"已看到 {target!r}，目标已到近距观察阈值；底盘保持停止，"
                        "不再向凳子或桌沿直行。"
                    ),
                }
            found_hit = pre_hit
            print(
                f"search 已看到 {target!r}（{pre_hit.get('side')} px={pre_hit.get('pixel_center')}），"
                "将按目标框微调方向并短步靠近",
                file=sys.stderr,
            )

        height_plan = [0.0] if lift_mm < 0.5 else [0.0, lift_mm, -2.0 * lift_mm, lift_mm]
        print(
            f"底盘 search：目标 {target!r}，航点 {waypoints}"
            f"{'（用户说在身后，先转到 180°）' if behind else ''}，"
            f"固定升降高度（显式配置时步进 {lift_mm:.0f}mm），"
            f"未找到后分段前进 {SEARCH_FORWARD_STEP_M:.2f}m × 最多 {SEARCH_FORWARD_MAX_STEPS}",
            file=sys.stderr,
        )
        # 多步底盘运动：会话级开/关 lekiwi；确认当前帧没有目标后才启动。
        def _yaw_to(target_yaw: float) -> None:
            nonlocal current_yaw
            while abs(target_yaw - current_yaw) >= 0.5:
                step = float(target_yaw - current_yaw)
                step = max(-SEARCH_STEP_DEG, min(SEARCH_STEP_DEG, step))
                chassis_yaw(step, manage_lekiwi=False)
                current_yaw = round(current_yaw + step, 3)

        def _forward_path_guard() -> dict[str, Any]:
            """直行前检查画面下方的近处地面；看不清或模型失败时拒绝移动。"""
            look = self.look("lift")
            jpeg = self.frames.get("lift")
            url = os.environ.get("VISION_API_URL", "").rstrip("/")
            key = os.environ.get("VISION_API_KEY", "")
            model = os.environ.get("VISION_MODEL", "")
            if not look.get("ok") or not jpeg or not url or not key or not model:
                return {"clear": False, "confidence": 0.0, "blocker": "路径图像或视觉 API 不可用"}
            endpoint = url if url.endswith("/chat/completions") else url + "/chat/completions"
            prompt = (
                "你是移动机器人路径观察员，只检查下一段约 12 厘米的直行安全，不规划机械臂。"
                "这是胸前相机画面：画面下沿是机器人近处，画面下方中央对应正前方地面。"
                "判断底盘正前方地面是否有连续可见的空地，且下一小段不会碰到桌沿、桌腿、凳子、"
                "线缆、纸箱、人或其他物体。桌面边缘横跨前方、障碍物压到画面下方中央、"
                "或距离无法判断时，一律 clear=false。只能在近处地面清晰且宽度足够时返回 true。"
                "只返回 JSON：{clear: true/false, confidence: 0到1, blocker: 简短中文原因}。"
            )
            try:
                raw = _vision_chat(
                    endpoint,
                    key,
                    model,
                    prompt,
                    jpeg,
                    max_tokens=180,
                    detail="high",
                    timeout_s=25.0,
                )
                confidence = float(raw.get("confidence") or 0.0)
                return {
                    "clear": bool(raw.get("clear")) and confidence >= SEARCH_PATH_CLEAR_CONFIDENCE,
                    "confidence": confidence,
                    "blocker": str(raw.get("blocker") or raw.get("reason") or "未确认近处路径畅通"),
                }
            except Exception as exc:
                return {"clear": False, "confidence": 0.0, "blocker": f"路径视觉判断失败：{exc}"}

        if not dry:
            ensure_lekiwi_host()
        try:
            if behind and abs(origin_deg - current_yaw) >= 0.5:
                print(f"用户说目标在身后，先转到 {origin_deg:.0f}° 再搜", file=sys.stderr)
                if not dry:
                    _yaw_to(origin_deg)
                else:
                    current_yaw = origin_deg
            def _scan_here() -> bool:
                nonlocal found_hit
                for abs_yaw in waypoints:
                    delta = abs_yaw - current_yaw
                    move: dict[str, Any] = {"delta_deg": 0.0, "skipped": True}
                    if abs(delta) >= 0.5:
                        try:
                            _yaw_to(abs_yaw)
                            move = {"ok": True, "delta_deg": delta}
                        except Exception as exc:
                            raise RuntimeError(f"底盘转向失败：{exc}") from exc
                    look = self.look("lift")
                    detected = self.detect([target], "lift")
                    hit = None
                    for item in detected.get("results") or []:
                        if item.get("found") and float(item.get("confidence") or 0) >= SEARCH_MIN_CONF:
                            hit = item
                            break
                    steps_log.append({
                        "phase": "look_and_detect",
                        "yaw_deg": current_yaw,
                        "height_offset_mm": height_offset,
                        "move": move,
                        "look": {"ok": look.get("ok"), "mean": look.get("mean"), "too_dark": look.get("too_dark")},
                        "detect": detected.get("results"),
                        "found": bool(hit),
                    })
                    print(
                        f"  search yaw={current_yaw:+.0f}° found={bool(hit)} conf={(hit or {}).get('confidence')}",
                        file=sys.stderr,
                    )
                    if hit:
                        found_hit = hit
                        return True
                return False

            # 起点没看到时先环顾；仍没找到再分段沿通道前进。
            if not found_hit:
                if lift_mm >= 0.5:
                    for d_h in height_plan[1:]:
                        lift_move = nudge_direction("up" if d_h > 0 else "down", delta_mm=abs(d_h), dry_run=False)
                        steps_log.append({"lift_delta_mm": d_h, "lift_move": lift_move})
                        if lift_move.get("ok") and not lift_move.get("skipped"):
                            height_offset += d_h
                            lift_height_moved = True
                        if _scan_here():
                            break
                else:
                    _scan_here()

                while not found_hit and forward_steps < SEARCH_FORWARD_MAX_STEPS:
                    if abs(current_yaw - origin_deg) >= 0.5:
                        _yaw_to(origin_deg)
                    path_checks += 1
                    guard = _forward_path_guard()
                    steps_log.append({"phase": "corridor_path_guard", **guard})
                    if not guard.get("clear"):
                        path_blocked = True
                        path_blocker = str(guard.get("blocker") or "近处路径不清楚")
                        print(f"  前方通道未确认安全，停车：{path_blocker}", file=sys.stderr)
                        break
                    forward = chassis_forward(
                        SEARCH_FORWARD_STEP_M,
                        x_vel_mps=SEARCH_FORWARD_VEL_MPS,
                        settle_s=0.6,
                        manage_lekiwi=False,
                    )
                    forward_steps += 1
                    steps_log.append({
                        "phase": "corridor_step",
                        "segment": forward_steps,
                        "move": forward,
                        "cumulative_forward_m": round(forward_steps * SEARCH_FORWARD_STEP_M, 3),
                    })
                    print(
                        f"  search forward segment={forward_steps}/{SEARCH_FORWARD_MAX_STEPS} "
                        f"distance≈{forward_steps * SEARCH_FORWARD_STEP_M:.2f}m",
                        file=sys.stderr,
                    )
                    if _scan_here():
                        break

            # 目标较远时，依据检测框微调朝向并有限短步靠近；到近距阈值即停车。
            steering_steps = 0
            while found_hit and approach_steps < SEARCH_APPROACH_MAX_STEPS:
                bbox = found_hit.get("bbox_px") or []
                if len(bbox) != 4:
                    break
                bbox_height = float(bbox[3]) - float(bbox[1])
                bbox_bottom = float(bbox[3])
                if bbox_height >= SEARCH_APPROACH_STOP_HEIGHT_PX or bbox_bottom >= SEARCH_APPROACH_STOP_BOTTOM_PX:
                    break

                yaw_delta = suggest_yaw_from_bbox(bbox, image_w=self.width, max_step_deg=5.0)
                if yaw_delta is not None:
                    if steering_steps >= 4:
                        break
                    _yaw_to(current_yaw + float(yaw_delta))
                    steering_steps += 1
                    look = self.look("lift")
                    detected = self.detect([target], "lift")
                    hit = next((item for item in detected.get("results") or []
                                if item.get("found") and float(item.get("confidence") or 0) >= SEARCH_MIN_CONF), None)
                    steps_log.append({
                        "phase": "target_steer",
                        "yaw_deg": current_yaw,
                        "yaw_delta_deg": float(yaw_delta),
                        "look_ok": look.get("ok"),
                        "detect": detected.get("results"),
                        "found": bool(hit),
                    })
                    if not hit:
                        found_hit = None
                        target_lost_during_approach = True
                        break
                    found_hit = hit
                    continue

                path_checks += 1
                guard = _forward_path_guard()
                steps_log.append({"phase": "approach_path_guard", **guard})
                if not guard.get("clear"):
                    path_blocked = True
                    path_blocker = str(guard.get("blocker") or "近处路径不清楚")
                    print(f"  目标前方未确认安全，停车：{path_blocker}", file=sys.stderr)
                    break
                forward = chassis_forward(
                    SEARCH_FORWARD_STEP_M,
                    x_vel_mps=SEARCH_FORWARD_VEL_MPS,
                    settle_s=0.6,
                    manage_lekiwi=False,
                )
                approach_steps += 1
                forward_steps += 1
                look = self.look("lift")
                detected = self.detect([target], "lift")
                hit = next((item for item in detected.get("results") or []
                            if item.get("found") and float(item.get("confidence") or 0) >= SEARCH_MIN_CONF), None)
                steps_log.append({
                    "phase": "target_approach_step",
                    "segment": approach_steps,
                    "move": forward,
                    "look_ok": look.get("ok"),
                    "detect": detected.get("results"),
                    "found": bool(hit),
                })
                if not hit:
                    found_hit = None
                    target_lost_during_approach = True
                    break
                found_hit = hit

            if target_lost_during_approach:
                try:
                    if abs(current_yaw) >= 0.5:
                        _yaw_to(0.0)
                except Exception:
                    pass
                return {
                    "ok": False,
                    "skill": "search",
                    "target": target,
                    "found": False,
                    "stopped": True,
                    "forward_segments": forward_steps,
                    "approach_segments": approach_steps,
                    "steps": steps_log,
                    "note": "靠近时目标暂时丢失；已停车并停止继续前进，请重新观察后再搜索。",
                }
            if not found_hit and abs(current_yaw) >= 0.5 and not dry:
                try:
                    _yaw_to(0.0)
                    result_returned = True
                except Exception as exc:
                    result_returned = False
                    result_return_error = str(exc)
            elif not found_hit:
                result_returned = True
        except Exception as exc:
            try:
                if abs(current_yaw) >= 0.5:
                    _yaw_to(0.0)
            except Exception as return_exc:
                result_return_error = str(return_exc)
            return {
                "ok": False,
                "skill": "search",
                "target": target,
                "scanned": True,
                "error": str(exc),
                "yaw_deg": current_yaw,
                "forward_segments": forward_steps,
                "forward_distance_m": round(forward_steps * SEARCH_FORWARD_STEP_M, 3),
                "returned_to_start": abs(current_yaw) < 0.5,
                "return_error": result_return_error or None,
                "steps": steps_log,
            }
        finally:
            if not dry:
                stop_lekiwi_host()

        final_bbox = (found_hit or {}).get("bbox_px") or []
        final_height_px = float(final_bbox[3]) - float(final_bbox[1]) if len(final_bbox) == 4 else 0.0
        final_bottom_px = float(final_bbox[3]) if len(final_bbox) == 4 else 0.0
        near_target = (
            final_height_px >= SEARCH_APPROACH_STOP_HEIGHT_PX
            or final_bottom_px >= SEARCH_APPROACH_STOP_BOTTOM_PX
        )
        result: dict[str, Any] = {
            "ok": True,
            "skill": "search",
            "target": target,
            "scanned": True,
            "scheme": "fixed_lift_visual_scan_steer_approach_safe_standoff",
            "max_yaw_deg": SEARCH_MAX_YAW_DEG,
            "step_deg": SEARCH_STEP_DEG,
            "waypoints": waypoints,
            "yaw_deg": current_yaw,
            "height_offset_mm": height_offset,
            "found": bool(found_hit),
            "hit": found_hit,
            "steps": steps_log,
            "lift_height_moved": lift_height_moved,
            "forward_segments": forward_steps,
            "forward_distance_m": round(forward_steps * SEARCH_FORWARD_STEP_M, 3),
            "approach_segments": approach_steps,
            "path_checks": path_checks,
            "path_blocked": path_blocked,
            "path_blocker": path_blocker or None,
            "near_target": near_target,
            "target_bbox_height_px": final_height_px,
            "target_bbox_bottom_px": final_bottom_px,
        }
        if found_hit:
            if path_blocked:
                result["note"] = (
                    f"已看到 {target!r}，但前方路径没有确认安全，已停车，没有继续前进：{path_blocker}"
                )
            else:
                result["note"] = (
                    f"用升降台看到 {target!r}；本次靠近 {approach_steps} 段，"
                    + ("已到近距阈值并停车。" if near_target else "达到分段上限后停车。")
                    + "保留当前画面供后续对准。"
                )
            result["side"] = found_hit.get("side")
            result["pixel_center"] = found_hit.get("pixel_center")
        else:
            result["returned_to_start"] = result_returned
            result["yaw_deg"] = 0.0 if result_returned else current_yaw
            if result_return_error:
                result["return_error"] = result_return_error
            if path_blocked:
                result["note"] = (
                    f"未检出 {target!r}，且前方路径没有确认安全，已停车，没有继续前进：{path_blocker}"
                )
            else:
                result["ask_behind"] = True
                result["note"] = (
                    f"已完成原地环顾并前进约 {result['forward_distance_m']:.2f}m（{forward_steps} 段），"
                    "未检出目标；底盘已转回原来的朝向。"
                    + (
                        "身后也找过了。请告诉我它大概在哪一侧。"
                        if behind
                        else "是不是在我身后？"
                    )
                )
        return result

    def _lift_sees_instrument(self) -> bool:
        """升降侧是否已有整机框（非旋钮部件）。"""
        for query, det in (self.detections or {}).items():
            if not isinstance(det, dict) or not det.get("found"):
                continue
            if det.get("camera") not in (None, "lift"):
                continue
            if _is_part_target(str(query)):
                continue
            if det.get("pixel_center") or det.get("bbox_px"):
                return True
        if self.observe_parent and self.observe_parent in (self.detections or {}):
            det = self.detections[self.observe_parent]
            if isinstance(det, dict) and det.get("found"):
                return True
        return bool(self.observe_ready)

    def adjust_view(
        self,
        direction: str = "auto",
        *,
        target: str = "",
        delta_mm: float | None = None,
    ) -> dict[str, Any]:
        """按规则挪升降柱。auto 时用升降画面目标框竖直位置决定升/降。

        升降柱=右总线独立 ID11，与左臂无关。缺舵机时软失败，不抛异常。
        """
        direction = str(direction or "auto").strip().lower() or "auto"
        # 用户要开开关且升降已见整机：腕视角差用 point/ID3，禁止再动升降柱
        if user_wants_act(self.user_text) and self._lift_sees_instrument():
            return {
                "ok": False,
                "skill": "adjust_view",
                "blocked": True,
                "error": (
                    "升降已看见整机，禁止再动升降台舵机。"
                    "腕只见面板边缘时请 point 精确开关（先摆固定观察位，再扫 ID7）。"
                ),
                "hint": "next=point",
            }
        dry = not self.execute_point
        if os.environ.get("LAB_QA_AUTO_POINT", "").strip() == "1" and self.execute_point:
            dry = False
        if self.lift_adjust_count >= int(os.environ.get("LIFT_ADJUST_MAX", "2")):
            return {
                "ok": False,
                "skill": "adjust_view",
                "error": "本轮升降纠偏次数已用完",
                "lift_adjust_count": self.lift_adjust_count,
            }
        chosen = direction
        bbox = None
        detect_report = None
        if direction in {"auto", "自动"}:
            query = (target or "").strip()
            if not query:
                return {
                    "ok": False,
                    "skill": "adjust_view",
                    "error": "auto 需要 target，才能看升降画面决定升/降",
                }
            detect_report = self.detect([query], "lift")
            hits = [
                item
                for item in (detect_report.get("results") or [])
                if isinstance(item, dict) and item.get("found")
            ]
            if not hits:
                return {
                    "ok": False,
                    "skill": "adjust_view",
                    "error": f"升降画面未找到 {query!r}，无法 auto 升降",
                    "detect": detect_report,
                }
            bbox = hits[0].get("bbox_px")
            suggested = suggest_direction_from_bbox(bbox, image_h=self.height)
            if suggested is None:
                return {
                    "ok": True,
                    "skill": "adjust_view",
                    "skipped": True,
                    "reason": "目标已在画面中部，不必调升降",
                    "bbox_px": bbox,
                    "detect": detect_report,
                }
            chosen = suggested
        try:
            result = nudge_direction(chosen, delta_mm=delta_mm, dry_run=dry)
        except Exception as exc:
            return {
                "ok": False,
                "skill": "adjust_view",
                "error": f"升降柱连接/运动失败（不影响左臂）：{exc}",
                "direction_requested": direction,
                "direction": chosen,
                "bbox_px": bbox,
                "detect": detect_report,
            }
        if result.get("ok") and not result.get("skipped"):
            self.lift_adjust_count += 1
        result["direction_requested"] = direction
        result["direction"] = chosen
        result["bbox_px"] = bbox
        result["lift_adjust_count"] = self.lift_adjust_count
        if detect_report is not None:
            result["detect"] = detect_report
        return result

    def _auto_lift_before_act(self, target: str) -> dict[str, Any] | None:
        """act 前：升降画面目标贴顶/贴底则自动纠一次。"""
        if not target or self.lift_adjust_count >= int(os.environ.get("LIFT_ADJUST_MAX", "2")):
            return None
        if os.environ.get("ACT_AUTO_LIFT", "1").strip() == "0":
            return None
        return self.adjust_view("auto", target=target)

    def _search_reveal(self, target, hit, current_yaw, yaw_to):
        """刚看到后，朝目标在画面里的那一侧再转 15°。搜索到此结束，不在这里居中。"""
        saved = float(current_yaw)
        cx = None
        center = hit.get("pixel_center") if isinstance(hit, dict) else None
        if isinstance(center, (list, tuple)) and center and center[0] is not None:
            cx = float(center[0])
        else:
            bbox = hit.get("bbox_px") if isinstance(hit, dict) else None
            if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                cx = 0.5 * (float(bbox[0]) + float(bbox[2]))
        width = float(self.width or 640)
        # 正偏航=左转。目标在画面左侧就左转过去，在右侧就右转过去。
        if cx is None or abs(cx - width * 0.5) <= width * 0.04:
            print(
                f"刚看到 {target!r}，目标已在画面中间，停在当前朝向结束搜索",
                file=sys.stderr,
            )
            return hit, saved
        extra = 15.0 if cx < width * 0.5 else -15.0
        side = "左" if extra > 0 else "右"
        print(
            f"刚看到 {target!r}，目标在画面{side}侧，再转 {extra:+.0f}° 后结束搜索",
            file=sys.stderr,
        )
        yaw_to(saved + extra)
        detected = self.detect([target], "lift")
        new_hit = None
        for item in detected.get("results") or []:
            if item.get("found") and float(item.get("confidence") or 0) >= SEARCH_MIN_CONF:
                new_hit = item
                break
        if new_hit:
            print(
                f"  再转后确认 uv={new_hit.get('pixel_center')} box={new_hit.get('bbox_px')}",
                file=sys.stderr,
            )
            return new_hit, saved + extra
        print("  再转之后没看到，退回刚看到的角度", file=sys.stderr)
        yaw_to(saved)
        return hit, saved

    def _center_lift_yaw(
        self,
        target: str,
        *,
        dry: bool,
        lekiwi_already_up: bool = False,
    ) -> dict[str, Any]:
        """只转底盘，把升降画面里的目标框心收到水平正中。不升降柱。"""
        steps: list[dict[str, Any]] = []
        started = False
        yaw_sum = 0.0
        last_det: dict[str, Any] = {}
        try:
            for i in range(1, 7):
                detected = self.detect([target], "lift")
                hit = None
                for item in detected.get("results") or []:
                    if item.get("found") and float(item.get("confidence") or 0) >= SEARCH_MIN_CONF:
                        hit = item
                        break
                last_det = hit or {}
                if not hit:
                    return {
                        "ok": False,
                        "centered": False,
                        "error": f"居中时升降画面看不到 {target!r}",
                        "steps": steps,
                        "yaw_deg": yaw_sum,
                    }
                yaw = suggest_yaw_from_bbox(hit.get("bbox_px"), image_w=self.width)
                cx = (hit.get("pixel_center") or [None, None])[0]
                print(
                    f"  画面居中 {i}: uv={hit.get('pixel_center')} "
                    f"yaw={None if yaw is None else round(yaw, 1)}",
                    file=sys.stderr,
                )
                if yaw is None:
                    return {
                        "ok": True,
                        "centered": True,
                        "pixel_center": hit.get("pixel_center"),
                        "bbox_px": hit.get("bbox_px"),
                        "steps": steps,
                        "yaw_deg": yaw_sum,
                    }
                if dry:
                    steps.append({"delta_deg": yaw, "dry_run": True})
                    yaw_sum += float(yaw)
                    break
                if not lekiwi_already_up and not started:
                    ensure_lekiwi_host()
                    started = True
                move = chassis_yaw(float(yaw), manage_lekiwi=False)
                yaw_sum += float(move.get("delta_deg") or yaw)
                steps.append({"delta_deg": yaw, "move": move, "from_cx": cx})
            return {
                "ok": True,
                "centered": False,
                "pixel_center": last_det.get("pixel_center"),
                "bbox_px": last_det.get("bbox_px"),
                "steps": steps,
                "yaw_deg": yaw_sum,
                "note": "转了 6 次仍未到画面正中",
            }
        finally:
            if started:
                stop_lekiwi_host()

    def center_view(self, target: str) -> dict[str, Any]:
        """把目标收到升降视野中部：先竖直升降，仅水平明显偏离才原地偏航。

        硬性：只调高度时绝不启动 lekiwi（lekiwi 启动会把升降柱 home 到 0mm，毁掉已有视野）。
        """
        target = str(target or "").strip()
        if not target:
            return {"ok": False, "skill": "center_view", "error": "center_view 需要 target"}
        dry = not self.execute_point
        if os.environ.get("LAB_QA_AUTO_POINT", "").strip() == "1" and self.execute_point:
            dry = False
        steps: list[dict[str, Any]] = []
        lekiwi_started = False
        try:
            # 先按高度规则看一次，再连续小转，直到框心靠近画面水平正中。
            for i in range(6):
                if i == 0:
                    lift_adj = self.adjust_view("auto", target=target)
                    steps.append({"lift": lift_adj})
                    detect_report = lift_adj.get("detect") or self.detect([target], "lift")
                else:
                    detect_report = self.detect([target], "lift")
                hits = [
                    item
                    for item in (detect_report.get("results") or [])
                    if isinstance(item, dict) and item.get("found")
                ]
                if not hits:
                    return {
                        "ok": False,
                        "skill": "center_view",
                        "error": f"升降画面未找到 {target!r}",
                        "steps": steps,
                        "detect": detect_report,
                    }
                bbox = hits[0].get("bbox_px")
                yaw = suggest_yaw_from_bbox(bbox, image_w=self.width)
                if yaw is None:
                    break
                move: dict[str, Any]
                if dry:
                    move = {"ok": True, "dry_run": True, "delta_deg": float(yaw)}
                else:
                    try:
                        if not lekiwi_started:
                            ensure_lekiwi_host()
                            lekiwi_started = True
                        move = chassis_yaw(float(yaw), manage_lekiwi=False)
                    except Exception as exc:
                        return {
                            "ok": False,
                            "skill": "center_view",
                            "error": f"底盘偏航失败：{exc}",
                            "steps": steps,
                        }
                steps.append({"yaw": move})
            detect_report = self.detect([target], "lift")
            hits = [
                item
                for item in (detect_report.get("results") or [])
                if isinstance(item, dict) and item.get("found")
            ]
            bbox = hits[0].get("bbox_px") if hits else None
            centered = suggest_yaw_from_bbox(bbox, image_w=self.width) is None and (
                suggest_direction_from_bbox(bbox, image_h=self.height) is None
            )
            bias_move: dict[str, Any] | None = None
            if abs(CHASSIS_YAW_BIAS_DEG) >= 0.5:
                if dry:
                    bias_move = {
                        "ok": True,
                        "dry_run": True,
                        "delta_deg": float(CHASSIS_YAW_BIAS_DEG),
                    }
                    steps.append({"yaw_bias": bias_move})
                else:
                    try:
                        if not lekiwi_started:
                            ensure_lekiwi_host()
                            lekiwi_started = True
                        bias_move = chassis_yaw(float(CHASSIS_YAW_BIAS_DEG), manage_lekiwi=False)
                        self._yaw_bias_applied = True
                        steps.append({"yaw_bias": bias_move})
                        print(
                            f"center_view：画面居中后再向右转 "
                            f"{abs(CHASSIS_YAW_BIAS_DEG):.0f}°（偏航 {CHASSIS_YAW_BIAS_DEG:+.1f}°）",
                            file=sys.stderr,
                        )
                    except Exception as exc:
                        bias_move = {
                            "ok": False,
                            "error": str(exc),
                            "delta_deg": CHASSIS_YAW_BIAS_DEG,
                        }
            return {
                "ok": True,
                "skill": "center_view",
                "target": target,
                "centered": centered,
                "bbox_px": bbox,
                "steps": steps,
                "detect": detect_report,
                "lekiwi_used": lekiwi_started,
                "yaw_bias_deg": (
                    float(CHASSIS_YAW_BIAS_DEG) if bias_move and bias_move.get("ok") else 0.0
                ),
                "yaw_bias_move": bias_move,
            }
        finally:
            if lekiwi_started:
                stop_lekiwi_host()

    def range_target(self, target: str) -> dict[str, Any]:
        """双目重新锁定并测距，写入缓存。不移动底盘。act 前由调度调用。"""
        if not target:
            return {"ok": False, "skill": "range", "error": "range 缺少 target"}
        self._release_arm_bus_for_motion()
        from approach_touch import relock_stereo

        measured = relock_stereo(target)
        ok = bool(measured.get("ok"))
        out: dict[str, Any] = {
            "ok": ok,
            "skill": "range",
            "target": target,
            "lift_distance_m": measured.get("lift_distance_m"),
            "ahead_m": measured.get("claw_ahead_m"),
            "wrist_distance_m": measured.get("wrist_distance_m"),
            "wrist_missing": bool(measured.get("wrist_missing")),
            "ray_residual_m": measured.get("ray_residual_m"),
            "error": None if ok else measured.get("error"),
        }
        if ok:
            out["note"] = (
                f"升降距离 {float(measured['lift_distance_m'])*1000:.0f}mm，"
                f"爪尖前方 {float(measured['claw_ahead_m'])*1000:.0f}mm。"
                "这次测距已写入缓存，可以 act。"
            )
        elif measured.get("wrist_missing"):
            out["note"] = "腕相机没看到目标。先 point 或 search，再 range，不要 act。"
        return out

    def ask_knowledge(self, question: str) -> dict[str, Any]:
        """调度主动查知识库。回答放进回传，由下一轮 say 说给用户。"""
        from lab.knowledge import knowledge_available, query_knowledge

        question = str(question or "").strip() or str(self.user_text or "").strip()
        if not question:
            return {"ok": False, "skill": "knowledge", "error": "knowledge 需要 question"}
        if not knowledge_available():
            return {"ok": False, "skill": "knowledge", "error": "知识库未配置"}
        try:
            answer = query_knowledge(question)
        except Exception as exc:
            return {"ok": False, "skill": "knowledge", "question": question, "error": str(exc)}
        if not answer:
            return {
                "ok": True,
                "skill": "knowledge",
                "question": question,
                "answer": "",
                "note": "知识库没有查到相关内容",
            }
        return {
            "ok": True,
            "skill": "knowledge",
            "question": question,
            "answer": answer,
            "note": f"查到 {len(answer)} 字。下一轮用这些事实回答，不要编造。",
        }

    def run_skill(self, skill: dict[str, Any]) -> dict[str, Any]:
        name = str(skill.get("name", "")).strip()
        if name == "look":
            return self.look(str(skill.get("camera", "lift")))
        if name == "detect":
            objects = skill.get("objects") or []
            if isinstance(objects, str):
                objects = [objects]
            return self.detect(
                [str(x) for x in objects],
                skill.get("camera"),
                hint=str(skill.get("hint") or "").strip(),
                trust_user=bool(skill.get("trust_user")),
            )
        if name == "show":
            return self.show(str(skill.get("camera") or self.last_camera))
        if name == "point":
            return self.point(str(skill.get("target", "")).strip())
        if name == "search":
            return self.search(str(skill.get("target", "")).strip())
        if name == "center_view":
            return self.center_view(str(skill.get("target", "")).strip())
        if name == "adjust_view":
            return self.adjust_view(
                str(skill.get("direction") or "auto"),
                target=str(skill.get("target") or "").strip(),
                delta_mm=float(skill["delta_mm"]) if skill.get("delta_mm") is not None else None,
            )
        if name == "range":
            return self.range_target(str(skill.get("target", "")).strip())
        if name == "knowledge":
            return self.ask_knowledge(str(skill.get("question") or skill.get("target") or "").strip())
        if name == "act":
            from lab.verbs import force_power_rocker_landmark

            verb = str(skill.get("verb") or skill.get("action") or "").strip()
            target = str(skill.get("target", "")).strip()
            # 硬性：腕未观察到位禁止 act（否则会瞎认蓝旋钮/无双目缓存）
            if not self.observe_ready and user_wants_act(self.user_text):
                return {
                    "ok": False,
                    "skill": "act",
                    "error": (
                        "腕相机观察位未完成（observe_ready=false），禁止 act。"
                        "请先 point 整机建立腕近景与双目，再打开开关。"
                    ),
                    "blocked": True,
                    "hint": "next=point",
                }
            intent = skill.get("intent")
            target, intent_n = force_power_rocker_landmark(
                target,
                verb=verb,
                intent=str(intent) if intent is not None else None,
                user_text=self.user_text,
            )
            if intent_n is not None:
                intent = intent_n
            bbox = skill.get("bbox_px") or skill.get("bbox")
            if isinstance(bbox, str):
                bbox = [float(x) for x in bbox.split(",") if x.strip()]
            dry = not self.execute_point
            if os.environ.get("LAB_QA_AUTO_POINT", "").strip() == "1" and self.execute_point:
                dry = False
            pre = self._auto_lift_before_act(target)
            touch_stage = "approach" if self.observe_ready else "both"
            result = run_verb(
                verb,
                target=target,
                dry_run=dry,
                bbox_px=list(bbox) if bbox else None,
                nudge_m=float(skill["nudge_m"]) if skill.get("nudge_m") is not None else None,
                twist_deg=float(skill["deg"]) if skill.get("deg") is not None else (
                    float(skill["twist_deg"]) if skill.get("twist_deg") is not None else None
                ),
                lateral_deg=float(skill["lateral_deg"]) if skill.get("lateral_deg") is not None else None,
                touch_stage=touch_stage,
                intent=str(intent) if intent is not None else None,
                user_text=self.user_text,
            )
            if result.get("ok") and not dry:
                self.observe_ready = True
            if pre is not None:
                result = dict(result)
                result["pre_adjust_view"] = pre
            return result
        if name == "done":
            return {"ok": True, "skill": "done"}
        return {"ok": False, "error": f"未知技能 {name}"}


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError:
        return b""


def _read_distance(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"measured": False, "note": "没有读到距离文件"}
    report = data.get("target_range") or {}
    if not report and isinstance(data.get("visual_approach"), dict):
        report = data["visual_approach"].get("target_range") or {}
    distance = report.get("wrist_distance_m")
    method = report.get("method")
    # 双目未成时，饲服里的 fk_from_stored_point 往往挂着不可靠种子，不当成测量。
    if method in {"pending_motion", "wrist_ray_seed", "fk_from_stored_point"} and report.get(
        "ray_residual_m"
    ) is None:
        return {
            "measured": False,
            "method": method,
            "note": report.get("pending_reason")
            or "尚无可靠双目/运动交会，不把饲服估计当测量",
            "wrist_distance_m_estimate": distance,
            "wrist_depth_m_estimate": report.get("wrist_depth_m"),
        }
    if isinstance(distance, (int, float)):
        return {
            "measured": True,
            "wrist_distance_m": distance,
            "wrist_depth_m": report.get("wrist_depth_m"),
            "method": method,
        }
    return {
        "measured": False,
        "method": method,
        "note": report.get("pending_reason") or "距离未测到，不假定厘米数",
    }


def _strip_prior_live_images(messages: list[dict[str, Any]]) -> None:
    """历史轮只保留文字，避免每轮叠两张高清图把上下文撑爆。"""
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        texts = [
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        msg["content"] = "\n".join(t for t in texts if t).strip() or "[上一轮画面已撤下，仅保留文字]"


def _image_content_parts(frames: dict[str, bytes]) -> list[dict[str, Any]]:
    """把 lift/wrist 帧编成多模态 content parts（顺序：升降 → 腕）。"""
    parts: list[dict[str, Any]] = []
    for camera in ("lift", "wrist"):
        jpeg = frames.get(camera)
        if not jpeg:
            continue
        parts.append({"type": "text", "text": f"[{camera} 实时画面]"})
        parts.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii"),
                    "detail": LIVE_IMAGE_DETAIL,
                },
            }
        )
    return parts


def _scheduler_user_message(text: str, live_meta: dict[str, Any], frames: dict[str, bytes]) -> dict[str, Any]:
    header = (
        "[实时画面] 本轮决策前已自动抓取升降台与腕部最新帧（非 skill 回传，不必 look/show）。\n"
        f"meta={json.dumps(live_meta, ensure_ascii=False)}\n\n"
        f"{text}"
    )
    if not AUTO_LIVE_VIEWS:
        return {"role": "user", "content": header}
    parts: list[dict[str, Any]] = [{"type": "text", "text": header}]
    parts.extend(_image_content_parts(frames))
    if len(parts) == 1:
        return {"role": "user", "content": header}
    return {"role": "user", "content": parts}


def handle_utterance(
    agent: LabQaAgent,
    text: str,
    *,
    seed_observe_parent: str | None = None,
    messages: list[dict[str, Any]] | None = None,
    keep_context: bool = False,
    event_sink: list[dict[str, Any]] | None = None,
) -> list[str]:
    """处理一句用户话；可传入 messages 做多轮会话。

    keep_context=True：保留 observe/search 进度（聊天续聊）。
    event_sink：若提供，追加结构化事件供 Web/UI 展示。
    """
    agent.begin_user_turn(text, keep_context=keep_context)
    agent._skill_fail_streak = {}
    if seed_observe_parent:
        # 观察位已在本进程外做完：保留腕近景，交给调度器走下一步（勿再 point 整机）。
        agent.observe_ready = True
        agent.observe_parent = seed_observe_parent
        wrist_jpeg = _read_bytes(WRIST_AFTER)
        if wrist_jpeg:
            agent.frames["wrist"] = wrist_jpeg
    spoken: list[str] = []
    started = time.perf_counter()
    ready_at: float | None = None
    if messages is None:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    elif not messages:
        messages.append({"role": "system", "content": SYSTEM_PROMPT})

    def _emit(kind: str, **payload: Any) -> None:
        if event_sink is not None:
            event_sink.append({"kind": kind, **payload})

    if seed_observe_parent:
        from lab.verbs import force_power_rocker_landmark

        _lm, _intent = force_power_rocker_landmark(
            "", verb="", intent=None, user_text=text
        )
        if user_wants_act(text):
            if _intent == "close":
                act_hint = (
                    "再 act（verb=关闭, intent=close, "
                    "target=「绿色POWER翘板靠近OFF可按区」）"
                )
            else:
                act_hint = (
                    "再 act（verb=打开, intent=open, "
                    "target=「绿色POWER翘板靠近ON可按区」）"
                )
            pending_text = (
                f"用户原话（请始终记住任务）：{text}\n"
                f"[技能回传] point.stage=observe_parent 已完成：整机 {seed_observe_parent!r} "
                f"腕相机已找到目标近景（未做轻微饲进）。\n"
                f"本轮附带 lift+wrist 两张最新图。请据此确认绿色POWER翘板在画面中，"
                f"{act_hint}。\n"
                f"不要 search，不要再 point 整机；地标程序会按开/关强行改写；"
                f"轻微饲进与双目靠近由 act 执行。"
            )
        else:
            pending_text = (
                f"用户原话：{text}\n"
                f"[技能回传] point.stage=observe_parent 已完成：整机 {seed_observe_parent!r} "
                f"腕近景已有。用户尚未要求打开/关闭：请 say 汇报并用 done 询问下一步；禁止 act。"
            )
        ready_at = time.perf_counter()
    else:
        pending_text = f"用户原话：{text}"
    if keep_context:
        pending_text = f"{pending_text}\n{_session_state_hint(agent)}"
    print(
        f"计时 开始 text={text!r} seed_observe={seed_observe_parent!r} "
        f"keep_context={keep_context} wants_act={user_wants_act(text)}",
        file=sys.stderr,
    )
    _emit("user", text=text)
    for turn in range(1, MAX_TURNS + 1):
        t_live = time.perf_counter()
        if AUTO_LIVE_VIEWS:
            live_meta = agent.refresh_live_views()
            # 观察续跑：腕图优先用观察段存盘，避免 live 抓到别的画面丢上下文
            if seed_observe_parent and turn == 1:
                wrist_jpeg = _read_bytes(WRIST_AFTER)
                if wrist_jpeg:
                    agent.frames["wrist"] = wrist_jpeg
            views = live_meta.get("views") or []
            brief = []
            for view in views:
                if not isinstance(view, dict):
                    continue
                cam = view.get("camera")
                if view.get("too_dark"):
                    state = "太暗"
                elif view.get("too_bright"):
                    state = "太亮"
                elif view.get("ok"):
                    state = "正常"
                else:
                    state = "失败"
                brief.append(f"{cam}={state}")
            print(
                f"计时 第{turn}轮抓帧 {time.perf_counter() - t_live:.2f}s "
                + " ".join(brief),
                flush=True,
            )
            _detail_log(
                f"计时 第{turn}轮实时抓帧 {time.perf_counter() - t_live:.2f}s "
                f"views={views}"
            )
        else:
            live_meta = {"ok": False, "views": [], "note": "LAB_QA_AUTO_LIVE_VIEWS=0"}
        _strip_prior_live_images(messages)
        messages.append(_scheduler_user_message(pending_text, live_meta, agent.frames))

        t_llm = time.perf_counter()
        try:
            envelope = _chat(messages)
        except Exception as exc:
            print(f"调度失败：{exc}", file=sys.stderr)
            _emit("error", message=str(exc))
            messages.append(
                {"role": "user", "content": f"上一轮 JSON 无效：{exc}。请只输出约定信封。"}
            )
            pending_text = "请只输出约定 JSON 信封。"
            continue
        skill_names = [
            item.get("name") if isinstance(item, dict) else item
            for item in (envelope.get("skills") or [])
        ]
        print(
            f"计时 第{turn}轮调度 {time.perf_counter() - t_llm:.2f}s "
            f"skills={skill_names}",
            flush=True,
        )
        say_preview = str(envelope.get("say") or "").strip()
        print(
            f"【AI决策·第{turn}轮】{say_preview or '（无对白）'} → {skill_names}",
            flush=True,
        )
        _detail_log(
            f"【AI决策·第{turn}轮】"
            + json.dumps(envelope, ensure_ascii=False)
        )
        _emit("decision", turn=turn, envelope=envelope, skills=skill_names)
        say = str(envelope.get("say") or "").strip()
        skills = envelope.get("skills") or []
        if not isinstance(skills, list):
            skills = []
        pending_see = any(
            isinstance(item, dict) and item.get("name") in {"detect", "knowledge"}
            for item in skills
        )
        if say and not pending_see:
            print(f"回答：{say}", flush=True)
            spoken.append(say)
            _emit("say", text=say, turn=turn)
        elif say and pending_see:
            print(f"忽略抢答（本轮还要 detect/knowledge）：{say}", file=sys.stderr)
        if say_asks_user(say):
            if say not in spoken:
                print(f"回答：{say}", flush=True)
                spoken.append(say)
                _emit("say", text=say, turn=turn)
            print("已暂停：上面这句在问你，等你回复后再继续。", flush=True)
            _emit("await_user", text=say, turn=turn)
            messages.append(
                {"role": "assistant", "content": json.dumps(envelope, ensure_ascii=False)}
            )
            break
        observations = []
        finished = False
        handoff = ""
        for raw in skills:
            if not isinstance(raw, dict):
                continue
            t_skill = time.perf_counter()
            if (
                raw.get("name") == "center_view"
                and observations
                and isinstance(observations[-1].get("result"), dict)
                and observations[-1]["result"].get("skill") == "search"
                and (observations[-1]["result"].get("auto_center") or {}).get("centered")
            ):
                result = {
                    "ok": True,
                    "skill": "center_view",
                    "skipped": True,
                    "note": "search 已转到画面中心并关闭底盘服务，跳过重复 center_view。",
                }
            else:
                result = agent.run_skill(raw)
            elapsed = time.perf_counter() - t_skill
            print(_skill_status(str(raw.get("name")), result, elapsed), flush=True)
            _detail_log(
                f"技能 {raw.get('name')} {elapsed:.2f}s "
                + json.dumps(result, ensure_ascii=False)
            )
            observations.append({"skill": raw, "result": result})
            _emit("skill", turn=turn, skill=raw, result=result)
            if result.get("skill") == "point" and ready_at is None:
                ready_at = time.perf_counter()
            if raw.get("name") == "done" or result.get("skill") == "done":
                finished = True
            if result.get("ask_behind"):
                finished = True
                handoff = str(result.get("note") or "是不是在我身后？")
                break
            if result.get("ok") is False and raw.get("name") != "done":
                sig_target = raw.get("target") or raw.get("objects") or ""
                if isinstance(sig_target, list):
                    sig_target = ",".join(str(x) for x in sig_target)
                sig = f"{raw.get('name')}:{sig_target}"
                agent._skill_fail_streak[sig] = int(agent._skill_fail_streak.get(sig, 0)) + 1
                if result.get("circuit_breaker") or agent._skill_fail_streak[sig] >= 2:
                    finished = True
                    reason = str(result.get("error") or "这一步没有做成").strip()
                    handoff = f"{reason} 我先停下来等你回复：要我再试，还是换个做法？"
                    print(
                        f"同一技能已失败，停止自动循环：{sig}",
                        file=sys.stderr,
                    )
                    break
            elif result.get("ok") and raw.get("name") != "done":
                sig_target = raw.get("target") or raw.get("objects") or ""
                if isinstance(sig_target, list):
                    sig_target = ",".join(str(x) for x in sig_target)
                agent._skill_fail_streak.pop(f"{raw.get('name')}:{sig_target}", None)
        if handoff and handoff not in spoken and not say_asks_user(say):
            print(f"回答：{handoff}", flush=True)
            spoken.append(handoff)
            _emit("await_user", text=handoff, turn=turn)
        messages.append({"role": "assistant", "content": json.dumps(envelope, ensure_ascii=False)})
        if finished or not skills:
            break
        pending_text = (
            "技能回传（纯 JSON，照片不在这条里——下一轮决策前会再自动附带最新实时画面）。\n"
            + _skill_followup_hint(text)
            + "始终记住用户原话任务。\n"
            + json.dumps(observations, ensure_ascii=False)
        )
        agent.pending_images = []
        if turn == MAX_TURNS:
            print("已达调度轮次上限。", file=sys.stderr)
    total = time.perf_counter() - started
    if ready_at is None:
        ready_at = time.perf_counter()
        print("计时 本轮未形成指向计划，以调度结束为准备完成", file=sys.stderr)
    print(f"计时 文本到指向计划 {ready_at - started:.2f}s", file=sys.stderr)
    print(f"计时 文本到调度结束 {total:.2f}s", file=sys.stderr)
    _emit("utterance_done", spoken=spoken, seconds=total)
    return spoken


_NEW_TASK_HINT = re.compile(
    r"我现在有|另外|换一个|新的任务|重新找|帮我找一下|去找一下|帮我找一找"
)


class LabChatSession:
    """跨多句用户话的持久会话：保留消息历史与 observe 状态。

    测距缓存按 task_id 隔离：新任务清空旧 target_range，同任务内找→开可复用本轮测距。
    """

    def __init__(self, agent: LabQaAgent) -> None:
        self.agent = agent
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]
        self.history: list[dict[str, Any]] = []
        self.task_id = self._start_task("session_start")

    def _start_task(self, reason: str) -> str:
        from target_range import begin_range_task

        tid = begin_range_task()
        print(f"新任务测距缓存 task_id={tid}（{reason}）", flush=True)
        return tid

    def _should_start_new_task(self, text: str) -> bool:
        if not self.history:
            return False  # __init__ 已开过
        # 短续聊（打开吧/继续）保留同任务缓存
        if re.match(
            r"^(那|然后|继续|好的|打开吧|帮我打开一下|按一下|是的|嗯|对准|再试|重试)",
            text.strip(),
        ):
            return False
        # 仅明确「换任务/另外找」时清缓存；同一次打开光源过程中禁止因含「光源」就 reset
        if _NEW_TASK_HINT.search(text):
            return True
        return False

    def ask(self, text: str) -> dict[str, Any]:
        text = str(text or "").strip()
        if self._should_start_new_task(text):
            self.task_id = self._start_task("new_user_request")
            # 新任务：冷启动观察状态，避免旧 detect/observe 串味
            self.agent.reset_turn(text)
            print("新任务：已清空 observe/detect 会话缓存", flush=True)
        else:
            print(
                f"续聊保留缓存 observe_ready={self.agent.observe_ready} "
                f"parent={self.agent.observe_parent!r} "
                f"detections={len(self.agent.detections)}",
                flush=True,
            )
        events: list[dict[str, Any]] = []
        spoken = handle_utterance(
            self.agent,
            text,
            messages=self.messages,
            keep_context=True,
            event_sink=events,
        )
        rec = {"user": text, "spoken": spoken, "events": events, "task_id": self.task_id}
        self.history.append(rec)
        return rec


def main() -> int:
    parser = argparse.ArgumentParser(description="实验台问答：模型选技能，程序执行")
    parser.add_argument("text", nargs="?", help="用户一句话；省略则进入多轮输入")
    parser.add_argument("--lift-device", default=LIFT_DEVICE)
    parser.add_argument("--wrist-device", default=WRIST_DEVICE)
    parser.add_argument("--width", type=int, default=CAMERA_WIDTH)
    parser.add_argument("--height", type=int, default=CAMERA_HEIGHT)
    parser.add_argument("--execute", action="store_true", help="允许在确认后启动观察位指向")
    parser.add_argument(
        "--scan",
        action="store_true",
        help="允许 search 环顾；未找到时低速分段前进并在每段后停下识别",
    )
    parser.add_argument(
        "--run-observe-then-resume",
        metavar="TARGET",
        default=None,
        help="先从当前位置做水平观察位（腕相机看到 TARGET），成功后再把结果交回调度器继续",
    )
    args = parser.parse_args()

    agent = LabQaAgent(
        lift_device=args.lift_device,
        wrist_device=args.wrist_device,
        width=args.width,
        height=args.height,
        execute_point=args.execute,
        allow_search=args.scan,
    )
    seed_parent: str | None = None
    if args.run_observe_then_resume:
        parent = str(args.run_observe_then_resume).strip()
        print(f"续跑：先水平观察位 → {parent!r}", file=sys.stderr)
        if not args.execute:
            print("需要 --execute 才能动臂完成观察位。", file=sys.stderr)
            return 2
        motion = agent._run_observe_motion(parent)
        if not motion.get("executed"):
            print(
                f"观察位失败 returncode={motion.get('returncode')}",
                file=sys.stderr,
            )
            return int(motion.get("returncode") or 1)
        plan = {
            "ok": True,
            "skill": "point",
            "stage": "observe_parent",
            "motion_target": parent,
            "executed": True,
        }
        agent._ingest_wrist_after_observe(plan, parent)
        if not plan.get("wrist_image") and not agent.frames.get("wrist"):
            print("观察位完成但没有腕部图", file=sys.stderr)
            return 3
        print(
            f"观察位完成，交回调度器（wrist={plan.get('wrist_image')}）",
            file=sys.stderr,
        )
        seed_parent = parent
    if args.text:
        handle_utterance(agent, args.text, seed_observe_parent=seed_parent)
        return 0
    print(
        "多轮对话：输入问题回车；空行退出。\n"
        "会显示【AI决策】与技能。只找不打开时，AI 应问你下一步再停。\n"
        "动臂请加 --execute；底盘 search 请加 --scan（未命中后会低速分段前进）。"
    )
    session = LabChatSession(agent)
    # 若用了 --run-observe-then-resume，第一句仍走 seed
    first = True
    while True:
        try:
            line = input("你：").strip()
        except UnicodeDecodeError as exc:
            print(f"输入编码错误：{exc}。请用 scripts/lab_qa_chat.py 或网页 -Web。", flush=True)
            continue
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            return 0
        if first and seed_parent:
            handle_utterance(
                agent,
                line,
                seed_observe_parent=seed_parent,
                messages=session.messages,
                keep_context=True,
            )
            first = False
        else:
            session.ask(line)
            first = False


if __name__ == "__main__":
    raise SystemExit(main())

