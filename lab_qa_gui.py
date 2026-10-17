#!/usr/bin/env python3
"""实验台问答 Web 控制台：输入问题、看调度日志与实时画面。

依赖：仅标准库 + 现有 lab_qa_agent。
启动后浏览器打开 http://<主机>:8765
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
if str(PROJECT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR / "src"))

from lab_qa_agent import (  # noqa: E402
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    LIFT_DEVICE,
    WRIST_DEVICE,
    LabQaAgent,
    handle_utterance,
)

FRAME_DIR = Path("/tmp/lab_qa_gui")
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8765


class _TeeStream:
    def __init__(self, original, sink: "GuiState", stream_name: str) -> None:
        self._original = original
        self._sink = sink
        self._name = stream_name

    def write(self, data: str) -> int:
        if data:
            self._sink.push_log(data, stream=self._name)
        try:
            return self._original.write(data)
        except Exception:
            return len(data)

    def flush(self) -> None:
        try:
            self._original.flush()
        except Exception:
            pass

    def fileno(self) -> int:
        return self._original.fileno()

    def isatty(self) -> bool:
        return False


class GuiState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.log_q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=2000)
        self.busy = False
        self.last_question = ""
        self.last_answers: list[str] = []
        self.last_error = ""
        self.started_at = 0.0
        self.finished_at = 0.0
        self.execute = False
        self.scan = False
        self.agent: LabQaAgent | None = None
        self._seq = 0
        FRAME_DIR.mkdir(parents=True, exist_ok=True)

    def push_log(self, text: str, *, stream: str = "out", kind: str = "log") -> None:
        for line in text.replace("\r\n", "\n").split("\n"):
            if line == "" and text.endswith("\n") is False:
                continue
            self._seq += 1
            item = {
                "id": self._seq,
                "t": time.strftime("%H:%M:%S"),
                "stream": stream,
                "kind": kind,
                "text": line,
            }
            try:
                self.log_q.put_nowait(item)
            except queue.Full:
                try:
                    self.log_q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.log_q.put_nowait(item)
                except queue.Full:
                    pass

    def save_frames(self, agent: LabQaAgent) -> None:
        for name, blob in agent.frames.items():
            if not blob:
                continue
            path = FRAME_DIR / f"{name}.jpg"
            try:
                path.write_bytes(blob)
            except OSError:
                pass

    def model_info(self) -> dict[str, Any]:
        return {
            "vision_model": os.environ.get("VISION_MODEL", ""),
            "vision_api_url": os.environ.get("VISION_API_URL", ""),
            "thinking": os.environ.get("LAB_QA_ENABLE_THINKING", "").strip() == "1",
            "auto_live": os.environ.get("LAB_QA_AUTO_LIVE_VIEWS", "1").strip() != "0",
            "auto_point": os.environ.get("LAB_QA_AUTO_POINT", "").strip() == "1",
            "timeout_s": os.environ.get("VISION_API_TIMEOUT", "120"),
            "busy": self.busy,
            "execute": self.execute,
            "scan": self.scan,
            "last_question": self.last_question,
            "last_answers": list(self.last_answers),
            "last_error": self.last_error,
            "frames": {
                "lift": (FRAME_DIR / "lift.jpg").exists(),
                "wrist": (FRAME_DIR / "wrist.jpg").exists(),
            },
        }


STATE = GuiState()


def _build_agent(*, execute: bool, scan: bool) -> LabQaAgent:
    agent = LabQaAgent(
        lift_device=os.environ.get("LAB_QA_LIFT_DEVICE", LIFT_DEVICE),
        wrist_device=os.environ.get("LAB_QA_WRIST_DEVICE", WRIST_DEVICE),
        width=int(os.environ.get("LAB_QA_WIDTH", CAMERA_WIDTH)),
        height=int(os.environ.get("LAB_QA_HEIGHT", CAMERA_HEIGHT)),
        execute_point=execute,
        allow_search=scan,
    )
    # 抓帧后落盘，供 UI 刷新
    orig = agent.refresh_live_views

    def wrapped() -> dict[str, Any]:
        meta = orig()
        STATE.save_frames(agent)
        return meta

    agent.refresh_live_views = wrapped  # type: ignore[method-assign]
    return agent


def _run_question(text: str, *, execute: bool, scan: bool) -> None:
    with STATE.lock:
        if STATE.busy:
            STATE.push_log("已有任务在跑，请稍候。", stream="err", kind="error")
            return
        STATE.busy = True
        STATE.last_question = text
        STATE.last_answers = []
        STATE.last_error = ""
        STATE.started_at = time.time()
        STATE.finished_at = 0.0
        STATE.execute = execute
        STATE.scan = scan

    STATE.push_log(f"—— 提问：{text}", kind="user")
    STATE.push_log(
        f"模式：execute={'开' if execute else '关'}  scan={'开' if scan else '关'}  "
        f"model={os.environ.get('VISION_MODEL', '?')}",
        kind="meta",
    )
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = _TeeStream(old_out, STATE, "out")
    sys.stderr = _TeeStream(old_err, STATE, "err")
    try:
        # 动臂默认自动确认，避免 GUI 卡在终端输入
        if execute and not os.environ.get("LAB_QA_AUTO_POINT"):
            os.environ["LAB_QA_AUTO_POINT"] = "1"
            STATE.push_log("已自动设置 LAB_QA_AUTO_POINT=1（GUI 动臂免确认）", kind="meta")
        agent = _build_agent(execute=execute, scan=scan)
        STATE.agent = agent
        answers = handle_utterance(agent, text)
        STATE.save_frames(agent)
        STATE.last_answers = list(answers or [])
        if answers:
            for say in answers:
                STATE.push_log(f"回答：{say}", kind="answer")
        else:
            STATE.push_log("本轮无面向用户的回答文本（可能只有技能回传）。", kind="meta")
        STATE.push_log("—— 本轮结束 ——", kind="meta")
    except Exception as exc:
        STATE.last_error = str(exc)
        STATE.push_log(f"失败：{exc}", stream="err", kind="error")
    finally:
        sys.stdout = old_out
        sys.stderr = old_err
        with STATE.lock:
            STATE.busy = False
            STATE.finished_at = time.time()


PAGE_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>AlohaMini 实验台问答</title>
<style>
:root {
  --bg: #0f1419;
  --panel: #1a222c;
  --line: #2c3848;
  --text: #e7eef7;
  --muted: #8b9bb0;
  --accent: #3d9cf0;
  --ok: #3ecf8e;
  --warn: #e6b84d;
  --err: #f07178;
  --user: #7aa2f7;
}
* { box-sizing: border-box; }
body {
  margin: 0; font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
  background: radial-gradient(1200px 600px at 10% -10%, #1b2a3d 0%, var(--bg) 55%);
  color: var(--text); min-height: 100vh;
}
header {
  display: flex; flex-wrap: wrap; gap: 12px; align-items: center;
  justify-content: space-between; padding: 16px 20px; border-bottom: 1px solid var(--line);
}
h1 { margin: 0; font-size: 1.15rem; font-weight: 650; letter-spacing: .02em; }
.badge {
  display: inline-flex; gap: 8px; align-items: center; flex-wrap: wrap;
  font-size: .82rem; color: var(--muted);
}
.badge strong { color: var(--ok); font-weight: 600; }
.layout {
  display: grid; grid-template-columns: 1.1fr 1fr; gap: 14px; padding: 14px 20px 24px;
}
@media (max-width: 980px) { .layout { grid-template-columns: 1fr; } }
.card {
  background: color-mix(in srgb, var(--panel) 92%, #000); border: 1px solid var(--line);
  border-radius: 12px; padding: 14px; min-height: 0;
}
.card h2 { margin: 0 0 10px; font-size: .95rem; color: var(--muted); font-weight: 600; }
.cams { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 14px; }
.cam {
  background: #0b1016; border: 1px solid var(--line); border-radius: 10px; overflow: hidden;
}
.cam .label { padding: 6px 10px; font-size: .75rem; color: var(--muted); border-bottom: 1px solid var(--line); }
.cam img { width: 100%; aspect-ratio: 4/3; object-fit: contain; background: #000; display: block; }
textarea {
  width: 100%; min-height: 88px; resize: vertical; border-radius: 10px; border: 1px solid var(--line);
  background: #0b1016; color: var(--text); padding: 10px 12px; font-size: .95rem;
}
.row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-top: 10px; }
label.chk { font-size: .85rem; color: var(--muted); display: inline-flex; gap: 6px; align-items: center; }
button {
  border: 0; border-radius: 10px; padding: 10px 16px; font-weight: 600; cursor: pointer;
  background: var(--accent); color: #041018;
}
button:disabled { opacity: .45; cursor: not-allowed; }
button.ghost { background: transparent; color: var(--muted); border: 1px solid var(--line); }
#answers {
  margin-top: 12px; padding: 10px 12px; border-radius: 10px; background: #0b1016;
  border: 1px solid var(--line); min-height: 52px; white-space: pre-wrap; line-height: 1.45;
}
#log {
  font-family: ui-monospace, Consolas, "Sarasa Mono SC", monospace; font-size: .78rem;
  line-height: 1.45; height: min(70vh, 640px); overflow: auto; white-space: pre-wrap;
  background: #0b1016; border-radius: 10px; border: 1px solid var(--line); padding: 10px;
}
.l-user { color: var(--user); }
.l-answer { color: var(--ok); font-weight: 600; }
.l-error { color: var(--err); }
.l-meta { color: var(--warn); }
.l-err { color: #c9a0a5; }
.hint { font-size: .8rem; color: var(--muted); margin-top: 8px; }
</style>
</head>
<body>
<header>
  <h1>AlohaMini 实验台问答</h1>
  <div class="badge" id="modelBadge">加载模型信息…</div>
</header>
<main class="layout">
  <section class="card">
    <h2>现场画面</h2>
    <div class="cams">
      <div class="cam"><div class="label">升降台 lift</div><img id="imgLift" alt="lift"/></div>
      <div class="cam"><div class="label">腕部 wrist</div><img id="imgWrist" alt="wrist"/></div>
    </div>
    <h2>提问</h2>
    <textarea id="q" placeholder="例如：画面里有没有光纤光源？ / 打开光纤光源开关"></textarea>
    <div class="row">
      <label class="chk"><input type="checkbox" id="execute"/> 允许动臂 (--execute)</label>
      <label class="chk"><input type="checkbox" id="scan"/> 允许底盘搜 (--scan)</label>
      <button id="askBtn" onclick="ask()">发送</button>
      <button class="ghost" onclick="clearLog()">清空日志</button>
    </div>
    <div class="hint">默认只调度+看图，不碰电机。勾选「允许动臂」才会执行 point/act。</div>
    <h2 style="margin-top:14px">本轮回答</h2>
    <div id="answers">（等待提问）</div>
  </section>
  <section class="card">
    <h2>AI 工作日志（调度 / 技能 / 计时）</h2>
    <div id="log"></div>
  </section>
</main>
<script>
const logEl = document.getElementById('log');
let es;

function appendLog(item) {
  const div = document.createElement('div');
  const kind = item.kind || 'log';
  const stream = item.stream || 'out';
  div.className = kind === 'user' ? 'l-user'
    : kind === 'answer' ? 'l-answer'
    : kind === 'error' ? 'l-error'
    : kind === 'meta' ? 'l-meta'
    : stream === 'err' ? 'l-err' : '';
  const text = item.text === '' ? ' ' : item.text;
  div.textContent = `[${item.t}] ${text}`;
  logEl.appendChild(div);
  logEl.scrollTop = logEl.scrollHeight;
}

function clearLog() { logEl.innerHTML = ''; }

async function refreshStatus() {
  try {
    const r = await fetch('/api/status');
    const s = await r.json();
    const badge = document.getElementById('modelBadge');
    badge.innerHTML = `模型 <strong>${s.vision_model || '?'}</strong>
      · API ${s.vision_api_url || '?'}
      · thinking ${s.thinking ? '开' : '关'}
      · 实时帧 ${s.auto_live ? '开' : '关'}
      · ${s.busy ? '运行中…' : '空闲'}`;
    document.getElementById('askBtn').disabled = !!s.busy;
    if (s.last_answers && s.last_answers.length) {
      document.getElementById('answers').textContent = s.last_answers.join('\\n');
    } else if (s.last_error) {
      document.getElementById('answers').textContent = '错误：' + s.last_error;
    }
    const bust = Date.now();
    if (s.frames && s.frames.lift) document.getElementById('imgLift').src = '/api/frame/lift?t=' + bust;
    if (s.frames && s.frames.wrist) document.getElementById('imgWrist').src = '/api/frame/wrist?t=' + bust;
  } catch (e) {}
}

async function ask() {
  const text = document.getElementById('q').value.trim();
  if (!text) return;
  document.getElementById('answers').textContent = '调度中…';
  const body = {
    text,
    execute: document.getElementById('execute').checked,
    scan: document.getElementById('scan').checked,
  };
  const r = await fetch('/api/ask', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body),
  });
  const j = await r.json();
  if (!j.ok) {
    document.getElementById('answers').textContent = j.error || '提交失败';
  }
  refreshStatus();
}

function connectEvents() {
  if (es) es.close();
  es = new EventSource('/api/events');
  es.onmessage = (ev) => {
    try { appendLog(JSON.parse(ev.data)); } catch (e) {}
  };
  es.onerror = () => { setTimeout(connectEvents, 1500); };
}

document.getElementById('q').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); ask(); }
});
connectEvents();
refreshStatus();
setInterval(refreshStatus, 2000);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "LabQaGui/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: Any) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send(code, data, "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        if path in {"/", "/index.html"}:
            self._send(200, PAGE_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/status":
            self._json(200, STATE.model_info())
            return
        if path.startswith("/api/frame/"):
            name = path.rsplit("/", 1)[-1]
            if name not in {"lift", "wrist"}:
                self._json(404, {"ok": False, "error": "unknown frame"})
                return
            file_path = FRAME_DIR / f"{name}.jpg"
            if not file_path.exists():
                self.send_response(404)
                self.end_headers()
                return
            blob = file_path.read_bytes()
            self._send(200, blob, "image/jpeg")
            return
        if path == "/api/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                self.wfile.write(b": connected\n\n")
                self.wfile.flush()
                while True:
                    try:
                        item = STATE.log_q.get(timeout=15.0)
                        payload = json.dumps(item, ensure_ascii=False)
                        self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except queue.Empty:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                return
            return
        self._json(404, {"ok": False, "error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/ask":
            self._json(404, {"ok": False, "error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            qs = parse_qs(raw.decode("utf-8", errors="ignore"))
            body = {k: (v[0] if v else "") for k, v in qs.items()}
        text = str(body.get("text") or "").strip()
        if not text:
            self._json(400, {"ok": False, "error": "text 为空"})
            return
        if STATE.busy:
            self._json(409, {"ok": False, "error": "已有任务在运行"})
            return
        execute = bool(body.get("execute"))
        scan = bool(body.get("scan"))
        threading.Thread(
            target=_run_question,
            args=(text,),
            kwargs={"execute": execute, "scan": scan},
            daemon=True,
        ).start()
        self._json(200, {"ok": True, "queued": True})


def main() -> int:
    parser = argparse.ArgumentParser(description="实验台问答 Web GUI")
    parser.add_argument("--host", default=os.environ.get("LAB_QA_GUI_HOST", DEFAULT_HOST))
    parser.add_argument("--port", type=int, default=int(os.environ.get("LAB_QA_GUI_PORT", DEFAULT_PORT)))
    args = parser.parse_args()

    model = os.environ.get("VISION_MODEL", "")
    url = os.environ.get("VISION_API_URL", "")
    if not model or not url or not os.environ.get("VISION_API_KEY"):
        print("请先 source ~/.config/alohamini/vision.env", file=sys.stderr)
        return 2

    STATE.push_log(
        f"控制台就绪 · model={model} · api={url} · thinking="
        f"{'开' if os.environ.get('LAB_QA_ENABLE_THINKING', '').strip() == '1' else '关'}",
        kind="meta",
    )
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Lab QA GUI → http://{args.host}:{args.port}/", flush=True)
    print(f"当前模型：{model}", flush=True)
    print("浏览器打开上述地址；Ctrl+C 退出。", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已退出。", flush=True)
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
