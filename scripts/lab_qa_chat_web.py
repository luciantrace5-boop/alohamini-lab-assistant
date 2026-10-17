#!/usr/bin/env python3
"""简易网页聊天：在派上起 HTTP，浏览器里多轮对话并展示 skills。

  PYTHONPATH=.:src LAB_QA_AUTO_POINT=1 \\
    .venv/bin/python -u scripts/lab_qa_chat_web.py --execute --scan --port 8765

浏览器打开：http://<树莓派IP>:8765
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("LAB_QA_AUTO_POINT", "1")

from lab_qa_agent import (  # noqa: E402
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    LIFT_DEVICE,
    WRIST_DEVICE,
    LabChatSession,
    LabQaAgent,
)

HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>AlohaMini 实验台对话</title>
<style>
  :root { --bg:#0f1419; --card:#1a2332; --fg:#e7ecf3; --muted:#8b9bb4; --acc:#3d9cf0; --ok:#3ecf8e; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: "Segoe UI", "PingFang SC", sans-serif; background:var(--bg); color:var(--fg); }
  header { padding:16px 20px; border-bottom:1px solid #243044; }
  header h1 { margin:0; font-size:18px; font-weight:600; }
  header p { margin:6px 0 0; color:var(--muted); font-size:13px; }
  #log { height: calc(100vh - 140px); overflow:auto; padding:16px 20px; }
  .msg { margin:0 0 14px; max-width:820px; }
  .msg.user .bubble { background:#243b53; }
  .msg.ai .bubble { background:var(--card); border:1px solid #2a3a52; }
  .bubble { padding:10px 12px; border-radius:10px; white-space:pre-wrap; line-height:1.45; }
  .meta { font-size:12px; color:var(--muted); margin:0 0 4px; }
  .skills { font-size:12px; color:var(--ok); margin-top:6px; }
  .decision { font-size:11px; color:var(--muted); margin-top:8px; overflow:auto; max-height:180px;
    background:#0c1118; padding:8px; border-radius:6px; }
  form { display:flex; gap:8px; padding:12px 20px; border-top:1px solid #243044; background:#121820; }
  input[type=text] { flex:1; padding:10px 12px; border-radius:8px; border:1px solid #334155;
    background:#0c1118; color:var(--fg); font-size:15px; }
  button { padding:10px 16px; border:0; border-radius:8px; background:var(--acc); color:#fff;
    font-weight:600; cursor:pointer; }
  button:disabled { opacity:0.5; cursor:wait; }
</style>
</head>
<body>
<header>
  <h1>AlohaMini · 实验台 AI 对话</h1>
  <p>可先说「帮我找光纤光源」；找到后它会问你下一步，再说「帮我打开 POWER」。</p>
</header>
<div id="log"></div>
<form id="f">
  <input id="q" type="text" placeholder="输入指令…" autocomplete="off" autofocus/>
  <button type="submit" id="go">发送</button>
</form>
<script>
const log = document.getElementById('log');
const f = document.getElementById('f');
const q = document.getElementById('q');
const go = document.getElementById('go');
function add(role, html) {
  const d = document.createElement('div');
  d.className = 'msg ' + role;
  d.innerHTML = html;
  log.appendChild(d);
  log.scrollTop = log.scrollHeight;
}
f.onsubmit = async (e) => {
  e.preventDefault();
  const text = q.value.trim();
  if (!text) return;
  q.value = '';
  add('user', `<div class="meta">你</div><div class="bubble">${text.replace(/</g,'&lt;')}</div>`);
  go.disabled = true;
  try {
    const r = await fetch('/api/chat', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({text})
    });
    const data = await r.json();
    if (data.error) {
      add('ai', `<div class="meta">错误</div><div class="bubble">${data.error}</div>`);
    } else {
      const says = (data.spoken||[]).join('\\n') || '(本轮无文本回答)';
      const skills = (data.skills||[]).join(' → ') || '—';
      let dec = '';
      for (const ev of (data.events||[])) {
        if (ev.kind === 'decision') {
          dec += `<div class="decision">第${ev.turn}轮决策\\n${JSON.stringify(ev.envelope,null,2)}</div>`;
        }
      }
      add('ai', `<div class="meta">助手</div><div class="bubble">${says.replace(/</g,'&lt;')}</div>
        <div class="skills">skills: ${skills}</div>${dec}`);
    }
  } catch (err) {
    add('ai', `<div class="meta">错误</div><div class="bubble">${err}</div>`);
  }
  go.disabled = false;
  q.focus();
};
</script>
</body>
</html>
"""

_lock = threading.Lock()
_session: LabChatSession | None = None


def _get_session(execute: bool, scan: bool) -> LabChatSession:
    global _session
    if _session is None:
        agent = LabQaAgent(
            lift_device=LIFT_DEVICE,
            wrist_device=WRIST_DEVICE,
            width=CAMERA_WIDTH,
            height=CAMERA_HEIGHT,
            execute_point=execute,
            allow_search=scan,
        )
        _session = LabChatSession(agent)
    return _session


class Handler(BaseHTTPRequestHandler):
    execute = False
    scan = False

    def log_message(self, fmt: str, *args) -> None:  # quieter
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in {"/", "/index.html"}:
            body = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path != "/api/chat":
            self.send_error(404)
            return
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
            text = str(payload.get("text") or "").strip()
            if not text:
                raise ValueError("空消息")
            with _lock:
                session = _get_session(self.execute, self.scan)
                rec = session.ask(text)
            skills = [
                (ev.get("skill") or {}).get("name")
                for ev in rec.get("events") or []
                if ev.get("kind") == "skill"
            ]
            out = {
                "spoken": rec.get("spoken") or [],
                "skills": skills,
                "events": rec.get("events") or [],
            }
        except Exception as exc:
            out = {"error": str(exc)}
        body = json.dumps(out, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--execute", action="store_true")
    p.add_argument("--scan", action="store_true")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    Handler.execute = args.execute
    Handler.scan = args.scan
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(
        f"Web 对话已启动 http://0.0.0.0:{args.port}/  execute={args.execute} scan={args.scan}",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n停止。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
