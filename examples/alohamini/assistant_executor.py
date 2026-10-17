#!/usr/bin/env python3
"""
assistant_executor.py

小型本地执行器 PoC：启动一个简单的 HTTP 服务，接受 JSON 动作序列并通过 ZMQ PUSH 发到 Host。

注意：不要把 API key 直接粘贴到聊天中。若需要调用远端 LLM，请把密钥放到环境变量 `LLM_API_KEY`，并设置 `LLM_API_URL`。
"""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse

import zmq

ZMQ_ADDR = os.environ.get("LEKIWI_ZMQ_ADDR", "tcp://127.0.0.1:5555")

ctx = zmq.Context()
push_sock = ctx.socket(zmq.PUSH)
push_sock.connect(ZMQ_ADDR)


def send_zmq(payload: dict):
    try:
        print(f"[ZMQ] Sending: {payload}")
        push_sock.send_json(payload)
        print(f"[ZMQ] Sent successfully")
    except Exception as e:
        # best-effort send
        print(f"[ZMQ] send failed: {e}")


class ExecutorHandler(BaseHTTPRequestHandler):
    def _set_json_response(self, code=200):
        self.send_response(code)
        self.send_header('Content-type', 'application/json')
        self.end_headers()

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != '/execute':
            self._set_json_response(404)
            self.wfile.write(json.dumps({"error": "not found"}).encode())
            return

        length = int(self.headers.get('content-length', 0))
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode())
        except Exception as e:
            self._set_json_response(400)
            self.wfile.write(json.dumps({"error": "invalid json", "detail": str(e)}).encode())
            return

        # basic validation
        actions = data.get('actions')
        if not isinstance(actions, list):
            self._set_json_response(400)
            self.wfile.write(json.dumps({"error": "actions must be a list"}).encode())
            return

        # optional simulate flag
        simulate = bool(data.get('simulate', False))

        # execute actions sequentially
        timers = []

        # 标记是否有延迟的 stop 需要等待
        has_delayed_stop = False

        for a in actions:
            typ = a.get('type')
            if typ == 'base_move':
                x = float(a.get('x_vel', 0.0))
                y = float(a.get('y_vel', 0.0))
                theta = float(a.get('theta_vel', 0.0))
                duration = float(a.get('duration', 0.0)) if a.get('duration') is not None else 0.0

                payload = {
                    "type": "base_move",
                    "x.vel": x,
                    "y.vel": y,
                    "theta.vel": theta,
                }

                if simulate:
                    print("[SIM] send", payload)
                else:
                    print("[REAL] send", payload)
                    send_zmq(payload)

                if duration and duration > 0:
                    # schedule stop after duration
                    t = threading.Timer(duration, lambda: send_zmq({"type": "stop"}))
                    t.start()
                    timers.append(t)
                    has_delayed_stop = True
                    # 跳过紧随其后的 stop 动作（因为 Timer 会处理）
                    # 找到下一个 stop 并跳过
                    continue

            elif typ == 'stop':
                # 如果前面有 duration，且这是紧随其后的 stop，则跳过
                if has_delayed_stop:
                    print("[SKIP] stop (will be handled by timer)")
                    has_delayed_stop = False
                    continue
                if simulate:
                    print("[SIM] stop")
                else:
                    send_zmq({"type": "stop"})

            elif typ == 'stop':
                if simulate:
                    print("[SIM] stop")
                else:
                    send_zmq({"type": "stop"})

            elif typ == 'joint':
                joint = a.get('joint')
                pos = int(a.get('pos', 0))
                payload = {"type": "joint", "joint": joint, "pos": pos}
                if simulate:
                    print("[SIM] send", payload)
                else:
                    send_zmq(payload)

            elif typ == 'lift':
                h = float(a.get('height_mm', 0.0))
                payload = {"type": "lift", "height_mm": h}
                if simulate:
                    print("[SIM] send", payload)
                else:
                    send_zmq(payload)

            elif typ == 'wait':
                # blocking wait in sequence
                d = float(a.get('duration', 0.0))
                if d > 0:
                    threading.Event().wait(d)

            else:
                # unknown action: skip
                print("unknown action", a)

        self._set_json_response(200)
        self.wfile.write(json.dumps({"status": "ok"}).encode())


def run_server(host='127.0.0.1', port=8765):
    server_address = (host, port)
    httpd = HTTPServer(server_address, ExecutorHandler)
    print(f"assistant_executor running on http://{host}:{port} -> ZMQ {ZMQ_ADDR}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    httpd.server_close()


if __name__ == '__main__':
    run_server()
