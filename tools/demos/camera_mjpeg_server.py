#!/usr/bin/env python3
"""将服务器上的 V4L2 摄像头以 MJPEG 形式安全地提供给本地浏览器。

默认只监听 127.0.0.1。请通过 SSH 隧道访问，不要直接将端口暴露到公网：
    ssh -N -L 8088:127.0.0.1:8088 ps@10.92.2.135
随后在本地浏览器打开 http://127.0.0.1:8088
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from http import server

import cv2


HTML = """<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>
<title>AlohaMini Camera</title><style>body{margin:0;background:#111;color:#eee;font-family:sans-serif}
main{max-width:960px;margin:24px auto;text-align:center}img{width:100%;height:auto;border:1px solid #555}
</style></head><body><main><h2>AlohaMini 实时相机</h2><img src='/stream.mjpg'></main></body></html>""".encode("utf-8")


class FrameStore:
    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.frame: bytes | None = None
        self.sequence = 0

    def put(self, frame: bytes) -> None:
        with self.condition:
            self.frame = frame
            self.sequence += 1
            self.condition.notify_all()

    def wait_next(self, previous_sequence: int) -> tuple[int, bytes | None]:
        with self.condition:
            self.condition.wait_for(lambda: self.sequence != previous_sequence, timeout=2.0)
            return self.sequence, self.frame


class CameraReader(threading.Thread):
    def __init__(self, device: str, width: int, height: int, fps: float, frames: FrameStore) -> None:
        super().__init__(daemon=True)
        self.device = device
        self.width = width
        self.height = height
        self.interval_s = 1.0 / fps
        self.frames = frames
        self.stop_event = threading.Event()
        self.error: str | None = None
        self.capture: cv2.VideoCapture | None = None

    def run(self) -> None:
        capture = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        self.capture = capture
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if not capture.isOpened():
            self.error = f"无法打开摄像头 {self.device}"
            return
        while not self.stop_event.is_set():
            began = time.monotonic()
            ok, image = capture.read()
            if not ok or image is None:
                self.error = f"无法读取摄像头 {self.device}"
                time.sleep(0.2)
                continue
            encoded, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if encoded:
                self.frames.put(data.tobytes())
            self.stop_event.wait(max(0.0, self.interval_s - (time.monotonic() - began)))
        capture.release()

    def stop(self) -> None:
        self.stop_event.set()


def handler_factory(frames: FrameStore, reader: CameraReader):
    class Handler(server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            print(f"{self.address_string()} - {format % args}")

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(HTML)))
                self.end_headers()
                self.wfile.write(HTML)
                return
            if self.path != "/stream.mjpg":
                self.send_error(404)
                return
            if reader.error and frames.frame is None:
                self.send_error(503, reader.error)
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            sequence = -1
            try:
                while not reader.stop_event.is_set():
                    sequence, frame = frames.wait_next(sequence)
                    if frame is None:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode())
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="AlohaMini 本地 MJPEG 摄像头预览")
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=15.0)
    args = parser.parse_args()
    if args.port < 1 or args.port > 65535 or args.fps <= 0:
        parser.error("端口必须在 1 到 65535，fps 必须大于 0")

    frames = FrameStore()
    reader = CameraReader(args.device, args.width, args.height, args.fps, frames)
    reader.start()
    time.sleep(0.2)
    if reader.error:
        print(reader.error, file=sys.stderr)
        reader.stop()
        raise SystemExit(1)

    httpd = server.ThreadingHTTPServer(("127.0.0.1", args.port), handler_factory(frames, reader))
    print(f"摄像头流运行在 http://127.0.0.1:{args.port}")
    print("请从本地使用 SSH 隧道访问；按 Ctrl+C 停止。")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n正在停止摄像头流...")
    finally:
        reader.stop()
        httpd.server_close()


if __name__ == "__main__":
    main()
