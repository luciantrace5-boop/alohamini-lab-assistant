"""Send a zero-velocity burst to the base. Safe to run repeatedly.

Used as the emergency-stop / clean-shutdown helper, so that stopping never
depends on heredoc quoting through SSH (which breaks on CRLF line endings).
"""
import json
import time

import zmq

ctx = zmq.Context()
sock = ctx.socket(zmq.PUSH)
sock.setsockopt(zmq.LINGER, 0)
sock.connect("tcp://127.0.0.1:5555")
time.sleep(0.3)
stop = json.dumps({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
for _ in range(80):
    sock.send_string(stop)
    time.sleep(0.05)
sock.close(0)
ctx.term()
print("STOP_SENT")
