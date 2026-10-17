#!/usr/bin/env python3
"""检查 host 发送的观测数据"""
import zmq
import json

ZMQ_OBS_ADDR = "tcp://127.0.0.1:5556"

def main():
    ctx = zmq.Context()
    sock = ctx.socket(zmq.PULL)
    sock.connect(ZMQ_OBS_ADDR)

    print("连接观测端口，等待数据...")
    print("按 Ctrl+C 退出\n")

    try:
        while True:
            msg = sock.recv_string()
            obs = json.loads(msg)

            # 只显示舵机相关的数据
            print("=" * 60)
            print("观测数据:")
            for key, value in sorted(obs.items()):
                if isinstance(value, (int, float)) and not key.startswith("camera"):
                    print(f"  {key}: {value}")
            print()

    except KeyboardInterrupt:
        print("\n退出")
    finally:
        sock.close()
        ctx.term()

if __name__ == "__main__":
    main()
