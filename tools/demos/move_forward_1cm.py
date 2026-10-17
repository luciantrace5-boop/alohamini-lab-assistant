#!/usr/bin/env python3
import argparse
import time
from examples.debug.wheels import OmniTeleop, body_to_wheel_raw

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", default="/dev/ttyACM0")
    p.add_argument("--speed", type=float, default=0.05)
    p.add_argument("--distance", type=float, default=0.01)
    a = p.parse_args()

    duration = a.distance / a.speed
    print(f"将低速前进约 {a.distance*100:.1f} 厘米，持续 {duration:.2f} 秒")
    if input("确认安全后输入 MOVE：").strip().upper() != "MOVE":
        print("已取消")
        return

    robot = OmniTeleop(a.port)
    try:
        robot.connect()
        cmd = body_to_wheel_raw(a.speed, 0.0, 0.0)
        start = time.monotonic()
        while time.monotonic() - start < duration:
            for name, value in cmd.items():
                robot.bus.write("Goal_Velocity", name, value, normalize=False)
            time.sleep(0.02)
    except KeyboardInterrupt:
        print("收到 Ctrl+C，立即停车")
    finally:
        robot.stop()
        robot.close()
        print("底盘已停止")

if __name__ == "__main__":
    main()
