import time
from lerobot.robots.alohamini import LeKiwi
from lerobot.robots.alohamini.config_lekiwi import LeKiwiConfig

print("🤖 创建配置...")
config = LeKiwiConfig()
config.id = "AlohaMiniRobot"
config.robot_model = "alohamini1"
config.no_follower = False

print("🤖 连接机器人...")
robot = LeKiwi(config)
robot.connect()
print("✅ 连接成功")

# ✅ 左臂 shoulder_lift 动一下（正确参数顺序）
print("➡️  左肩抬升")
robot.left_bus.write("Goal_Position", "arm_left_shoulder_lift", 1133)
time.sleep(2)

print("🔁  回到中位")
robot.left_bus.write("Goal_Position", "arm_left_shoulder_lift", 1533)
time.sleep(1)

# ✅ 升降台测试
print("⬆️  升降台上升 50mm")
robot.lift.move_to_height(50)
time.sleep(2)

print("⬇️  升降台下降回 0")
robot.lift.move_to_height(0)
time.sleep(2)

robot.disconnect()
print("✅ 测试完成")
