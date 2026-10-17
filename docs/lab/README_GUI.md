# AlohaMini 机器人控制 GUI 使用指南

## 功能特性

- **实时观测**：接收并显示机器人关节位置、摄像头画面
- **底盘控制**：WASD 方向键控制移动，支持前进/后退/左转/右转
- **升降台控制**：升高/降低/设定绝对高度
- **双臂关节控制**：
  - 支持 14 个关节独立控制（左臂 a1-a7，右臂 b1-b7）
  - 输入框+按钮方式，避免滑块实时冲突
  - 显示当前位置和目标位置
- **脚本系统**：
  - 支持简写（a1-a7, b1-b7）和完整名称
  - 保存/加载脚本
  - 逐行执行脚本
- **AI 助手**：自然语言/语音指令解析执行

## 关节简写对照表

| 简写 | 完整名称 | 说明 |
|------|----------|------|
| a1 | arm_left_shoulder_pan | 左肩旋转 |
| a2 | arm_left_shoulder_lift | 左肩抬起 |
| a3 | arm_left_elbow_flex | 左肘弯曲 |
| a4 | arm_left_wrist_flex | 左腕弯曲 |
| a5 | arm_left_wrist_yaw | 左腕旋转 |
| a6 | arm_left_wrist_roll | 左腕滚动 |
| a7 | arm_left_gripper | 左夹爪 |
| b1 | arm_right_shoulder_pan | 右肩旋转 |
| b2 | arm_right_shoulder_lift | 右肩抬起 |
| b3 | arm_right_elbow_flex | 右肘弯曲 |
| b4 | arm_right_wrist_flex | 右腕弯曲 |
| b5 | arm_right_wrist_yaw | 右腕旋转 |
| b6 | arm_right_wrist_roll | 右腕滚动 |
| b7 | arm_right_gripper | 右夹爪 |

## 快速开始

### 1. 启动 Host（机器人端）

在 WSL 终端中运行：

```bash
cd ~/lerobot_alohamini_lite
export PYTHONPATH=src
/home/lenovo/miniconda/envs/lerobot_alohamini_lite/bin/python -m lerobot.robots.alohamini.lekiwi_host --robot_model alohamini2lite
```

首次启动会提示校准，按回车使用已有校准文件，或输入 `c` 重新校准。

### 2. 启动 GUI（控制端）

在另一个 WSL 终端中运行：

```bash
cd ~/lerobot_alohamini_lite
/usr/bin/python3 examples/alohamini/robot_gui.py
```

### 3. 使用 GUI

- **底盘控制**：点击"前进(W)"等按钮，或使用键盘 W/A/S/D
- **关节控制**：在输入框输入角度值，点击"设置"按钮
- **脚本编辑**：在脚本编辑器中输入命令，点击"运行脚本"
- **AI 助手**：在指令文本框输入自然语言指令，如"前进1s"、"挥左手"，点击"解析并执行"

## 脚本格式

```text
# 使用简写
a2=30 1.0      # 左肩抬起30度，持续1秒
a3=45 1.0      # 左肘弯曲45度
wait 0.5       # 等待0.5秒
b7=10 0.5      # 右夹爪闭合

# 或使用完整名称
arm_left_shoulder_lift.pos=30 1.0
```

## 依赖安装

如果缺少依赖，请运行：

```bash
pip install zmq pyserial opencv-python-headless numpy
```

## 常见问题

1. **字体显示异常**：确保系统安装了 Noto Sans CJK SC 或其他中文字体
2. **连接失败**：检查 host 是否已启动，端口 5555/5556 是否被占用
3. **命令无响应**：检查 host 终端输出，查看是否有错误信息
