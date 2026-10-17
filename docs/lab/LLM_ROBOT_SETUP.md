# LLM 控制机器人舵机 - 使用说明

## 系统架构

```
用户语音/文本 -> robot_gui.py (GUI) -> assistant_llm_adapter.py (LLM解析) -> assistant_executor.py (执行器) -> ZMQ(5555) -> lekiwi_host -> 机器人硬件
                                              ^
                                              |
                                        ZMQ(5556) 观测数据
```

**端口说明：**
- 5555: 命令端口（executor -> host）
- 5556: 观测端口（host -> GUI）
- 8765: HTTP 端口（GUI -> executor）

## 启动步骤（按顺序！）

### 0. 启动 Host 程序（在终端0 - 必须先启动，连接硬件）

```bash
cd ~/lerobot_alohamini_lite
source ~/.bashrc
python -m lerobot.robots.alohamini.lekiwi_host --robot_model alohamini1
```

**注意**：这是连接机器人硬件的主程序，必须先启动！它会打开 ZMQ 端口 5555（命令）和 5556（观测）。

### 1. 启动执行器（在终端1）

```bash
cd ~/lerobot_alohamini_lite
source ~/.bashrc
python3 examples/alohamini/assistant_executor.py
```

执行器会启动 HTTP 服务在 `http://127.0.0.1:8765`，接收动作指令并通过 ZMQ 发送到机器人。

### 2. 启动 GUI（在终端2）

```bash
source ~/.bashrc
robot-gui
```

或者直接运行：
```bash
cd ~/lerobot_alohamini_lite
source ~/.bashrc
python3 examples/alohamini/robot_gui.py
```

### 3. 使用助手功能

在 GUI 底部的"助手"面板：
- 输入指令如："前进1s然后停止"
- 点击"解析并执行"
- 或者勾选"模拟执行"来测试不实际发送命令

## 环境变量配置

已配置在 `~/.bashrc`：

```bash
export LLM_API_URL="https://api.siliconflow.cn/v1"
export LLM_API_KEY="YOUR_API_KEY"
export LLM_MODEL="Pro/moonshotai/Kimi-K2.6"
export LEKIWI_ZMQ_ADDR="tcp://127.0.0.1:5555"

# 修复 miniconda tkinter 中文字体问题
export TCL_LIBRARY=/usr/share/tcltk/tcl8.6
export TK_LIBRARY=/usr/share/tcltk/tk8.6
export XDG_DATA_DIRS=/usr/share:${XDG_DATA_DIRS:-/usr/local/share:/usr/share}

# 便捷的 robot-gui 启动别名
alias robot-gui='cd ~/lerobot_alohamini_lite && python3 examples/alohamini/robot_gui.py'
```

**中文字体问题已修复**：通过设置 `TCL_LIBRARY` 和 `TK_LIBRARY` 环境变量，让 miniconda 的 tkinter 使用系统的字体配置，从而正确显示中文。

## 支持的指令示例

| 指令 | 说明 |
|------|------|
| 前进1s然后停止 | 前进1秒后停止 |
| 后退2s | 后退2秒 |
| 停止 | 立即停止 |
| 抬升到100mm | 升降台升到100毫米 |

## 测试

```bash
# 测试 LLM API
python3 test_llm_api.py

# 详细诊断
python3 diagnose_api.py
```

## 重要提示

**启动顺序很关键**：必须先启动 `lekiwi_host`，再启动 `executor` 和 `GUI`，因为：
- host 绑定 ZMQ 端口（PULL 5555, PUSH 5556）
- executor 和 GUI 是连接这些端口（PUSH 5555, PULL 5556）
- 如果 host 没启动，executor 和 GUI 会连接失败

## 故障排查

1. **403 错误**: 检查模型名称是否正确，使用 `Pro/moonshotai/Kimi-K2.6` 而非 `moonshotai/Kimi-K2.6`
2. **执行器未启动**: 确保 `assistant_executor.py` 在运行
3. **ZMQ 连接失败**: 检查 `LEKIWI_ZMQ_ADDR` 配置是否正确
4. **host 启动失败**: 检查机器人硬件是否连接，串口权限是否正确（可能需要 `sudo usermod -a -G dialout $USER`）
