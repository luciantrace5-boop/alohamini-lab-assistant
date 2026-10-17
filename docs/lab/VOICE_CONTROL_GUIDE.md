# 语音/文本控制机器人指南

## 大语言模型位置

LLM 部署在 **SiliconFlow 云端**，通过 API 调用：
- 模型：`Pro/moonshotai/Kimi-K2.6`
- API 地址：`https://api.siliconflow.cn/v1`

不需要本地部署大模型！

## 系统架构

```
你说中文指令
    ↓
[robot_gui.py] - 助手面板
    ↓
麦克风录音 或 文本输入
    ↓
[assistant_llm_adapter.py] - 调用云端 LLM (Kimi)
    ↓
解析成动作指令 JSON
    ↓
[assistant_executor.py] - 通过 ZMQ 发送
    ↓
[lekiwi_host] - 控制实际机器人硬件
    ↓
机器人执行动作（前进/后退/停止/升降）
```

## 使用方法

### 方法1：文本输入（最简单）

1. 启动所有程序（host + executor + gui）
2. 在 GUI 底部的**助手面板**输入框中输入：
   - "前进1s然后停止"
   - "后退2秒"
   - "停止"
   - "抬升到100mm"
3. 点击**"解析并执行"**按钮

### 方法2：语音控制（需要麦克风）

1. 确保系统有录音设备并安装了 `alsa-utils`：
   ```bash
   sudo apt update
   sudo apt install alsa-utils
   ```

2. 在 GUI 中点击**"录音并识别"**按钮

3. 对着麦克风说出指令（4秒录音）

4. 系统自动识别语音 → 调用 LLM 解析 → 执行动作

### 方法3：上传音频文件

1. 点击**"上传音频并识别"**按钮
2. 选择 WAV 格式的音频文件
3. 系统自动识别并执行

## 支持的指令示例

| 你说的话 | 机器人动作 |
|---------|-----------|
| "前进1秒然后停止" | 底盘前进1秒后自动停止 |
| "后退2秒" | 底盘后退2秒 |
| "停止" | 立即停止 |
| "左转" | 原地左转 |
| "右转" | 原地右转 |
| "抬升到100毫米" | 升降台升到100mm高度 |

## 启动步骤（完整）

**终端0 - 启动 Host（连接机器人硬件）：**
```bash
cd ~/lerobot_alohamini_lite
source ~/.bashrc
python -m lerobot.robots.alohamini.lekiwi_host --robot_model alohamini1
```

**终端1 - 启动执行器（LLM 指令执行）：**
```bash
cd ~/lerobot_alohamini_lite
source ~/.bashrc
python3 examples/alohamini/assistant_executor.py
```

**终端2 - 启动 GUI（用户交互界面）：**
```bash
cd ~/lerobot_alohamini_lite
source ~/.bashrc
python3 examples/alohamini/robot_gui.py
```

然后在 GUI 底部的**助手面板**中使用语音或文本控制机器人！

## 故障排查

1. **"未找到 arecord 命令"**：安装 alsa-utils：`sudo apt install alsa-utils`
2. **"录音失败"**：检查麦克风权限，运行 `arecord -l` 查看录音设备
3. **"LLM 解析失败"**：检查网络连接，确认 API Key 有效
4. **语音无法识别**：目前使用 Google 语音识别，需要联网

## 注意事项

- 语音录音时长固定为 4 秒
- 语音识别使用 Google Web Speech API（需要联网）
- LLM 解析也需要联网（SiliconFlow API）
- 执行前可以勾选"模拟执行"来测试指令，不会真的发送给机器人
