# AlohaMini 2 Lite 机器人完整开机指南

> 适用型号：**AlohaMini 2 Lite** (6自由度，全STS3215舵机)
> 环境：WSL2 (Ubuntu-22.04) + Windows 11 + 无实体树莓派（PC直连控制）

---

## 一、硬件准备

### 机器人结构
```
        [ 头部 / 摄像头 ]
              │
    ┌─────────┴─────────┐
    │    升降台 (Z轴)    │
    └─────────┬─────────┘
         ┌────┴────┐
         │  躯干    │
    ┌────┤         ├────┐
    │左臂│         │右臂│
    │a1-a7│       │b1-b7│
    └────┘         └────┘
              │
        [ 移动底盘 ]
        (X/Y平移 + 旋转)
```

### 关节说明
- **左臂 (a1-a7)**: a1肩旋转, a2肩抬起, a3肘弯曲, a4腕弯曲, a5腕旋转, a6腕滚动, a7夹爪
- **右臂 (b1-b7)**: 与左臂对称
- **底盘**: 前后/左右平移 + 原地旋转
- **升降台**: 垂直方向升降

### 连接方式
- 左臂舵机板 → USB线 → PC
- 右臂舵机板 → USB线 → PC
- 底盘/升降台 → 通过手臂主控板级联

---

## 二、Windows 侧：USB 设备绑定（每次开机必做）

### 1. 以管理员身份打开 PowerShell

按 `Win + X`，选择 **"终端(管理员)"** 或 **"Windows PowerShell (管理员)"**

### 2. 查看 USB 设备

```powershell
usbipd list
```

你应该能看到类似这样的输出：
```
BUSID  VID:PID    DEVICE                                                        STATE
1-2    1a86:55d4  USB-Enhanced-SERIAL CH343 (COM3)                              Not shared
2-2    1a86:55d4  USB-Enhanced-SERIAL CH343 (COM4)                              Not shared
```

**记下两个 USB-Enhanced-SERIAL CH343 的 BUSID**（比如 `1-2` 和 `2-2`）。

### 3. Bind USB 设备（只需做一次，换 USB 口才重做）

```powershell
usbipd bind --busid 1-2
usbipd bind --busid 2-2
```

### 4. Attach 到 WSL（✅ 每次开机必做）

```powershell
usbipd attach --wsl --busid 1-2
usbipd attach --wsl --busid 2-2
```

**成功标志**：再次运行 `usbipd list`，看到 STATE 变成 `Attached - WSL`：
```
BUSID  VID:PID    DEVICE                                                        STATE
1-2    1a86:55d4  USB-Enhanced-SERIAL CH343 (COM3)                              Attached - WSL
2-2    1a86:55d4  USB-Enhanced-SERIAL CH343 (COM4)                              Attached - WSL
```

---

## 三、WSL (Ubuntu) 侧：启动机器人系统

### 准备工作（每个新终端都要做）

```bash
# 1. 激活 conda 环境
conda activate lerobot_alohamini_lite

# 2. 进入项目目录
cd ~/lerobot_alohamini_lite

# 3. 加载环境变量
source ~/.bashrc
```

### 步骤 1：确认串口设备（✅ 必做）

```bash
ls /dev/ttyACM*
```

**正常应该看到**：
```
/dev/ttyACM0  /dev/ttyACM1
```

**如果没有**：检查 USB 线是否插好，Windows 侧的 `usbipd attach` 是否成功。

### 步骤 2：重建串口软链接（✅ 每次开机必做）

```bash
# 左臂串口
sudo ln -sf /dev/ttyACM0 /dev/am_arm_follower_left
sudo chmod 666 /dev/ttyACM0

# 右臂串口
sudo ln -sf /dev/ttyACM1 /dev/am_arm_follower_right
sudo chmod 666 /dev/ttyACM1 2>/dev/null
```

---

## 四、启动机器人控制程序（三个终端）

**必须按顺序启动！**

### 终端 1：启动 Host（连接硬件）⭐ 必须先启动

```bash
conda activate lerobot_alohamini_lite
cd ~/lerobot_alohamini_lite
source ~/.bashrc
python -m lerobot.robots.alohamini.lekiwi_host --robot_model alohamini2lite
```

**作用**：连接机器人硬件，打开 ZMQ 端口 5555（命令）和 5556（观测）。

**正常输出**：
```
[INFO] Connected to left arm on /dev/am_arm_follower_left
[INFO] Connected to right arm on /dev/am_arm_follower_right
[INFO] ZMQ server started on tcp://*:5555
```

### 终端 2：启动执行器（HTTP 服务）

```bash
conda activate lerobot_alohamini_lite
cd ~/lerobot_alohamini_lite
source ~/.bashrc
python3 examples/alohamini/assistant_executor.py
```

**作用**：启动 HTTP 服务 `http://127.0.0.1:8765`，接收 GUI 的指令并转发到 ZMQ。

**正常输出**：
```
assistant_executor running on http://127.0.0.1:8765 -> ZMQ tcp://127.0.0.1:5555
```

### 终端 3：启动 GUI 界面

```bash
conda activate lerobot_alohamini_lite
cd ~/lerobot_alohamini_lite
source ~/.bashrc
./start_gui.sh
# 或: PYTHONPATH=src /usr/bin/python3 examples/alohamini/robot_gui.py
```

**作用**：打开图形化控制界面。

**正常输出**：GUI 窗口弹出，显示关节滑块、底盘控制按钮、脚本编辑器等。

---

## 五、环境变量配置

以下环境变量已配置在 `~/.bashrc` 中，启动时自动加载：

```bash
# 大模型 API 配置
export LLM_API_URL="https://api.siliconflow.cn/v1"
export LLM_API_KEY="YOUR_API_KEY"
export LLM_MODEL="Pro/moonshotai/Kimi-K2.6"

# ZMQ 地址
export LEKIWI_ZMQ_ADDR="tcp://127.0.0.1:5555"

# 修复 tkinter 中文字体
export TCL_LIBRARY=/usr/share/tcltk/tcl8.6
export TK_LIBRARY=/usr/share/tcltk/tk8.6
export XDG_DATA_DIRS=/usr/share:${XDG_DATA_DIRS:-/usr/local/share:/usr/share}

# 便捷别名
alias robot-gui='cd ~/lerobot_alohamini_lite && PYTHONPATH=src /usr/bin/python3 examples/alohamini/robot_gui.py'
```

---

## 六、GUI 使用说明

### 6.1 关节控制
- **滑块**：拖动 a1-a7（左臂）或 b1-b7（右臂）的滑块控制对应关节
- **输入框**：直接输入角度值，按回车发送
- **简写支持**：在脚本中可用 `a2=45` 代替完整名称

### 6.2 底盘控制
- 点击 **前进/后退/左转/右转/停止** 按钮控制底盘移动

### 6.3 脚本功能
1. 在左侧编辑器中编写脚本（每行一条命令）
2. 点击 **"运行脚本"** 执行
3. 点击 **"保存脚本"** 将当前脚本保存到列表
4. 在右侧列表中选择已保存脚本，点击 **"加载"** 调出

**脚本格式**：
```
# 注释
a2=45 1.0      # 关节=位置 持续时间(秒)
wait 0.5       # 等待0.5秒
b7=30 0.3      # 右臂夹爪
```

### 6.4 助手面板（大模型控制）
1. 在底部 **"助手"** 面板的输入框中输入自然语言指令
2. 点击 **"解析"** 查看大模型生成的动作序列
3. 点击 **"解析并执行"** 直接执行

**示例指令**：
- "前进1s然后停止"
- "抬升到100mm"
- "左转2秒"

---

## 七、常见问题排查

| 问题 | 可能原因 | 解决方法 |
|------|---------|---------|
| `ls /dev/ttyACM*` 没有输出 | USB 未 attach 到 WSL | 重新运行 `usbipd attach --wsl --busid X-X` |
| Host 启动报错串口不存在 | 软链接未创建 | 运行 `sudo ln -sf ...` 命令 |
| GUI 连接失败 | Host 未启动 | 先启动终端1的 Host |
| 助手解析失败 | 执行器未启动 | 先启动终端2的执行器 |
| 中文显示乱码 | tkinter 字体问题 | 确认环境变量 `TCL_LIBRARY` 已设置 |
| 403 API 错误 | 模型名称不对 | 使用 `Pro/moonshotai/Kimi-K2.6` |

---

## 八、关机步骤

1. **关闭 GUI**（终端3）：直接关闭窗口或按 `Ctrl+C`
2. **关闭执行器**（终端2）：按 `Ctrl+C`
3. **关闭 Host**（终端1）：按 `Ctrl+C`
4. **可选**：在 Windows PowerShell 中 detach USB
   ```powershell
   usbipd detach --busid 1-2
   usbipd detach --busid 2-2
   ```

---

## 九、项目文件位置

| 文件/目录 | 路径 |
|----------|------|
| 项目根目录 | `~/lerobot_alohamini_lite/` |
| GUI 程序 | `~/lerobot_alohamini_lite/examples/alohamini/robot_gui.py` |
| 执行器 | `~/lerobot_alohamini_lite/examples/alohamini/assistant_executor.py` |
| LLM 适配器 | `~/lerobot_alohamini_lite/examples/alohamini/assistant_llm_adapter.py` |
| 左手挥手类 | `~/lerobot_alohamini_lite/examples/alohamini/wave.py` |
| 右手挥手类 | `~/lerobot_alohamini_lite/examples/alohamini/wave_right.py` |
| 已保存脚本 | `~/.cache/lerobot/alohamini_gui_scripts.json` |

---

**最后更新**：2026-06-10

## 十、语音控制功能（新增）

### 功能说明
GUI现已集成SiliconFlow语音识别API，支持通过麦克风语音输入控制机器人。

### 使用方法
1. 确保WSL可以访问麦克风设备（需要配置WSL音频）
2. 在GUI中点击 **录音并识别** 按钮
3. 对着麦克风说出指令（录制5秒）
4. 系统自动识别语音并填入指令文本框
5. 点击 **解析并执行** 执行动作

### 语音识别配置
- **API**: SiliconFlow (https://api.siliconflow.cn/v1/audio/transcriptions)
- **模型**: FunAudioLLM/SenseVoiceSmall（针对中文优化）
- **API Key**: 已配置在环境变量  中

### 支持的语音指令示例
- 前进1秒然后停止
- 后退2秒
- 停止
- 左转
- 右转
- 抬升到100毫米

### 故障排查
| 问题 | 原因 | 解决 |
|------|------|------|
| 录音失败 | WSL无麦克风权限 | 配置WSL音频转发或改用Windows录音 |
| 识别失败 | API Key无效 | 检查 ~/.bashrc 中的 LLM_API_KEY |
| 识别不准确 | 环境噪音大 | 在安静环境使用，或靠近麦克风说话 |



## 十、语音控制功能（Windows录音方案）

### 功能说明
系统采用"Windows录音 + WSL识别"方案，解决WSL无法直接访问麦克风的问题。

### 工作原理
```
[Windows麦克风] → [windows_recorder.py录音] → [保存到桌面]
                                                      ↓
[WSL GUI] ← [读取WAV文件] ← [调用SiliconFlow API识别]
   ↓
[解析并执行]
```

### 使用步骤

#### 1. 确保Windows端依赖已安装
在Windows PowerShell中运行：
```powershell
C:/Users/lenovo/AppData/Local/Programs/Python/Python311/python.exe -m pip install sounddevice numpy
```

#### 2. 在GUI中使用语音功能
1. 启动GUI（终端3）
2. 点击 **"录音并识别"** 按钮
3. GUI会弹出Windows录音程序窗口
4. 对着麦克风说出指令（5秒录音）
5. 录音完成后，GUI自动读取文件并调用API识别
6. 识别结果显示在助手面板的输入框中
7. 点击 **"解析并执行"** 执行动作

#### 3. 手动录音（备选）
如果自动调用失败，可以手动运行Windows录音：
```powershell
C:/Users/lenovo/AppData/Local/Programs/Python/Python311/python.exe C:/Users/lenovo/Desktop/windows_recorder.py
```
然后在GUI中点击 **"上传音频并识别"**，选择桌面的 `voice_command.wav` 文件。

### 语音识别配置
- **API**: SiliconFlow (https://api.siliconflow.cn/v1/audio/transcriptions)
- **模型**: FunAudioLLM/SenseVoiceSmall（针对中文优化）
- **API Key**: 从环境变量 `LLM_API_KEY` 读取

### 支持的语音指令示例
- "前进1秒然后停止"
- "后退2秒"
- "停止"
- "左转"
- "右转"
- "抬升到100毫米"

### 故障排查
| 问题 | 原因 | 解决 |
|------|------|------|
| Windows录音程序未启动 | Python路径错误 | 检查 `C:/Users/lenovo/AppData/Local/Programs/Python/Python311/python.exe` 是否存在 |
| 录音无声 | 麦克风未授权 | 检查Windows隐私设置，允许Python访问麦克风 |
| 识别失败 | API Key无效 | 检查 ~/.bashrc 中的 LLM_API_KEY |
| 识别不准确 | 环境噪音大 | 在安静环境使用，或靠近麦克风说话 |

### 快速模式 vs 标准模式

GUI助手面板提供两种模式：

| 模式 | 模型 | 特点 | 适用场景 |
|------|------|------|---------|
| **快速模式** (默认) | DeepSeek-V2.5 | 响应快，约1-3秒 | 简单指令：前进、后退、停止、抬升 |
| **标准模式** | Kimi K2.6 | 推理强，约5-10秒 | 复杂指令：多步骤、条件判断、自然语言描述 |

**切换方式**：
- 勾选快速模式：使用轻量级模型，响应更快
- 取消勾选：使用完整Kimi K2.6，理解能力更强

**建议**：
- 演示时勾选快速模式，避免等待
- 需要复杂推理时取消勾选
