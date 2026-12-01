# 技术交接

> 写给"完全没参与过这个项目"的 AI。读完应该能独立判断下一步做什么。
> 事实时间界限：**2026-11-23** 实机实测；**2026-11-29** 复核时 Pi 不可达。
> 任何与现场不符的地方，以**当前可复现证据**为准，并回来更新本文件。

---

## 1. 项目

复旦实验室的 AlohaMini（lekiwi 底盘 + 双臂 + 升降台 + 胸部相机）。
两个学生小组：**视觉组（本项目）** 与 **导航组（另一组同学）**。
导航组已能让底盘比较丝滑地移动，但**尚未与视觉联动**。

## 2. 最终目标与验收标准

**目标**：机器人自行环视 → 判断可能存在的示波器位置 → 向那里移动 → 不碰桌子停在桌前 →
视觉确认 → 用机械臂指出来；如果不是，继续找，直到找到。

把它拆成可判真假的判据（**这是排期和验收的唯一依据**）：

| 段 | 判据 | 当前状态 |
|---|---|---|
| S1 搜索 | 原地分档转向，≤90 s 内给出候选或明确"未找到"；记录转过的角度 | 未开始 |
| S2 接近 | 朝候选方向低速前进（≤0.12 m/s），目标保持在画面水平中央 ±10° | 未开始（跟踪器已验证） |
| S3 停桌 | 停在桌沿前 **≥0.50 m**，连续 5 次无接触，卷尺复核误差 ≤5 cm | 判据已验证，未上真机 |
| S4 确认 | 停稳后检测置信度 ≥0.7，目标框中心在画面中央 1/3 区域；保存证据帧 | 检测可用（慢） |
| S5 指向 | 底座对准目标方位 → 执行预录左臂指向姿势 → 指完重新拍照，确认观感上指向目标方向（**2026-11-29 裁剪：由"指尖 ≤15°"降级为"固定姿势指向"**） | 未开始 |
| S6 重试 | 未确认则回到 S1，记录本次尝试；重试逻辑进演示脚本，不单独排练 | 未开始 |
| 整体 | 阶段目标：先打通**一次**完整演示（≤3 min，全程录像）；"连续 2 次成功"为后续目标，非本次门槛 | — |

> 2026-11-29 范围裁剪（人已确认）：S5 降级为"固定姿势指向"、阶段目标=一次端到端、S6 重试仅进脚本、T10 曝光固定砍掉。理由与断点见 `DECISIONS.md` D11 与 `docs/plan-7day.md`。

## 3. 现在的架构（已验证的那一半）

```
胸部相机 ──► 本地跟踪器 ──► 宽度 w_px ──► 距离 d ──► 停车守卫 ──► 速度指令
 (25 fps)     (numpy)                                    │
                                                          └─► chassis_forward.py ──► ZMQ 5555 ──► 底盘

云端 VLM ──► 目标框（搜索/确认用，5–19 s，不进回路）
```

代码在 `src/demo_closedloop/`（纯 numpy + Pillow，不需要 OpenCV/torch）：

| 文件 | 作用 |
|---|---|
| `scope_range_fit.py` | 标定 `w_px = A/(d+s)`，输出 `scope_range_model.json` |
| `scope_tracker.py` | 梯度 NCC + 尺度搜索跟踪器，输出框与置信度 |
| `approach_guard.py` | 距离→速度纯状态机（滞回、失效即停、跳变过滤），20 项自检 |
| `replay_approach.py` | 用录像回放整条链路，验证停车触发点 |
| `ground_calib.py` / `tape_fit.py` | 地面/卷尺单应标定（**结论：本项目不用**，见 DECISIONS D01） |
| `vlm_boxes.py` | 调云端 VLM 取框（跑在 Pi 上，需要 `~/.config/alohamini/vision.env`） |
| `frame_probe.py` | 单帧诊断：亮度分布、强水平边缘行 |

## 4. 实测数据（可直接复用）

### 4.1 距离标定

| 卷尺距离（最前端→桌沿） | 示波器框宽 |
|---|---|
| 0.50 m | 252 px |
| 0.70 m | 196 px |
| 1.00 m | 147 px |
| 1.20 m | 122 px |

拟合：`w_px = 171.24 / (d + 0.178)`，残差 1.51 px。
反解误差：+0.2 / −0.4 / −1.3 / +2.6 cm。
`0.178 m` = 示波器本体在桌沿后方。**停车 0.60 m ↔ 220 px。**

> 只对"这台示波器 + 这个相机姿态"有效。动过相机必须重标（卷尺 4 点，10 分钟）。

### 4.2 跟踪器

在 1125 帧手推接近序列（1.29 m → 0.50 m，最高推速 0.45 m/s）上：丢帧 0.7%，21 fps（本机）。
置信度从前段 0.94 降到末段 0.55——固定模板在目标变大后会退化，但仍可用。

### 4.3 停车链路回放

`frame 850 / t=33.96 s` 处、距离 **0.60 m** 精确触发 `at_stop`。推速是演示计划速度的近 4 倍。

## 5. 接口契约（改动前必须读）

### 5.1 底盘（ZeroMQ）

| 项 | 事实 |
|---|---|
| 命令 | Host **bind** PULL `tcp://*:5555`，单帧 UTF-8 JSON |
| 观测 | Host **bind** PUSH `tcp://*:5556` |
| 字段 | `x.vel` / `y.vel` / `theta.vel` / `lift_axis.height_mm` / `arm_left_*.pos` |
| 单位 | x/y = m/s；**theta = deg/s**（Host 内部转 rad） |
| 符号坑 | `lekiwi.py:530` 进运动学前把 **x、y 同时取负**；`lekiwi.py:711-713` 对"纯 x"有特例 |
| 看门狗 | 1.5 s 无命令则停车 |
| 无确认 | 发送成功 ≠ 已送达 ≠ 电机已停；全链路无 ACK |

**结论：轴向和符号必须实测，不能从代码推断。** 历史上"指令前进 15 cm 却向左移动"就是这么来的。

### 5.2 视觉仓库的底盘接口

`chassis_forward.py` / `chassis_yaw.py` **默认拒绝运动**，必须显式提供：

```powershell
CHASSIS_FORWARD_MAPPING_CONFIRMED=1
CHASSIS_FORWARD_AXIS=x        # 或 y
CHASSIS_FORWARD_SIGN=1        # ±1
CHASSIS_YAW_MAPPING_CONFIRMED=1
CHASSIS_YAW_LEFT_SIGN=1       # ±1
```

单次上限 0.25 m / 30°，内部 0.05 s 连续喂狗，结束必发 30 帧零速。
急停脚本：`scripts/_pi_chassis_stop_now.py`（连发 80 帧零速）。

### 5.3 相机

**永远用 by-id 路径，不要用 `/dev/videoN`**（实测编号会变，且交接文档写反过一次）：

```
胸前  usb-170428-_Integrated_Webcam_HD-video-index0
腕部  usb-KD-231023-J_Integrated_Webcam_HD-video-index0
```

USB 带宽有限：三台摄像头同时开高分辨率可能挤爆，抓帧失败先怀疑这个。

### 5.4 手臂

- ZMQ 路径需要 host **不带** `--no_follower`；但右总线（ACM0）无舵机应答，带臂启动大概率失败。
- 所以现有做法是**串口直连 + `pkill lekiwi_host`**，而 systemd `Restart=always` 会把它拉起来抢串口。
- 预录姿势接口：`LeftArmInterface.set_joint_positions()`（`test_analytic_ibvs.py:305`）。
- 未验证的改进方向：能否让 host **只带左臂**启动（左臂在 ACM1，有应答）。见 T11。

## 6. 环境

- Pi `phyai` / `netsama` / `10.224.36.62`（DHCP，会变）。SSH 私钥带口令，必须先 `ssh-add`。
- 服务 `lekiwi-host.service`：`--no_follower`，工作目录 `/home/netsama/lerobot_alohamini_lite`，
  **该目录不是 git 仓库**，与本地副本的差异只能靠文件哈希比对。
- 视觉 key 在 Pi：`~/.config/alohamini/vision.env`（`VISION_API_KEY/URL/MODEL`）。
- 本地 Python：跑 `src/demo_closedloop` 用 DSH 自带 python（3.12，numpy + Pillow）：
  `C:\Users\SJT20\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe`。
  **坑**：PATH 上的 `python` 指向 `D:\tools\python.exe`（3.14 alpha，无 torch，且 numpy/Pillow 会段错误 0xC0000005）。
- 本地模型权重 1.5 GB 在旧工作区 `work/models/`（Grounding DINO Tiny、Depth-Anything-V2），当前无可用运行时。

## 7. 已知陷阱（都被踩过）

1. **升降台在快速移动时自行下沉** → 相机高度漂。不要写依赖绝对高度的标定。
2. **相机编号会变** → 用 by-id；抓不到图先查 `ls /dev/v4l/by-id/`。
3. **示波器贴白墙** → 亮度分割必然失败。
4. **VLM 返回格式不稳定** → 解析要同时接受 `bbox` / `bbox_2d` / 裸数组。
5. **录像里会有曝光跳变**（实测 63 灰度级）→ 匹配必须用梯度图。
6. **重启 host 会 `disable_torque` 并改轮子 Operating_Mode** → 重启前必须固定机体。
7. **"源码已改" ≠ "运行已修复"** → Pi 部署目录不是 git 仓库，改动要核对哈希并确认服务重启。
8. **两个控制器不能同时下发速度** → 见 `locks/robot.lock`。

## 8. 导航组

- 本地副本：`repos/nav`（分支 `integration`，来自同学的 `codex/base-pose-contract`）。
- 远端：`http://10.92.2.135:3000/stu3/nav_bringup.git`（需要凭据，**不要索取或记录密码**）。
- 他们的 `BaseDriver` 有方向映射总闸 `direction_mapping_confirmed`，默认拒绝真机运动——这个设计是对的。
- 本地副本**未部署到 Pi**，也不是同学那边的真机版本。不要假设两边一致。

**待确认的三件事（T08）**：
1. 能否接受体坐标系增量指令（前进 N cm / 左转 M 度），而不是 map 坐标目标点？
2. 谁独占 5555 速度通道？
3. 收到"停"之后的实际停车延迟是多少？

## 9. 现场流程

见 `docs/onsite/field-manual.md`。
