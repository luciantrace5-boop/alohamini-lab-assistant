# 现场演示 run-book（骨架，D1–D4 逐步回填）

> 目的：把 D5–D7 的端到端演示变成可重复流程。**数字占位符 ␣ 由 D1–D4 实测回填。**
> 状态：骨架（2026-11-29）；D5 前定稿。

## 0. 目标与判据

一次完整演示：S1 搜索 → S2 接近 → S3 停桌 → S4 确认 → S5 指向 →（S6 未确认则重试），≤3 min，全程录像。
判据见 `HANDOVER.md` §2（2026-11-29 裁剪后）。

## 1. 到场只读（动硬件前必做，约 5 min）

- [ ] `locks/robot.lock`：owner=control，`human_ok: true`（当次得到人类"可以动"）
- [ ] 无其他 session、无人操作导航网页（5555 通道独占）
- [ ] host 状态：`systemctl is-active lekiwi-host`（应为 active）
- [ ] 相机 by-id 与 `HANDOVER.md` §5.3 一致（变了就按 by-id 重设，不写死 /dev/videoN）
- [ ] 相机未动过：拍 1.2 m 一帧，宽度应 ≈122 px（误差 >8 px 就重标）

## 2. 环境变量（2026-12-01 实测标定，已验证）

```
CHASSIS_FORWARD_MAPPING_CONFIRMED=1
CHASSIS_FORWARD_AXIS=x
CHASSIS_FORWARD_SIGN=1
CHASSIS_YAW_MAPPING_CONFIRMED=1
CHASSIS_YAW_LEFT_SIGN=1     # theta+=逆时针(左转)
CHASSIS_MANAGE_LEKIWI=0     # 必须！host 由 systemd 管，别让它 pkill
```

实测精度（2026-12-01）：
- 前进 30 cm → 实际 **29 cm**（误差 1 cm）
- 0.10 m/s 走 20 cm ×3 → **18.7/19.0/19.0**，离散 0.3 cm；**略欠停、不冲过头**

## 3. T04 实机自主接近 —— 照抄执行（2026-12-01 准备）

### 3.1 连上 Pi（校园 WiFi 有客户端隔离，必须走跳板）

```powershell
Start-Service ssh-agent
ssh -J campus-jump netsama@<Pi当前IP>     # IP 是 DHCP，用 HDMI 屏看 hostname -I，或从跳板机扫段
```

### 3.2 传脚本（若还没传过）

```powershell
scp -o ProxyJump=campus-jump src\demo_closedloop\live_approach.py netsama@<IP>:/home/netsama/demo_closedloop/
```

### 3.3 现场摆位

- 机器人放在桌前 **1.2 m** 处，**胸相机正对示波器**
- 机器人前方 **1.5 m 内清空**（它会自己前进约 0.6 m）
- 地上标出"桌沿前 0.60 m"的参考线（用卷尺）
- 确认 `locks/robot.lock` 已按格式写好 + 人类当次说"可以动"

### 3.4 先 dry-run（不发速度，只看链路）

```bash
cd /home/netsama/demo_closedloop
PY=/home/netsama/lerobot_alohamini_lite/.venv/bin/python
$PY live_approach.py live \
  --camera /dev/v4l/by-id/usb-170428-_Integrated_Webcam_HD-video-index0 \
  --init-from-vlm --stop-at 0.60 --fps 20
```

看输出：VLM 给的框宽度应在 **≈122 px**（1.2 m 处）。**偏差 >8 px 说明相机动过，必须先重标**（`scope_range_fit.py`，4 个卷尺点）。

### 3.5 再真跑（动起来）

```bash
$PY live_approach.py live \
  --camera /dev/v4l/by-id/usb-170428-_Integrated_Webcam_HD-video-index0 \
  --init-from-vlm --stop-at 0.60 --fps 20 --go \
  --record /home/netsama/evidence/$(date +%m%d-%H%M)-t04
```

`--record` 会把每 10 帧存一张 JPEG，并在结束时写 `run.json`（含距离序列、速度序列、停车点）——
**这就是验收要的证据**，不用另外录屏。

判据：**停在桌沿前 ≥0.50 m（目标 0.60 m）**，5 次停距离散 ≤5 cm，全程无接触。
每次跑完卷尺量停距并记录。

### 3.6 出问题时的处置

| 现象 | 先做什么 |
|---|---|
| 跟踪丢失（`distance` 变 `----`） | guard 会自动 hold 再停；查是不是目标出画面/曝光跳变 |
| 一直不前进 | 查 `Torque_Enable`（`_read_regs.py`）；查 host 是否收到指令（journal `[HOST] Received`） |
| 冲过头/没停 | 立刻 `scripts/_pi_chassis_stop_now.py`；把 `--stop-at` 提到 0.70 |
| 相机抓帧失败 | 查 by-id、查是否被别的进程占用 |

## 3B. T05 实机搜索 —— 执行步骤（2026-12-01 准备）

搜索是**原地分档转向 + 每档抓帧 + VLM 判断**，命中即停。脚本 `live_scan.py`。

### 3B.1 先标定"转多快"（每场一次，3 分钟）

开环转向是按时间积分的，所以必须知道 `deg_per_s`：

```bash
$PY live_scan.py yaw-calib --dps 10 --dur 3 --go     # 命令 30°，你量实际角度 A
# deg_per_s = A / 3
```

判据：量出的角度应为 25–35°（10 deg/s × 3 s）。若明显偏离，说明实速与命令不符，
用实测值当 `--deg-per-s`。

### 3B.2 扫描（先 dry-run 看轨迹，再真跑）

```bash
# dry-run：走一遍转向序列，不发速度、不调 VLM
$PY live_scan.py scan --camera /dev/v4l/by-id/usb-170428-...-index0 --deg-per-s <A/3>

# 真跑（需锁 + 人类"可以动"）
$PY live_scan.py scan \
  --camera /dev/v4l/by-id/usb-170428-...-index0 \
  --deg-per-s <A/3> --step-deg 45 --count 8 --settle-s 0.8 \
  --record /home/netsama/evidence/$(date +%m%d-%H%M)-t05 --go
```

判据（S1）：**≤90 s 内给出候选或明确"未找到"**，并记录扫过的角度。

### 3B.3 时间预算（关键）

VLM 单档 5–19 s，8 档最坏 2–4 分钟，**很可能超 90 s**。现场按实际单档延迟决定档数：

| 实测单档延迟 | 建议档数 | 理论总时长 |
|---|---|---|
| < 6 s | 8 档 × 45° | ~50 s |
| 6–10 s | 4 档 × 90° | ~40 s |
| > 10 s | 4 档 × 90° 或先转到预置朝向再扫 | 优先保 ≤90 s |

`scan.json` 里记录了 `scanned_angles`，可直接作为"S1 判据"的证据。

## 4. 分步流程（整体演示，D5 用）

| 步 | 动作 | 判据 | 填数来源 |
|---|---|---|---|
| 1 | 搜索：原地分档转向（␣ 档 × ␣°），每档抓帧 + VLM | ≤90 s 给候选或"未找到" | D3 |
| 2 | 接近：朝候选方向 ≤0.12 m/s | 目标保持画面中央 ±10° | D2 |
| 3 | 停桌：触发 `at_stop` | 停桌沿前 ≥0.50 m，5 次无接触 | D2（阈值 ␣ m） |
| 4 | 确认：停稳后 VLM | 置信度 ≥0.7，保存证据帧 | — |
| 5 | 指向：底座对准 + 预录姿势（␣） | 观感上指向目标 | D4 |
| 6 | 重试：未确认则回 1 | 逻辑在脚本内 | D5 |

## 5. 停车阈值（2026-12-01 实测依据）

- 默认 0.60 m（↔ 220 px）。
- 实测：0.10 m/s 走 20 cm 三次为 18.7/19.0/19.0 cm，**略欠停、不冲过头** → 0.60 m 可用。
- 若实机 5 次停距离散 >8 cm → 提到 0.70 m。

## 6. 急停

- 跑偏 / 异响 / 撞到 → `scripts/_pi_chassis_stop_now.py`（80 帧零速）；不要追电源。
- **注意**：该脚本默认会调 `_pi_start_lekiwi.sh`，与 systemd 抢串口（见 field-manual §2.2）。
  急停优先用 `pkill -f lekiwi_host` 让 systemd 自己重启，或直接断电。

## 7. 收工

- [ ] 释放 `locks/robot.lock`
- [ ] 录像归档 `docs/evidence/<日期>-<slug>/`
- [ ] 写日志，更新 TASKS 自己那行
