# 现场操作手册

> 目的：把"每次去实验室"变成可重复的流程，避免把现场时间浪费在环境问题上。
> 上一次的教训：真正花钱的不是算法，是相机编号变了、升降台沉了、key 在另一台机器上。

## 0. 去之前（在办公室，10 分钟）

- [ ] `tools/check-repos.ps1` 通过：两个仓库在预期的 commit 上，没有未提交改动
- [ ] 这次的**唯一目标**写进日志草稿（一次现场只推进一件事）
- [ ] 需要的脚本已经放到 Pi 的 `/tmp`（用 `scp`，不要现场写代码）
- [ ] 想清楚**停止条件**：什么情况下立刻停手（异响、冒烟、撞桌、跑偏出视野）

## 1. 到场后先只读（5 分钟，不要动）

**连 Pi 的正确方法（2026-12-01 实测确立）**

校园 WiFi 有**客户端隔离**：就算笔记本和 Pi 都连 `iFudanNG.1x`，直连 Pi 的 IP 也**不通**。
只能走实验室跳板机：

```powershell
# 1) 解锁密钥（口令已存 agent 时跳过）
Start-Service ssh-agent
ssh-add $env:USERPROFILE\.ssh\aloha_stu4_v2

# 2) Pi 的 IP 是 DHCP 会变 —— 先确认当前 IP
#    a) 有 HDMI 屏：在 Pi 上敲  hostname -I
#    b) 没屏：从跳板机扫段找
ssh -J campus-jump netsama@<Pi当前IP> "hostname; uptime; systemctl is-active lekiwi-host"
```

扫段找 Pi（在跳板机上跑，约 30 秒）：

```bash
for i in $(seq 1 254); do ( timeout 1 bash -c "echo > /dev/tcp/10.92.2.$i/22" 2>/dev/null && echo "10.92.2.$i" ) & done; wait
# 换网段同理：把 10.92.2 换成 10.224.36 / 10.223.x
```

`campus-jump` = `10.92.2.135`（用户 `stu4`，同一把 `aloha_stu4_v2`）。
**旧的 `ssh phyai`（→10.92.2.93）已失效，别用。**

```bash
# 在 Pi 上
ss -ltn | grep -E "5555|5556"        # 服务在不在（重启后要等约 60 s）
ls /dev/v4l/by-id/                   # 相机编号有没有变
ls -l ~/.config/alohamini/vision.env # 视觉 key 还在不在
```

**这一步不做完，不要开始任何运动。**

## 2. 上电与姿态

- [ ] 底盘固定/垫起（取决于要做什么）
- [ ] 相机**不要碰**：动过就要重标（`scope_range_fit.py`，4 个卷尺点）
- [ ] 升降台高度记录在日志里；如果这次压过/沉过，写清楚
- [ ] 桌前停止线用胶带在地上标出来（演示起点位置也标一条）

### 2.1 舵机驱动板检查（2026-11-29 踩过，每次到场先看）

现场有两块 **Waveshare Bus Servo Adapter (A)**，USB 转舵机总线：

| 板子 | udev 软链 | 接什么 |
|---|---|---|
| 左/底盘板 | `/dev/am_arm_follower_left`（ACM1） | **底盘 3 轮（ID 8/9/10）** + 左臂（ID 1–7） |
| 右臂板 | `/dev/am_arm_follower_right`（ACM0） | 右臂（ID 1–7）+ 升降（ID 11） |

每个板子必须同时满足两条，否则"USB 能认到、灯也亮，但舵机一个都不应"：

1. **舵机供电**：圆形 DC5521 **或** 绿色两针端子，二选一接上。
   输入 **9~12.6V，板子无稳压、输入多少输出多少**，必须与舵机额定电压匹配。
2. **跳线帽在 B**（USB 控制）；A 是 UART 控制，插错就通不了。

只读自检（不动作）：

```bash
# 在 Pi 上，逐个 ID ping，不写任何东西
.venv/bin/python -c "
from scservo_sdk import COMM_SUCCESS,PacketHandler,PortHandler
for port in ['/dev/am_arm_follower_left','/dev/am_arm_follower_right']:
    ph=PortHandler(port); ph.openPort(); ph.setBaudRate(1000000); pk=PacketHandler(0)
    print(port,[m for m in range(1,21) if (lambda r: r[1]==COMM_SUCCESS and r[0] not in (0,255) and r[2]==0)(pk.ping(ph,m))])
    ph.closePort()"
```

预期：左板有 8/9/10（+1–7），右板有 1–7 + 11。

### 2.2 底盘脚本与 systemd 的冲突（2026-12-01 注意）

`lekiwi-host.service` 由 systemd 管，`Restart=always`。所以：

- **不要**再跑 `scripts/_pi_start_lekiwi.sh`（`chassis_forward.py` / `_pi_chassis_stop_now.py`
  默认会调它）——会起第二个进程抢舵机串口。
- **不要**让 `chassis_forward` 做 `manage_lekiwi`：跑之前设
  `CHASSIS_MANAGE_LEKIWI=0`，否则它结束时 `pkill` host，systemd 又会拉起来。
- 标定点动用现成脚本，只当 ZMQ 客户端，**不碰 host 生命周期**：

```bash
cd /home/netsama/lerobot_alohamini_lite
.venv/bin/python _probe_bus.py                                  # 只读：应答 + 供电电压
.venv/bin/python _nudge_axis.py --axis x --sign 1               # 预览
.venv/bin/python _nudge_axis.py --axis x --sign 1 --go           # 真发（需锁 + 许可）
```

## 3. 硬件独占

动之前，在 `locks/robot.lock` 里登记：

```json
{ "owner": "motion", "since": "2026-11-30T14:05:00+08:00", "purpose": "轴标定", "human_ok": true }
```

同时确认：**没有别的 session 正在跑、没有人在操作同学的导航网页**。
同一时间只能有一个程序在往 5555 发速度。

## 4. 标定动作（每次都要做，不要凭记忆）

| 动作 | 命令 | 安全上限 | 通过判据 |
|---|---|---|---|
| 轴向识别 | 轮子架空后点动 | 0.03 m/s，≤1 s | 轮子转的方向能用肉眼说清 |
| 方向核对 | 落地、清空过道 | 0.03 m/s，≤1 s | 与预期一致 |
| 停车迟滞 | 0.10 m/s 走 3 次，量停下位置 | — | 三次离散 ≤3 cm |

## 5. 每次跑完必须记

- 一段录像（`bash /tmp/record.sh 20`，会存成 JPEG 序列）
- 一个数字：停在离桌沿多少厘米（卷尺量）
- 一句结论：这次证明了什么 / 推翻了什么

**没有这三样，这次现场就算没发生。**

## 6. 异常处置

| 现象 | 先做什么 | 不要做什么 |
|---|---|---|
| 机器人跑偏 | 立刻发零速（`_pi_chassis_stop_now.py`） | 不要去追着按电源 |
| 撞到东西 | 断电 → 检查升降台是否下沉 → 记录 | 不要马上再来一次"看看是不是偶发" |
| 抓不到图 | 查 by-id、查别的程序是否占用相机 | 不要改代码里的设备路径 |
| SSH 上不去 | 查 IP 是否变了（DHCP）、确认在实验室网络 | 不要重装系统 |
| 服务异常退出 | 看 journal，确认是否 `Restart=always` 已经拉起 | 不要盲重启（会 `disable_torque`） |

## 7. 收工

- [ ] 释放 `locks/robot.lock`
- [ ] 机器人归位、断电、线缆复位
- [ ] 写日志（`docs/logs/`），更新 `TASKS.md` 自己那行
- [ ] 现场照片/录像拷进 `docs/evidence/<日期>-<slug>/`
