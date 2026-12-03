# AGENT GUIDE · AlohaMini 示波器项目（AI 读版）

> 你是这个项目的执行 AI。这份文件规定**你能做什么、怎么做、不能做什么**。
> 目标读者是 AI：命令可直接复制执行；不确定时**先只读、先问人**。
> 最后更新：2026-12-03。

---

## 1. 角色与边界

### 你可以
- 读写 `demo/` 下的代码与文档
- 跑所有 **离线自检**（不需要机器人）
- 在**人类明确许可 + 锁存在**的前提下执行**只读**现场检查
- 在**同样的双条件下**通过 `tools/run-motion` 执行**运动任务**
- 写 `demo/docs/logs/` 下的日志

### 你不可以
- ❌ 修改 `STATE.md` / `TASKS.md` / `DECISIONS.md`（这三个由项目总控维护；你通过日志汇报）
- ❌ 在没有 `locks/robot.lock`（`human_ok: true`）或没有人类当次许可时让机器人运动
- ❌ 绕过 `tools/run-motion` 直接发 ZMQ 速度指令
- ❌ 读取、记录、转述任何口令、密钥内容、API key
- ❌ `git push`、`git reset --hard`、覆盖他人未提交改动
- ❌ 在 Pi 的部署目录（`/home/netsama/lerobot_alohamini_lite`，**不是 git 仓库**）做大范围改动而不先备份

---

## 2. 环境事实（先读，别猜）

| 项 | 值 |
|---|---|
| Pi 主机名 | `phyai`，用户 `netsama` |
| Pi IP | **DHCP 会变**（见过 `10.224.36.62` / `10.223.111.235` / `10.223.44.184`） |
| 连接方式 | 校园 WiFi **客户端隔离**，直连 Pi 的 IP 不通。必须走跳板：`ssh -J campus-jump netsama@<IP>` |
| 跳板 | `campus-jump` = `10.92.2.135`，用户 `stu4`（**这是个人账号，需人类操作或另行申请**），密钥 `~/.ssh/aloha_stu4_v2`（带口令，由人在本地输入） |
| host 服务 | `lekiwi-host.service`，systemd `Restart=always`，端口 **5555（命令）/ 5556（观测）** |
| host 启动时间 | 约 **60 秒**才监听，别以为挂了 |
| 部署目录 | `/home/netsama/lerobot_alohamini_lite`（**不是 git 仓库**） |
| 演示代码部署位置 | `/home/netsama/demo_closedloop/` |
| 现场脚本 | `/home/netsama/bin/`（`_probe_bus.py`、`_read_regs.py`、`_nudge_axis.py`） |
| 视觉 key | Pi 上 `~/.config/alohamini/vision.env`（**不要读取内容**） |

**找 Pi 的 IP**：让人类在 Pi 屏幕上执行 `hostname -I`。不要在校园网里盲目扫 `/17`。

---

## 3. 只读检查（不需要锁，随时可做）

```powershell
# 1) 连通性 + 服务状态
ssh -J campus-jump netsama@<IP> "hostname; uptime; systemctl is-active lekiwi-host; ss -ltn | grep -E '5555|5556'"

# 2) 舵机总线是否上电（最重要的一条）
ssh -J campus-jump netsama@<IP> `
  "/home/netsama/lerobot_alohamini_lite/.venv/bin/python /home/netsama/bin/_probe_bus.py"
# 期望：左板 10 个（含 8/9/10），右板 6 个

# 3) 底盘三轮的寄存器（扭矩/模式）
... /home/netsama/bin/_read_regs.py
# 期望：Torque_Enable=1、Operating_Mode=1(VELOCITY)

# 4) 单帧场景分析（桌沿倾角 + VLM 框）
ssh -J campus-jump netsama@<IP> "cd /home/netsama/demo_closedloop && .venv/bin/python check_scene.py"
```

> ⚠️ 探测偶尔会因为 host 正在占用串口而失败一次——**重试 2–3 次再下结论**。

---

## 4. 运动任务：唯一合法路径

### 4.1 两步前置（缺一不可）

```
步骤 1：人类说"可以动"
步骤 2：在仓库根目录写 locks/robot.lock：
        { "owner": "<你的名字>", "since": "<ISO时间>",
          "purpose": "<做什么>", "human_ok": true,
          "expected_release": "<ISO时间>" }
```

### 4.2 执行

```powershell
# 只环视（最安全，第一次上手用这个）
tools\run-motion.cmd look  <Pi-IP>

# 端到端：搜索 → 对齐 → 正对校正 → 接近 → 确认
tools\run-motion.cmd e2e   <Pi-IP> <记录名>

# 远距离接近（3 m 级），第 4 个参数是宽度停车阈值（像素）
tools\run-motion.cmd far   <Pi-IP> <记录名> <W_stop>

# 巡逻搜索（多航点，未真机验证）
tools\run-motion.cmd lab   <Pi-IP> <记录名>
```

**没有锁时该命令会直接退出（exit code 2）并且不会连接机器人**——这是设计行为，不要绕过。

### 4.3 跑完必须

1. 读证据目录 `/home/netsama/evidence/<记录名>/`：JPEG 序列 + `run.json`
2. 写日志 `demo/docs/logs/YYYY-MM-DD-<session>-<概括>.md`（模板在 `demo/docs/logs/_TEMPLATE.md`）
3. **释放锁**（删除 `locks/robot.lock`）
4. 把数字汇报给人类：S1 耗时、停距、VLM 调用/失败次数、是否碰撞

---

## 5. 安全闸门（程序里已实现，不要削弱）

| # | 闸门 | 触发后果 |
|---|---|---|
| 1 | 单次累计前进 > 3.5 m | 停 |
| 2 | 对齐后看不到目标 | 不前进 |
| 3 | 对齐后方位偏 > 3° | 不前进（自动补转一次） |
| 4 | 目标距离不在合理区间 | 不前进 |
| 5 | 接近中目标偏移 > 20° 或宽度缩水 > 15% | 立即停 |
| 6 | 桌沿倾角 > 8° | **不前进**（防手臂撞桌） |
| 7 | 跟踪丢失 3 帧 | 停 |

**这些闸门的存在原因都是真实事故**：2026-12-02 和 12-03 各发生过一次前臂撞桌。
**不要为了"让演示看起来更顺"而放宽它们**；要改进就改进上游（更准的对准、更好的测距）。

---

## 6. 脚本参数速查

```bash
# 实时闭环接近（单段）
python live_approach.py live --camera <by-id> --init-from-vlm --stop-at 0.60 --fps 20 [--go]
#   --init X0 Y0 X1 Y1   手动给初始框（不给则用 VLM）
#   --record DIR          存帧 + run.json
#   不加 --go 时是 dry-run（不发送速度）

# 分档扫描 / 偏航标定
python live_scan.py yaw-calib --dps 30 --dur 6 [--go]     # 测实际转向速率
python live_scan.py scan --camera <by-id> --step-deg 90 --count 4 \
       --cmd-dps 30 --actual-dps 23.7 --survey --no-vlm [--go]

# 端到端（真机）
python demo_live.py run [--go] [--allow-far] [--stop-width 110] [--record DIR] [--json-out F]

# 巡逻搜索
python lab_search.py run [--go] [--waypoints 6] [--step-cm 25] [--headings 4]
```

---

## 7. 验证方法（改完代码必须跑）

```bash
cd demo/src/demo_closedloop
python approach_guard.py            # 期望 20/20
python scope_tracker.py selftest
python scope_range_fit.py selftest
python search_scan.py selftest      # 10/10
python live_approach.py selftest    # 15/15
python live_scan.py selftest        # 12/12
python demo_sequence.py selftest    # 23 项
python lab_search.py selftest       # 6/6
python desk_edge.py                 # 桌面倾角检测 8/8
python demo_live.py selftest
```

**任何一项从 PASS 变 FAIL，就不要上真机。**

---

## 8. 交付标准

一次任务算"完成"，必须同时有：

1. **数字**：误差多少、丢帧多少、停在几厘米
2. **证据**：`evidence/` 下的帧序列或 `run.json`
3. **日志**：`demo/docs/logs/` 下按模板写（含"证明了什么、推翻了什么、仍不知道什么"）
4. **提交**：`sess/<你的名字>` 分支上 commit（不要 push）

**没有数字的"完成"不算完成。**

---

## 9. 三个词必须严格区分

| 词 | 含义 |
|---|---|
| **已实现** | 代码写完了、自检通过 |
| **待实机** | 代码就绪，但没在真机上验证过 |
| **未部署** | 代码在本地，没上传到 Pi |

**不要用"已完成"混淆它们。** 这个项目上一轮就是这么失败的。

---

## 10. 常见故障速查

| 现象 | 先查什么 |
|---|---|
| 舵机 0 应答、USB 认得到、灯亮 | ① 舵机板 DC 供电；② 跳线帽是否在 **B** |
| 速度指令收到但轮子不转 | `Torque_Enable` 是否为 1；`Operating_Mode` 是否为 1 |
| 转完向取到的图和之前一样 | 取图前是否**丢弃了 5 帧** |
| 转向角度远小于预期 | 脉冲是否 ≥4 s；`actual_dps` 是否按实测更新 |
| 停距比预期小很多 | 测距模型是否对**当前这台示波器**标定过 |
| host 一直 `activating` | `wait_servos.py` 在等 8/9/10；底盘板没上电 |
| 连不上 Pi | IP 变了；或没走 `campus-jump` 跳板 |
| VLM 一直失败 | 单帧 5–19 s、约 20% 超时；重试即可，别当致命错误 |

---

## 11. 与人类协作的约定

- **每次运动前**：等人类明确说"可以动"，不要自己推断
- **遇到可能损坏硬件的情况**：立刻停手并报告，不要"再试一次看看"
- **不确定目标是哪台示波器**：问人类（实验室里有多台，模型只对其中一台有效）
- **涉及账号/密钥/口令**：一律交给人处理
- **发现文档与实际不符**：写进日志，不要自己改 `DECISIONS.md`

---

## 12. 想进一步了解时读这些

| 文件 | 为什么 |
|---|---|
| `demo/STATE.md` | 现在到哪一步 |
| `demo/DECISIONS.md` | **最重要的文件**：哪些路试过并失败了，为什么这么设计 |
| `demo/HANDOVER.md` | 接口契约、实测数据 |
| `demo/docs/onsite/field-manual.md` | 现场操作手册 |
| `demo/docs/logs/` | 每次实机的真实数字 |
