# 状态（唯一事实来源）

> 只有**总控 session** 可以修改本文件。其他 session 通过日志汇报，由总控汇总。
> 最近更新：**2026-11-29 19:55** · 更新者：lead（总控）
> 上次实机验证：**2026-11-23 16:30**

## 当前状态（2026-12-04 结题材料提交后）

**已完成**
- 端到端自主接近：真机成功 **3 次**（59/60/53 cm）与 rec-center2（**转身 180° 找到，停在 0.62 m**）
- 远距离接近（3 m）：3 次成功（12/03）
- 12/4 结题材料（100 字 + 视频）已交付

**当前能力边界（12/4 实测，重要）**

| 目标宽度 | 对应距离 | 跟踪可靠性 |
|---|---|---|
| 45–60 px | 2.5–3.0 m | 丢失 |
| 74–90 px | 1.7–2.2 m | 漂移 |
| 110–220 px | **0.9–1.5 m** | **稳定** |

**下一个阶段（见 [`docs/plan-next-phase.md`](docs/plan-next-phase.md)）**
1. **本地视觉检测模型**（最高优先级）——今天 12 次失败中 8 次根因是云端 VLM 慢/误识别
2. 跨过道搜索（与导航组结合）
3. 防碰撞（舵机负载监测 + 视觉净空约束）

## 关键约束（决定一切排期）

- **正式交付：2026-12-08**（真实日期，2026-12-03 从导航组处确认）。
- **内部功能冻结：2026-12-06**（我们自己设的目标：12/6 后不再加功能，只做稳定性与彩排）。
- 实验室时间：**每天约 2 小时**。
- 日程见 [`docs/plan-7day.md`](docs/plan-7day.md)——已按 12/8 重新排。
- 现场时间只用于"必须动硬件才能验证"的事；写代码、算标定、看录像一律离线完成。
- **范围裁剪（2026-11-29 人已确认）**：S5 降级为"固定姿势指向"；阶段目标=一次端到端；S6 重试仅进脚本；T10 曝光固定砍掉。见 `DECISIONS.md` D11。
- **2026-12-03 新增**：S5 机械臂指向移出必交付（D17）；停车判据改用宽度阈值（D19）；桌沿倾角作为正对判据（D20）。

## 一句话

"靠近并停在桌前"这一段**已经在真实画面上验证通过**（离线回放），但**一次都没有在真机上自主跑过**；底盘方向未标定，手臂指向未开始，搜索阶段 D0 离线开工中。

## 已验证 ✅

| 能力 | 证据 | 备注 |
|---|---|---|
| 示波器检测（云端 VLM） | `docs/evidence/`、`src/demo_closedloop/scope_points.json` | 置信度 0.95；**单次 5–19 s** |
| 像素宽度 → 米 | 4 点卷尺标定，残差 1.51 px | 反解误差 +0.2 / −0.4 / −1.3 / +2.6 cm |
| 目标跟踪（本地，无网络） | 1125 帧序列丢帧 0.7%，21 fps（本机） | 1.29 m → 0.50 m 全程跟住 |
| 停车决策 | `approach_guard.py` 20/20 自检 | 0.60 m 处精确触发 |
| 端到端回放 | `data/sequences/seq_162738` | 手推最速 0.45 m/s 时仍正常 |
| **底盘真机运动** | 2026-12-01 三轴点动实测 | x+=前进、y+=左移、**theta+=逆时针(左转)**；扭矩补丁后轮子真转 |
| **T02 方向标定** | 2026-12-01 落地核对：指令 30 cm → 实测 **29 cm**（误差 1 cm） | 判据 ≤5 cm，通过 |
| **T03 停车迟滞** | 2026-12-01 三次 20 cm：**18.7 / 19.0 / 19.0 cm**，离散 **0.3 cm** | 判据 ≤3 cm，通过；且**不冲过头**（略欠 1.0–1.3 cm） |
| **Pi 可达（当前）** | `10.223.111.235`（DHCP 已变），经跳板 `10.92.2.135` | 直连被校园 WiFi 客户端隔离挡住；跳板可通 |
| **代码部署** | `/home/netsama/demo_closedloop`（10 个文件）+ `~/bin/` 三个现场脚本 | Pi 上四个 selftest 全 PASS |
| **T04 真机自主接近** | 2026-12-01 晚：起点 1.16 m → **停在约 60 cm**，跟踪 185/185 帧，无接触 | 判据"≥0.50 m 无接触"首次达成 |
| **远距离自主接近** | 2026-12-03：3 m 起点 **3 次成功**（58/60/53 cm，零碰撞） | 宽度阈值停车 W_stop=212 px + 视觉伺服 + 桌沿正对 |
| **桌沿正对校正** | 2026-12-03：3 次运行倾角 ≤3.6°，2 次归零 | `desk_edge.py` RANSAC 直线拟合 |

## 未验证 / 阻塞 ⚠️

| 项 | 阻塞什么 | 需要谁 |
|---|---|---|
| **T04 第一次自主接近** | 演示主链路 | 需把 tracker+guard+chassis 串成实时闭环（代码已上 Pi，循环还没写） |
| 手臂指向 | 演示最后一段 | 需解决 host 串口互斥（D4） |
| 搜索阶段真机 | 演示第一段 | 模块已实现；D3 真机接 yaw + 真 VLM |
| 升降台 | 影响相机高度 | 右板供电仅 4.8–4.9 V（从 Pi USB 取电），ID11 不应答；需独立 12V |
| 导航组接口契约 | 谁独占速度通道 | 清单已发同学，三天无回话用自有底盘控制 |

## 环境事实（2026-12-01 实测，**用前必须复核**）

- Pi：主机名 `phyai`，用户 `netsama`，**IP 是 DHCP 会变**：2026-11-23 是 `10.224.36.62`，
  2026-12-01 变成 **`10.223.111.235`**。找它的办法：HDMI 屏看 `hostname -I`，或从跳板机扫段。
- **连 Pi 的正确姿势（2026-12-01 确立）**：校园 WiFi 有**客户端隔离**，笔记本直连 Pi 的 WiFi 地址不通。
  必须走跳板：
  ```powershell
  ssh -o ProxyJump=campus-jump netsama@<Pi当前IP>
  # campus-jump = 10.92.2.135，用户 stu4，同一把 aloha_stu4_v2
  ```
  `~/.ssh/config` 里旧的 `phyai`（→10.92.2.93）已失效，别用。
- SSH 私钥 `~/.ssh/aloha_stu4_v2` 带口令：先 `Start-Service ssh-agent`（口令已存 agent）。
- Pi 服务：`lekiwi-host.service`，`--no_follower`，systemd `Restart=always`，
  工作目录 `/home/netsama/lerobot_alohamini_lite`（**不是 git 仓库**），端口 5555/5556。
  **启动慢约 60 秒**（SD 卡 I/O 慢，但 `throttled=0x0` 无欠压、无 mmc 错误）。
- **扭矩补丁（D12，关键）**：Pi 上 `lekiwi.py` 的 `enable_torque()` 已取消注释，
  备份 `lekiwi.py.bak-20261201-torque`；仓库侧已同步提交 `repos/vision@da9acfd`。
  **重启 host 后端口要等约 60 s 才监听**，别以为挂了。
- 已部署代码：`/home/netsama/demo_closedloop/`（scope_tracker/approach_guard/replay/probe/vlm/search_scan 等 10 个文件，selftest 全 PASS）；
  现场脚本 `/home/netsama/bin/{_probe_bus,_nudge_axis,_read_regs}.py`。
- 舵机驱动板（两块 Waveshare Bus Servo Adapter (A)）：
  - `am_arm_follower_left`(ACM1)=**底盘板**：接底盘白三线；舵机 **ID 1–10 全应答**（1–7 左臂、8/9/10 三轮）。
    供电：thinkplus Type-C2(65W) → 圆形 DC 口。
  - `am_arm_follower_right`(ACM0)=**右臂板**：ID 1–6 应答；**供电仅 4.8–4.9 V**（从 Pi USB 取 5V），
    所以升降 ID11 不应答、夹爪 ID7 也不在。
  - 规格：DC 口/绿色端子二选一供电，**9~12.6V、板上无稳压、输入多少输出多少**；跳线帽 A=UART、B=USB（必须 B）。
- **Git 代理（2026-12-01 修正）**：全局 `http.proxy`/`https.proxy` 必须指向
  **`http://127.0.0.1:7897`**（旧值 `10808` 端口没在监听，会让 push 报 "Failed to connect ... via 127.0.0.1"）。
  直连 github.com:443 会被 reset，必须走代理。
- **远端仓库（单仓库方案）**：`repos/vision` → <https://github.com/luciantrace5-boop/alohamini-lab-assistant>。
  `main` 与 `integration` 同步更新（2026-12-01 人授权）。
  **控制仓库的文档/代码会同步进该仓库的 `demo/` 子目录**（不新开仓库）：
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File tools/sync-demo-to-vision.ps1
  git -C repos/vision add demo && git -C repos/vision commit -m "docs: sync demo/"
  git -C repos/vision push origin integration:integration
  git -C repos/vision push origin integration:main
  ```
  控制仓库本身不建远端：本地是编辑来源，`demo/` 是发布副本。
- 视觉 key 在 **Pi 上**：`~/.config/alohamini/vision.env`。Windows 本地没有。
- **本地 Python 坑**：PATH 上的 `python` = `D:\tools\python.exe`（3.14 **alpha**，跑 numpy/Pillow 会段错误 0xC0000005）。
  跑 `src/demo_closedloop` 用 DSH 自带 python（3.12，numpy 2.3.5 + Pillow 12.3.0）。
- 摄像头（by-id，编号会变）：2026-12-01 只剩两台 —— 胸前 `usb-170428`、腕部 `usb-KD-231023-J`；
  第三台 ZSKJ 已不在了。具体 `/dev/videoN` 用 `ls /dev/v4l/by-id/` 现查。
- 升降台：右总线 ID11 无舵机应答（因右板只有 4.8V）；`--no_follower` 下不可控；**快速移动时会自行下沉**。

## 下一步（按 7 天日程，2026-12-01 更新）

1. ~~D0 离线~~ ✅ 搜索模块 + `--left_arm_only` + run-book 骨架
2. ~~D1 现场：T02 方向标定 + T03 停车迟滞~~ ✅ **2026-12-01 上午完成**
3. **下一次到场 = T04 第一次自主接近**（原 D2）：
   - `live_approach.py` **已写好并离线验证**（selftest 10/10、sim 精确停在 0.600 m、真实录像在 0.60 m 触发）——
     **但断电时上传失败，下次先 scp 到 Pi**
   - 现场步骤：`scp` 脚本 → `live --camera <胸相机by-id> --init <框> --go`
   - 判据：1.2 m 起步，停在桌沿前 ≥0.50 m（目标 0.60 m），5 次停距离散 ≤5 cm、无接触
4. T05 搜索真机（接 `chassis_yaw` + 真 VLM，量单档延迟定档数）
5. T06 手臂（固定姿势指向，最高风险）
6. D5–D7：端到端 → 彩排 → 交付

## 当前活跃 session

| session | 分支 | worktree | 在做什么 |
|---|---|---|---|
| vision | （主仓库新文件，待合并） | 主目录 `src/demo_closedloop` | D0：搜索模块 + 回放验证 |
| arm | sess/arm | wt/arm | D0：实现 `--left_arm_only`（T06 预研，待实机） |
| control | main | — | 合并、排期、run-book 骨架 |

> 总控每次分派任务前更新这张表；空闲 session 从这里回收。
