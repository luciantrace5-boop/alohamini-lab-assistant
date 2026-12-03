# 2026-11-29 · arm · T11 判定：host 能否只带左臂 follower 启动

- **session**：`arm`
- **分支**：无（离线只读，未建分支、未改代码）
- **对应任务**：T11
- **是否动过硬件**：否（未 ssh、未下发指令、未写 `locks/robot.lock`）

## 做了什么

读 `HANDOVER.md` / `DECISIONS.md`，并静态审查 `repos/vision` 内
`alohamini/` 与 `lekiwi/` 两套 host 代码，判定哪套是 systemd 实际在跑的，
再查"只带左臂 follower"是否存在现成开关、右臂无应答在哪一步报错，以及最小改动方向。

## 结果（必须有数字）

| 指标 | 数值 | 怎么量的 |
|---|---|---|
| 当前 host CLI 参数数 | 2（`--robot_model`、`--no_follower`） | `alohamini/lekiwi_host.py:100-122` |
| per-arm / left-arm-only 使能参数 | 0（不存在） | grep `left_arm_only`/`left-arm-only` 全仓 0 命中 |
| `--no_follower` 语义 | 布尔二选一：True=双 arm 全关；False=左臂+右臂+升降全开 | `lekiwi.py:186,195,207-214` |
| 右臂报错链路 | 4 步（见下） | 源码逐行 |
| 升降轴绑定 | 右总线 ID11，`right_bus=None` 时 `enabled=False` | `lift_axis.py:58` |

## 推到哪一步 / 推翻了什么

- **证明了：不能（需改代码）。** 当前代码没有"只启用左臂 follower、跳过右臂"的任何开关，
  唯一开关 `--no_follower` 是布尔量：关则双臂全关（含升降，因为升降在右总线 ID11），
  开则双臂全开——右总线（`/dev/am_arm_follower_right`，即 ACM0）必然参与连接，无应答即在握手阶段报错。
- **推翻了：** "存在现成 `--left-arm-only` / `--arm left` / follower 端口列表 / 半开选项"这一猜想；两套代码（`alohamini/` 与旧 `lekiwi/`）都没有。
- **仍然不知道：** 未上真机验证左臂（ACM1）当前是否确有舵机应答（依赖现场），以及改码后左臂+底盘在右总线断开下的实际稳定性。

## 关键代码位置（证据）

**哪套在跑**：`scripts/_pi_start_lekiwi.sh:9` 用
`python -m lerobot.robots.alohamini.lekiwi_host --robot_model alohamini2lite --no_follower`，
即 `alohamini/` 这套（非 `lekiwi/`）。`lekiwi/` 是单总线 `/dev/ttyACM0` 旧实现，无 per-arm 选项。

**无 left-arm-only 开关**：
- `alohamini/lekiwi_host.py:100-122`（仅 `--robot_model`、`--no_follower`）
- `alohamini/lekiwi_host.py:131`（`robot_config.no_follower = args.no_follower`，无其他传参）
- `alohamini/config_lekiwi.py:30-31,53`（`left_port`/`right_port`/`no_follower`，无 arm 选择字段）

**follower/右臂初始化在哪**（`alohamini/lekiwi.py`）：
- `183-193`：`left_bus` = 左臂电机（186 行，受 `no_follower` 控制）+ 底盘 3 轮
- `195-205`：`if not config.no_follower:` 才建 `right_bus`（右臂 7 电机 + 升降 ID11）；否则 `right_bus=None`
- `207-214`：`no_follower` 时 `left/right_arm_motors` 均清空；否则按 `arm_left_`/`arm_right_` 前缀拆分

**右臂无应答报错在哪一步**：
- `lekiwi.py:275-288` `connect()` → `278` `self.right_bus.connect()`（带 follower 时必走）
- `motors/motors_bus.py:513-527` `SerialMotorsBus.connect()` → `534` `_handshake()`
- `motors/feetech/feetech.py:155-157` `_handshake()` → `_assert_motors_exist()`
- `motors/motors_bus.py:464-501` `_assert_motors_exist()`：逐 ID ping，右臂舵机无应答 → `480-501` 抛
  `RuntimeError("...Missing motor IDs...")`，host 启动即失败

**升降侧影响**：`lift_axis.py:58` `self.enabled = bool(cfg.enabled and self._bus is not None)`，
右总线为 None 时升降自动禁用，因此"只带左臂"天然跳过升降，无需额外处理。

## 最小改动方向（供后续，本次未改）

新增一个三态中的第三态 `left_arm_only`（其余两态是现有 `no_follower` 与全开）：
1. `config_lekiwi.py` 增字段 `left_arm_only: bool = False`；
2. `lekiwi_host.py` 增 `--left_arm_only`（store_true，与 `--no_follower` 互斥），写入 `robot_config.left_arm_only`；
3. `lekiwi.py` 两处条件改为：建 `right_bus` 的条件（195 行）加 `and not config.left_arm_only`；
   拆分 `right_arm_motors`（214 行）在 `self.right_bus` 为 None 时置空；`left_bus`/`left_arm_motors` 保持不变。
   效果：左臂 + 底盘走左总线（ACM1），右总线不创建，升降自动禁用。

## 下一步（一条，具体）

由 motion/arm 同学在分支上实现上述 `--left_arm_only`（3 个文件约 10 行），并在真机确认左臂 ACM1 有应答后，
按 `--robot_model alohamini2lite --left_arm_only` 启动 host 验证左臂+底盘可观测、右臂不参与握手。

## 需要别人配合的事

| 找谁 | 要什么 | 多久 |
|---|---|---|
| motion / arm（改码者） | 实现并验证 `--left_arm_only` | 现场一次 |
| lead | 确认 ACM1 左臂现场确有舵机应答的实测证据 | — |
