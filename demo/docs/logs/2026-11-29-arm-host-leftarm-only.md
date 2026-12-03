# 2026-11-29 · arm · host 只带左臂启动（--left_arm_only 实现）

- **session**：`arm`
- **分支**：`sess/arm`（worktree `wt/arm`，起点 `integration`）
- **对应任务**：T11（实现 `--left_arm_only` 第三态）
- **是否动过硬件**：否（D0 离线，未 ssh / 未部署 Pi / 未写 `locks/robot.lock`）

## 做了什么

按 T11 只读结论落地最小改动：给 host 增加第三种启动态 `--left_arm_only`，
使左臂 follower + 底盘仍走左总线（ACM1），右总线（右臂 + 升降，ACM0）完全不创建，
从而绕开"右总线无舵机应答 → 握手报错"的问题。只改 3 个文件，不动主副本 `repos/vision`、
不动任何 .md、不动他人目录。无开源代码借鉴（D11 不适用，纯本地改动）。

## 结果（必须有数字）

| 指标 | 数值 | 怎么量的 |
|---|---|---|
| 改动的文件数 | 3（+31 行 / −4 行） | `git -C wt/arm show --stat 081f4c0` |
| py_compile 通过 | 3/3 | `python -m py_compile` 三文件 exit=0 |
| `--help` 列出 `--left_arm_only` | 是（含 usage `[--no_follower \| --left_arm_only]`） | exec 真实 parser 代码块 |
| `--left_arm_only --no_follower` 互斥 | 报 `error: argument --no_follower: not allowed with argument --left_arm_only`，exit=2 | 同上 |
| 三态解析 | 只左臂→(T,F)；只 no_follower→(F,T)；无参→(F,F) | 同上 |

## 推到哪一步 / 推翻了什么

- **证明了**：`--left_arm_only` 下行为为"左臂+底盘走 ACM1、`right_bus=None`、升降因绑定右总线而 `enabled=False`"
  （`lift_axis.py:58` 已按 `self._bus is not None` 自动禁用，无需额外改）。`calibrate`/`configure`/`get_observation`/`send_action`/`disconnect`/`is_connected` 均已有 `if self.right_bus` 或 `getattr` 守卫，`right_bus=None` 时安全跳过右臂。
- **推翻了**：无需为跳过右臂改 `calibrate()` 等下游方法——现有 `if self.right_bus` 守卫已覆盖。
- **仍然不知道**：真机 ACM1 左臂是否确有舵机应答（依赖 D4 现场）；改后左臂+底盘在右总线断开下的实际稳定性未验证。
- **已知限制（环境）**：本机无 venv，缺 `draccus`/`cv2`/`zmq`/`torch`/`scservo_sdk`，
  故真实 `python -m lerobot.robots.alohamini.lekiwi_host --help` 在 `import draccus` 即失败；
  判据 (b) 改用"exec 从真实文件抽取的 argparse 代码块"验证（非副本，是源码原文）。代码无语法错误（py_compile 通过）。

## 证据

- 提交：`081f4c0`（`sess/arm`，未 push）
- 关键改动：
  - `wt/arm/src/lerobot/robots/alohamini/config_lekiwi.py`：增 `left_arm_only: bool = False`（第 56-58 行附近）
  - `wt/arm/src/lerobot/robots/alohamini/lekiwi_host.py`：`--no_follower` 与 `--left_arm_only` 进 `add_mutually_exclusive_group()`；写入 `robot_config.left_arm_only`；增 left_arm_only 日志
  - `wt/arm/src/lerobot/robots/alohamini/lekiwi.py`：建 `right_bus` 条件加 `and not config.left_arm_only`；`right_arm_motors`/`_right_arm_state_keys` 在 `right_bus is None` 时置空
- 验证脚本（临时，未入库）：`C:\Users\SJT20\AppData\Local\Temp\arm_t11_argparse_check.py`

## 下一步（一条，具体）

D4 现场：真机确认 ACM1 左臂有应答后，以
`python -m lerobot.robots.alohamini.lekiwi_host --robot_model alohamini2lite --left_arm_only`
启动 host，验证左臂+底盘可观测、右臂不参与握手、升降保持禁用。

## 需要别人配合的事

| 找谁 | 要什么 | 多久 |
|---|---|---|
| lead | 合并 `sess/arm`（`081f4c0`）到 `integration` | — |
| lead / 现场 | D4 真机确认 ACM1 左臂舵机应答证据 | 现场一次 |
