# 2026-11-29 · vision · 搜索阶段模块（分档转向 + 可插拔检测）离线实现与回放验证

- **session**：`vision`
- **分支**：主仓库 `src/demo_closedloop`（新文件，待总控合并，未 commit）
- **对应任务**：T05（搜索阶段：原地分档转向 + 检测触发）
- **是否动过硬件**：否（未碰底盘、未写 locks/robot.lock、未 ssh、未发速度）

## 做了什么

实现 T05 的搜索编排模块 `src/demo_closedloop/search_scan.py`：给定角度序列（默认 8×45°），逐档记录角度 → 抓帧 → 调用**可插拔检测器**；命中即返回「候选（角度 + bbox + 置信度）」，扫完没命中返回「未找到 + 扫过的角度列表」。检测这一步做成统一 `detect(frame)->Detection` 接口：`VlmDetector`（真实 VLM，Pi 上跑）、`TrackerStubDetector`（本地 stub，复用 `scope_tracker.py` 用已知 init bbox 判「当前帧有目标」）、`EmptyDetector`（恒「未找到」）。本模块只产出转向角度序列并记录，实际下发速度由 D3 的 `chassis_yaw.py` 通过注入的 `on_turn(angle_deg)` 回调完成——离线不碰任何硬件。

## 结果（必须有数字）

| 指标 | 数值 | 怎么量的 |
|---|---|---|
| selftest | **10 / 10 PASS** | `python search_scan.py selftest` |
| 命中路径 | 首档 0° 即中，`swept=1` | `seq_162738/0001.jpg` + `TrackerStubDetector(272 161 389 216)` |
| 命中置信度 | **0.9403** | `scope_tracker` 梯度 NCC（固定模板） |
| 命中 bbox | **(272, 161, 389, 216)**，w=117 px，h=55 px | tracker 返回（与 init 一致，原地命中） |
| 未命中路径 | 扫满 **8 档** [0,45,90,135,180,225,270,315] | `EmptyDetector`，返回 `NOT_FOUND` |
| 角度序列 | 8×45° = 8 档，覆盖一整圈 360°（315→360 即 0° 回绕） | `build_scan_angles(45, 8)` |
| 真实 VLM 离线退化 | 无 key 时抛清晰 `RuntimeError`，不崩进程 | `VlmDetector.detect` 无 `VISION_API_KEY` |

selftest 证明的两条路径：① `_IndexGatedDetector` 第 4 档（135°）命中 → `found=True`、`candidate.angle_deg=135`、`scanned_angles=[0,45,90,135]`（中即停，不多扫）；② `EmptyDetector` 全档不中 → `found=False` + 完整 8 档角度列表。另有 4 项证明 stub 后端本身：跟踪器在结构化面板上命中、在纯白墙上拒绝、端到端首帧命中 0°。

## 推到哪一步 / 推翻了什么

- 证明了：搜索编排逻辑（分档 → 抓帧 → 检测 → 记录角度 → 中即停 / 扫完报未找到）在离线回放下可运行、可判真假；检测器可插拔，真实 VLM 与本地 stub 接口一致、离线缺 key 时优雅报错。
- 推翻了：「搜索必须马上动底盘才能验证」——回放 + stub 已能预验证整个编排层，D3 只剩「接真机 yaw + 换真 VLM」。
- 仍然不知道：① 真实 VLM 在 8 档里单档 5–19 s，8 档最坏约 2–4 分钟，超出 S1「≤90 s」判据——是否需要减少档数/靠相机水平视场角做重叠，D3 现场测一档真延迟后才能定；② 底盘 yaw 方向映射（`CHASSIS_YAW_LEFT_SIGN`）未标定，`on_turn` 接真机前必须先测；③ 每档停稳后相机是否需要额外 settle 时间（升降台会自行下沉）。

## 证据

- 新文件：`src/demo_closedloop/search_scan.py`（唯一新增代码文件，selftest + demo 内嵌）
- 回放帧：`data/sequences/seq_162738/0001.jpg`（640×480，init bbox 272 161 389 216 有效，crop 117×55）
- 命令：
  - `python src/demo_closedloop/search_scan.py selftest` → 10/10 PASS
  - `python src/demo_closedloop/search_scan.py demo --frame data/sequences/seq_162738/0001.jpg --init 272 161 389 216`
- 提交：无（按约束不 commit，待总控合并）

## 复用 / 借鉴来源（D11 要求，供总控核对 diff）

- **复用（import，未改动）**：`src/demo_closedloop/scope_tracker.py` 的 `ScopeTracker`（`TrackerStubDetector` 内部）；`src/demo_closedloop/vlm_boxes.py` 的 `call_vision` + `load_env`（`VlmDetector` 内部）。`vlm_boxes` 的 bbox 解析语义（接受 `bbox`/`bbox_2d`/`box`，D04 的格式不稳定坑）在 `VlmDetector.detect` 里按同规则复刻，0-1000 归一化 → 像素只在此处做。
- **借鉴（改动后自写）**：selftest 的结构化合成面板（边框+暗屏+旋钮）取自 `scope_tracker.py` 的 `selftest`，理由是白噪声重采样即失相关、无法被梯度 NCC 锁住。
- **看过但决定不复用**：`repos/vision/tools/diag/active_search_horizontal.py`、`active_search_one_step.py` 是**左臂肩部关节（ID1）**扫描 + 4B 网络模型 + 硬件/人工确认，不满足 T05「底盘原地 yaw + 可插拔检测」的形态，故只借鉴其「分档扫描 + 每档识图」的思路，未搬代码。

## 下一步（一条，具体）

D3（12/2）现场：先架空标定底盘 yaw 方向（`CHASSIS_YAW_LEFT_SIGN`）→ 把 `run_scan` 的 `on_turn` 接到 `chassis_yaw.chassis_yaw` → 用 `VlmDetector` 替换 stub 跑真机，量单档真实延迟并据此决定档数（对齐 S1 ≤90 s）。

## 需要别人配合的事

| 找谁 | 要什么 | 多久 |
|---|---|---|
| motion | D1 先测出底盘 yaw 方向映射（`CHASSIS_YAW_LEFT_SIGN`），D3 才能接真机 | D1 现场 10 min |
