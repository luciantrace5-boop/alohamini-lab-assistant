# lab — 实验台调度与动词原语

- `distances.py`：D_view / D_chassis / D_safe 距离带（先锁 3D 再靠近）
- `verbs.py`：按 / 拨 / 拧 / 推；按/推先贴合确认再短推
- `lift_axis_nudge.py`：升降柱相对挪动；`suggest_yaw_from_bbox` 供水平居中
- 调度：`lab_qa_agent.py`（含 `search` 旋转+升降遍历、`center_view` 居中、`act` 打开翘板）
- 靠近到位默认前方 **15mm**（`ACT_ARRIVE_AHEAD_M`）；按开关：seat 贴实再 nudge

## 夹爪与对准约定（2026-09-30）

几何细节见 `src/lerobot/cerebellum/robot_model.py`（仓库根目录 `robot_model.py` 为同步副本）。

| 项目 | 约定 |
|------|------|
| 爪长 | 转轴→末端 **90mm** |
| 左半爪 | 内侧固定朝前；**FK 末端 = 左半爪末端** |
| 右半爪 | 旋转侧；舵机 **0°** 时内侧也朝前；相对左尖偏右（ee −Y）约 **33.4mm**（由闭合角 \|θ\|×90mm：实测闭合约 −21.27°） |
| **饲进 / IBVS** | **远距以腕相机光轴（内参主点）为准**；**前方约 50mm（`ACT_TIP_PHASE_M`）起切爪尖相**（竖直 bias + 可选 ID2），勿光轴一路顶到贴上 |
| **按 / 指等爪尖动作** | **靠近前先闭合夹爪**；闭合后左右末端重叠，接触点取左半爪/重叠尖 |
| 0° 时与光心 | 开爪时光心水平更接近右半爪末端，故「光心对准≠左尖对准」。按压用闭合重叠尖，避免左右歧义 |
| **测距** | 优先双目交会；失败则用**腕相机运动交会**（舵机位姿变化 + 同一目标像素）。纯光轴前进视差弱，饲进中会穿插小幅 ID1 侧移取基线。**首次得到目标 3D 时立刻判定**是否切爪尖相（ahead≤50mm） |

推荐流程（优于慢扫视）：
1. 站在 **D_view≈0.4m**（0.30–0.55m）→ 观察位腕也看见 → 写入 `target_range` 3D
2. 底盘收到 **D_chassis≈0.24m**（臂可贴预算内），不丢已锁坐标
3. **先闭合夹爪** → 臂光轴靠近；**首次测距后若 ahead≤50mm 立即切爪尖相** → 贴到 **D_safe≈35mm** → 短按
4. 若测距一直 pending：画面近距收束 + 运动交会关键帧/侧移，**禁止**无距离盲目前探到打满步数

```bash
PYTHONPATH=.:src .venv/bin/python scripts/estimate_view_safe_distances.py
```

问答 UI / 便捷命令（模型读 `~/.config/alohamini/vision.env`）：

```bash
bash scripts/run_lab_qa_gui.sh          # 浏览器 http://<主机>:8765
bash scripts/lab_ask.sh '画面里有光纤光源吗？'
bash scripts/lab_ask.sh --execute '打开光纤光源开关'
```

实时腕相机 MJPEG（占设备，跑饲进前先停）：

```bash
# 主机
.venv/bin/python camera_mjpeg_server.py --device /dev/video0 --port 8088
# 本机 PowerShell
ssh -N -L 8088:127.0.0.1:8088 -i $env:USERPROFILE\.ssh\id_ed25519 stu1@10.92.2.135
# 浏览器 http://127.0.0.1:8088
```
