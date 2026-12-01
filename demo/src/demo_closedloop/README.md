# 示波器闭环演示：工程脚手架

新增代码都在这里，不碰 `work/alohamini-lab-assistant` 的既有改动。

## 现在能做什么（2026-11-23 实机验证）

用一段真实的接近录像（1.29 m → 0.50 m，25 fps，1125 帧，人手推）跑通了整条链路：

| 环节 | 文件 | 状态 |
|---|---|---|
| 目标检测（搜索/确认用） | `vlm_boxes.py` | 可用，但**单次 5–19 s**，只能离环使用 |
| 目标跟踪（环内） | `scope_tracker.py` | 21 fps（本机），丢帧 0.7% |
| 像素→米 | `scope_range_fit.py` | 4 点标定，残差 1.5 px，距离误差 ≤2.6 cm |
| 停车决策 | `approach_guard.py` | 20/20 自检；失效即停、滞回、跳变过滤 |
| 回放验证 | `replay_approach.py` | 见下 |

回放结果：**在 0.60 m 处准确触发停车命令**，链路初始 1.29 m、末尾 0.50 m 全程跟住。

## 关键设计决定（都是被实测推翻后改的）

1. **不用地面/桌沿行测距**。相机几乎与桌面同高，桌沿行在 0.5→1.2 m 只移动约 2 px，
   被升降台抖动完全淹没（实拍验证）。改用"目标成像宽度"。
2. **不用亮度分割**。示波器紧贴白墙，阈值分割会把墙和目标连成一块（实测候选 206×83
   对应真值 121×63）。改用梯度图 + 归一化互相关。
3. **模板固定、只搜尺度**。逐帧更新模板会漂到旋钮上（实测宽度 1100 帧不变）。
4. **VLM 不进控制回路**。延迟 5–19 s 且格式不稳定（返回过 `bbox`、`bbox_2d`、裸数组）。

## 标定数据

`scope_points.json` 是现场卷尺标定的四个点（最前端到桌沿）：

```
0.50 m → 252 px     0.70 m → 196 px
1.00 m → 147 px     1.20 m → 122 px

拟合：像素宽度 = 171.24 / (距离 + 0.178)
残差 1.51 px；反解距离误差：+0.2 / -0.4 / -1.3 / +2.6 cm
```

`0.178 m` 是示波器本体在桌沿后方的距离。停车 0.60 m 对应 220 px。

**注意**：这个模型只对"这一台示波器、这个安装姿态"有效。换设备或移动相机必须重标。

## 用法

```bash
# 标定（4 点卷尺数据）
python scope_range_fit.py fit --points scope_points.json --out scope_range_model.json --stop-m 0.60

# 跟踪一段序列
python scope_tracker.py sequence frames/seq_162738 --init 272 161 389 216 \
       --model scope_range_model.json

# 全链路回放
PYTHONPATH=. python replay_approach.py --sequence frames/seq_162738 \
       --init 272 161 389 216 --model scope_range_model.json --stop-at 0.60

# 自检
python approach_guard.py      # 20 项
python scope_tracker.py selftest
python scope_range_fit.py selftest
```

依赖只有 numpy + Pillow（DSH 自带 Python 满足；Pi 上同样够用，不需要 OpenCV）。

## 还没做

- **底盘对接**：`chassis_forward.py` 默认拒绝运动，必须先做架空方向标定
  （`CHASSIS_FORWARD_AXIS` / `CHASSIS_FORWARD_SIGN` / `CHASSIS_YAW_LEFT_SIGN`）。
- **搜索阶段**：原地分档转向 + VLM 检测。
- **指向阶段**：预录关节姿势；注意与 `lekiwi-host` 的串口互斥。
- **停车迟滞实测**：命令零速到轮子停下需要多久，直接决定安全余量。

## 相机与设备备忘

- 胸前相机：`usb-170428-_Integrated_Webcam_HD-video-index0` → `/dev/video6`（640×480 MJPG/YUYV 25fps）
- 腕部相机：`usb-KD-231023-J_...` → `/dev/video0`（交接文档写反了）
- `/dev/video2` 在当前系统上不存在
- 升降台在快速移动时会自行下沉，相机高度会漂——这正是不使用高度依赖标定的原因
