# 多关节重力/回差自动标定

## 在做什么

对每个关节在多个臂姿态下发小 Goal 阶跃，等稳定后记 **GoalΔ → PresentΔ**，拟合成与 ID2 同结构的逆映射：`期望实测位移 → 应发 Goal 增量`。  
闭环精度仍以 Present 为准；模型用来一次发更大步仍更接近目标实测，从而提速。

## 已有基础

- `calib/identify_gravity_mapping.py`：`--mode factorial --auto-position` 已可自动到位（无需手扶换姿）
- 现网 ID2 模型：`gravity_identification/shoulder_lift_compensation_model.npz`

## 新增

| 文件 | 作用 |
|------|------|
| `collect_multi_joint_gravity_auto.py` | 编排 ID1–4 无人值守采集+拟合 |
| `fit_multi_joint_gravity.py` | 任意关节 factorial CSV → npz |
| `gravity_compensation.MultiJointCompensator` | 运行时按关节逆映射 |

## 安全（必读）

- **禁止**在爪尖贴仪器时开跑；先撤到空旷观察位再标定。
- 必须 `--yes` 或 `GRAVITY_AUTO_CONFIRM=1`。
- 结束扭矩**保持**（不松力坠落）；人要守急停。

## 试跑（少姿态）

```bash
cd ~/lerobot_alohamini_lite
pkill -f lekiwi_host || true
export GRAVITY_AUTO_CONFIRM=1
.venv/bin/python -u calib/collect_multi_joint_gravity_auto.py \
  --yes --max-poses 4 \
  --joints elbow_flex,wrist_flex \
  --deltas 1,2,4 --baseline-offsets -3,3
```

全量再去掉 `--max-poses`，加上 `shoulder_lift,shoulder_pan`。

## 安装运行时模型

看各 `*_compensation_model_auto_*.json` 交叉验证（MAE / 方向正确率）。合格后再复制覆盖或挂到 `MultiJointCompensator`；**不要**未验收就覆盖 ID2 生产 npz。
