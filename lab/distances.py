#!/usr/bin/env python3
"""实验台距离带：先锁 3D 再靠近，不靠慢扫视猜方位。

D_view   — 升降+腕都能看见，适合双目/运动交会锁 target_id1
D_chassis— 底盘停点：进入臂可贴预算，不必再视觉搜目标
D_safe   — 爪尖贴合前空隙；之后只短按，不重找

测量只认 target_range 交会结果；丢失画面后仍读缓存 3D。
"""
from __future__ import annotations

# 双相机同看 / 锁 3D（米）
D_VIEW_PREF_M = 0.40
D_VIEW_LO_M = 0.30
D_VIEW_HI_M = 0.55

# 底盘靠近停点 ≈ 臂可用预算（approach_touch ×0.55）
D_CHASSIS_STOP_M = 0.24

# 爪尖贴合前空隙（爪尖安全距约 25mm + 余量）
D_SAFE_TOUCH_M = 0.035

# 升降画面「过近」启发：框太大就先退到 D_view，而不是硬扫
LIFT_NEAR_BBOX_AREA_FRAC = 0.12
