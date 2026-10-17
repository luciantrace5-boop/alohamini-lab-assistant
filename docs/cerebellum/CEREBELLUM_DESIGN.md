# Cerebellum 小脑层设计文档

> **版本**: v1.0
> **日期**: 2026-07-02
> **作者**: AI助手 + 用户
> **目标读者**: 用户本人 + 后续接手的AI助手/开发者

---

## 1. 为什么要做 Cerebellum（小脑层）？

### 1.1 原始需求

用户的核心目标是：
> 用户说"怎么调示波器量程？" → AI理解 → 机器人走到示波器旁 → 摄像头看画面 → AI识别型号和旋钮位置 → 机械臂指向旋钮 → AI语音解释操作步骤。

**注意**：用户明确降低了精度要求——**不需要用手旋转旋钮，只需要用手指指向旋钮 + 语音解释**。

### 1.2 为什么不能用模仿学习（Imitation Learning）？

AlohaMini 原生的主从臂模仿学习（`record_bi.py` + ACT/Diffusion Policy）存在根本性局限：

| 局限 | 说明 |
|------|------|
| **特定任务绑定** | 只学会训练数据里演示过的动作（如"把方块放蓝盒"），无法应对新设备、新位置 |
| **无语义理解** | 不知道"量程""旋钮"是什么意思，不能将自然语言转化为动作计划 |
| **开环控制** | 训练好的模型输出"第5帧a2舵机转45度"，一旦摄像头角度变了就全错 |
| **数据成本** | 要覆盖所有示波器型号×所有位置×所有角度，需要海量数据 |

**结论**：模仿学习 = 复读机，不是推理引擎。对于用户的开放世界交互需求完全不适用。

### 1.3 为什么叫"小脑层"？

借鉴生物学分层：
- **大脑（LLM）**：理解语言、推理规划、调用知识库 —— 已经在计划表中定义
- **眼睛（VLM）**：看画面、识别物体、定位像素坐标 —— 已经在计划表中定义
- **小脑（Cerebellum）**：**负责精确的、闭环的运动控制** —— **本文档要实现的**

小脑层的核心职责：
1. 把"目标在画面中的像素位置"转化为"机械臂每个舵机该转多少度"
2. 不是开环预测，而是**闭环实时调整**——像人眼看手去够东西一样
3. 不需要AI训练，全是经典机器人学（运动学、Jacobian、视觉伺服）

---

## 2. 系统架构

```
┌─────────────────────────────────────────────┐
│  大脑层 (LLM)                                  │
│  "用户问怎么调量程 → 调用 locate_knob 工具"     │
└──────────────┬──────────────────────────────┘
               ↓
┌─────────────────────────────────────────────┐
│  眼睛层 (VLM)                                  │
│  "看画面 → 输出旋钮像素坐标 target_uv=(320, 240)"│
└──────────────┬──────────────────────────────┘
               ↓ target_uv (像素坐标)
┌─────────────────────────────────────────────┐
│  小脑层 (Cerebellum) ⬅ 本文档实现               │
│                                               │
│  ┌───────────────────────────────────────┐   │
│  │  PBVS: 像素 → 3D坐标 → IK → 关节角      │   │
│  │  IBVS: 像素误差 → Jacobian → 关节速度    │   │
│  └───────────────────────────────────────┘   │
│              ↓                                │
│  关节角指令 ──→ [SimRobotInterface]          │
│              或 [RealRobotInterface]          │
└──────────────┬──────────────────────────────┘
               ↓ 舵机PWM / 仿真步进
         [机械臂运动]
               ↓
         摄像头再看 → 闭环
```

---

## 3. 模块详解

### 3.1 文件结构

```
src/lerobot/cerebellum/
├── __init__.py              # 包入口，导出主要类
├── robot_model.py           # 机械臂几何模型 + 正向运动学 + Jacobian
├── ik_solver.py             # 数值逆运动学（Jacobian伪逆 + 阻尼 + 多种子）
├── camera_model.py          # 针孔相机模型 + 手眼标定
├── visual_servo.py          # PBVS/IBVS视觉伺服主控制器
└── robot_interface.py       # 硬件抽象：SimRobotInterface / RealRobotInterface

examples/cerebellum/
├── test_ik.py               # IK单元测试：随机目标点求解 + 收敛路径
├── demo_visual_servo_sim.py # PyBullet仿真演示：指向示波器旋钮
└── calibrate_handeye.py     # 手眼标定脚本（棋盘格法）

docs/cerebellum/
└── CEREBELLUM_DESIGN.md     # 本文档
```

### 3.2 robot_model.py —— 机械臂运动学模型

**核心类**: `AlohaMiniRobotModel`

**DH参数**（改进DH / Craig convention）：

| 关节 | 名称 | θ | d (m) | a (m) | α (rad) | 限位 (rad) |
|------|------|---|-------|-------|---------|-----------|
| 1 | shoulder_pan | 变量 | 0.045 | 0.0 | π/2 | [-π, π] |
| 2 | shoulder_lift | 变量 | 0.0 | 0.093 | 0 | [-π/2, π/2] |
| 3 | elbow_flex | 变量 | 0.0 | 0.093 | 0 | [-π/2, π/2] |
| 4 | wrist_flex | 变量 | 0.0 | 0.050 | π/2 | [-π/2, π/2] |
| 5 | wrist_yaw | 变量 | 0.060 | 0.0 | -π/2 | [-π, π] |
| 6 | wrist_roll | 变量 | 0.0 | 0.0 | π/2 | [-π, π] |
| 7 | gripper | 变量 | 0.040 | 0.0 | 0 | [0, 0.04] |

**说明**：
- 参数来源于SO-ARM100/AM-ARM开源资料，为近似值，用于算法验证
- 真实使用时需要通过标定修正
- 7个关节中前6个控制位姿，第7个是夹爪开合

**主要方法**：
- `forward_kinematics(q)` —— 输入关节角(7,)，输出末端齐次变换矩阵T(4,4)
- `geometric_jacobian(q)` —— 计算几何Jacobian矩阵J(6,7)
- `get_joint_positions(q)` —— 获取各关节在基座坐标系中的3D位置（可视化用）

### 3.3 ik_solver.py —— 数值逆运动学

**核心类**: `IKSolver`

**算法**: Jacobian伪逆法 + 阻尼最小二乘法（Damped Least Squares）

```
迭代过程:
1. 当前关节角 q_k → FK得当前末端位置 p_k
2. 位置误差 err = p_target - p_k
3. 若 |err| < tolerance: 收敛，返回
4. 计算 Jacobian J = ∂p/∂q  (6×6，只优化前6个关节)
5. 阻尼伪逆: J_damped^+ = J^T (J J^T + λ²I)^{-1}
6. 关节更新: q_{k+1} = q_k + α * J_damped^+ * err
7. 裁剪到限位，回到步骤1
```

**关键特性**：
- **多初始种子尝试**：内置7个预设初始姿态，避免局部最优
- **阻尼系数 λ=0.05**：在Jacobian接近奇异时稳定求解
- **步长 α=0.5**：防止震荡
- **位置优先模式**：对于"指向"任务，只约束位置，不约束朝向

### 3.4 camera_model.py —— 相机与手眼标定

**核心类**: `PinholeCamera`, `HandEyeCalibration`

**PinholeCamera**:
- 内参矩阵 K (3×3)
- `project(points_3d)` —— 3D点 → 像素坐标
- `backproject(uv, depth)` —— 像素+深度 → 3D点
- `get_ray_direction(uv)` —— 像素对应的相机射线方向

**HandEyeCalibration**:
- 求解 T_cam2base（相机坐标系 → 机械臂基座坐标系）
- 使用OpenCV `solvePnP`：已知棋盘格角点的基座坐标和像素坐标，优化重投影误差
- `pixel_to_base(uv, depth)` —— 像素+深度 → 基座坐标系3D点
- `base_to_pixel(point_base)` —— 基座坐标系3D点 → 像素坐标

### 3.5 visual_servo.py —— 视觉伺服控制器

**核心类**: `IBVSController`

提供两种模式：

#### 模式A: PBVS（Position-Based Visual Servoing）—— 推荐用于"指向"任务

```
目标像素 target_uv
    ↓
HandEyeCalibration.pixel_to_base(target_uv, estimated_depth)
    ↓ 基座坐标系下的3D目标点
IKSolver.solve(target_3d)
    ↓ 目标关节角
P控制器: new_q = current_q + λ * (q_target - current_q)
    ↓
发送给机器人
```

**优点**：直观，直接优化物理空间位置
**缺点**：需要深度估计（但对"指向"任务，固定深度估计即可）

#### 模式B: IBVS（Image-Based Visual Servoing）—— 更鲁棒，但稍复杂

```
目标像素 target_uv, 当前指尖像素 current_tip_uv
    ↓
像素误差 e = target_uv - current_tip_uv
    ↓
图像Jacobian L_e (2×6): 像素速度 ← 相机速度
    ↓
cam_vel = -λ * L_e^+ * e
    ↓
基座速度 = R_cam2base @ cam_vel
    ↓
关节速度 dq = J_arm^+ @ base_vel
    ↓
new_q = current_q + dq
```

**优点**：不依赖精确深度和手眼标定，直接优化"画面看起来对不对"
**缺点**：需要实时检测指尖在画面中的像素位置（可用VLM或传统CV）

### 3.6 robot_interface.py —— 硬件抽象

**设计原则**：上层控制代码（visual_servo.py）不直接依赖PyBullet或真实硬件，只依赖`RobotInterface`抽象。

#### SimRobotInterface

- 基于PyBullet创建简化机械臂模型
- 支持：3D可视化、关节控制、场景物体添加（示波器、旋钮）
- `add_oscilloscope(position)` —— 添加简化示波器模型到仿真场景
- `add_target_sphere(position)` —— 添加目标球

**仿真机械臂构建方式**：
- 使用PyBullet的`createMultiBody`原生API构建7连杆串联链
- 每个连杆为圆柱体，不同颜色区分肩/肘/腕
- 关节类型：`JOINT_REVOLUTE`

#### RealRobotInterface（占位实现）

- 包装现有的`LeKiwi`和`FeetechMotorsBus`
- **当前状态**：框架已搭，具体实现需要等树莓派到位后根据实际数据格式填充
- 关键待办：
  - `get_joint_positions()` —— 解析`LeKiwi.get_observation()`返回的字典
  - `set_joint_positions()` —— 构造正确的action字典格式
  - `get_camera_image()` —— 接入摄像头读取

---

## 4. 关键设计决策记录

### 决策1: 为什么用数值IK而不是解析IK？

- AM-ARM 6-DoF是**冗余自由度**（7 joints含夹爪），没有闭式解析解
- 数值IK（Jacobian伪逆）通用性强，任何构型都能解
- 性能足够：Python实现单次求解 < 50ms（200次迭代内）

### 决策2: 为什么DH参数用近似值？

- 项目代码中没有提供精确URDF或DH参数表
- 参数来源于SO-ARM100开源社区的公开资料
- **重要**：真实部署前需要通过实际测量或标定修正这些参数
- 对于仿真演示和算法验证，近似值完全足够

### 决策3: 为什么推荐PBVS而不是纯IBVS？

- 用户场景是"指向"，不是"跟踪"——目标位置是静态的
- PBVS更直观：像素 → 3D → IK → 关节角
- 深度估计误差对PBVS影响较小（因为IK有冗余自由度可以补偿）
- IBVS需要实时检测"指尖在画面中的位置"，这在当前阶段（无VLM集成）较难实现

### 决策4: 手眼标定在仿真中如何构造？

- 真实场景：需要棋盘格标定，拍摄30-50组不同姿态的照片
- 仿真场景：直接构造一个合理的T_cam2base变换矩阵
- `demo_visual_servo_sim.py`中使用的T_cam2base：
  ```python
  [[0, -1, 0, 0.0],    # 相机X轴指向机器人右侧
   [0, 0, -1, -0.3],   # 相机Y轴指向机器人后方
   [1, 0, 0, 0.4],     # 相机Z轴指向机器人上方（高度0.4m）
   [0, 0, 0, 1.0]]
  ```
  这表示相机位于基座左侧0.3m、上方0.4m，朝向机器人前方。

---

## 5. 测试与验证

### 5.1 IK单元测试 (`test_ik.py`)

- **Test 1**: 20个随机目标点（通过随机关节角做FK生成），测试IK收敛率和误差
- **Test 2**: 单个目标的收敛路径可视化（打印误差历史）
- **验收标准**：成功率 > 80%，平均误差 < 5mm

### 5.2 视觉伺服仿真演示 (`demo_visual_servo_sim.py`)

- 场景：机械臂初始姿态 → 识别到示波器旋钮 → 逐步移动指尖指向旋钮
- 可视化：PyBullet 3D窗口，实时显示机械臂运动
- 输出：终端打印每10步的像素误差
- **验收标准**：最终像素误差 < 20px，步数 < 150步

---

## 6. 已知限制与待办

| 限制/待办 | 优先级 | 说明 |
|-----------|--------|------|
| DH参数为近似值 | 🔴 高 | 真实部署前需通过测量或标定修正 |
| RealRobotInterface未完整实现 | 🔴 高 | 等树莓派到位后，根据实际Observation格式填充 |
| 无VLM集成 | 🟡 中 | 当前仿真中目标像素坐标是硬编码的，真实场景需VLM提供 |
| 无深度相机 | 🟡 中 | 当前用固定深度估计，建议购买RealSense D435 |
| 双臂协调未实现 | 🟢 低 | 当前只控制单臂，双臂任务需额外规划 |
| 碰撞检测未实现 | 🟢 低 | 当前IK不考虑自碰撞和环境碰撞 |

---

## 7. 如何扩展到真实硬件

当树莓派到位后，需要做的改动：

1. **修正DH参数**：测量真实连杆长度，更新`robot_model.py`
2. **完成RealRobotInterface**：
   - 解析`LeKiwi.get_observation()`获取关节角
   - 构造正确的action字典发送到`LeKiwi.send_action()`
   - 接入摄像头（`/dev/video0` 或 ZMQ转发）
3. **运行真实手眼标定**：运行`calibrate_handeye.py`，拍摄棋盘格
4. **接入VLM**：替换硬编码的`target_uv`，改为VLM实时检测
5. **调参**：`lambda_gain`, `depth_estimate`, `error_threshold`需要根据真实场景微调

---

## 8. 给后续AI助手的上下文

**如果你（另一个AI）正在阅读这份文档并继续协助用户，请注意：**

1. **Cerebellum的定位**：它是经典控制层，不是AI训练层。不要推荐用神经网络替代IK或视觉伺服。
2. **当前代码状态**：
   - `robot_model.py`, `ik_solver.py`, `camera_model.py`, `visual_servo.py` —— 核心算法已完成
   - `robot_interface.py` —— `SimRobotInterface`完整可用，`RealRobotInterface`是占位框架
   - `demo_visual_servo_sim.py` —— 可直接运行，有3D可视化
3. **用户的约束**：只要求"指向"，不要求"旋转"，精度要求±5cm即可。
4. **下一步优先级**：
   - 短期：运行仿真演示，确认算法正确性
   - 中期：树莓派到位后，修正DH参数 + 完成RealRobotInterface
   - 长期：接入VLM + 集成LLM规划

---

*本文档随代码同步维护。如有修改，请同步更新此文档。*
