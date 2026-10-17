#!/usr/bin/env python3
"""
双臂舵机控制 GUI - 使用输入框而非滑块
避免实时滑块与观测数据的冲突
"""
import os
import sys

# 设置环境变量确保中文字体
os.environ['TCL_LIBRARY'] = '/usr/share/tcltk/tcl8.6'
os.environ['TK_LIBRARY'] = '/usr/share/tcltk/tk8.6'

import tkinter as tk
from tkinter import ttk
import zmq
import json
import threading

# 关节列表（左右臂各7个）
LEFT_ARM = [
    ("左肩旋转", "arm_left_shoulder_pan"),
    ("左肩抬起", "arm_left_shoulder_lift"),
    ("左肘弯曲", "arm_left_elbow_flex"),
    ("左腕弯曲", "arm_left_wrist_flex"),
    ("左腕旋转", "arm_left_wrist_yaw"),
    ("左腕滚动", "arm_left_wrist_roll"),
    ("左夹爪", "arm_left_gripper"),
]

RIGHT_ARM = [
    ("右肩旋转", "arm_right_shoulder_pan"),
    ("右肩抬起", "arm_right_shoulder_lift"),
    ("右肘弯曲", "arm_right_elbow_flex"),
    ("右腕弯曲", "arm_right_wrist_flex"),
    ("右腕旋转", "arm_right_wrist_yaw"),
    ("右腕滚动", "arm_right_wrist_roll"),
    ("右夹爪", "arm_right_gripper"),
]

ZMQ_CMD = "tcp://127.0.0.1:5555"
ZMQ_OBS = "tcp://127.0.0.1:5556"


class ArmControlGUI:
    def __init__(self, master):
        self.master = master
        master.title("双臂舵机控制 - 输入框版本")
        master.geometry("900x700")

        # ZMQ 连接
        self.ctx = zmq.Context()
        self.cmd_sock = self.ctx.socket(zmq.PUSH)
        self.cmd_sock.connect(ZMQ_CMD)

        self.obs_sock = self.ctx.socket(zmq.PULL)
        self.obs_sock.connect(ZMQ_OBS)

        # 数据存储
        self.current_pos = {}  # 当前位置（从观测获取）
        self.target_vars = {}  # 目标位置输入框

        self._create_ui()
        self._start_observation_thread()

    def _create_ui(self):
        # 标题
        tk.Label(self.master, text="双臂舵机控制", font=("Noto Sans CJK SC", 16)).pack(pady=10)

        # 主框架
        main = tk.Frame(self.master)
        main.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # 左臂框架
        left_frame = tk.LabelFrame(main, text="左臂")
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        self._create_arm_controls(left_frame, LEFT_ARM)

        # 右臂框架
        right_frame = tk.LabelFrame(main, text="右臂")
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)
        self._create_arm_controls(right_frame, RIGHT_ARM)

        # 按钮框架
        btn_frame = tk.Frame(self.master)
        btn_frame.pack(fill=tk.X, padx=10, pady=10)

        tk.Button(btn_frame, text="全部归零", command=lambda: self.set_all(0),
                 bg="lightblue").pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="全部中间", command=lambda: self.set_all(0),
                 bg="lightgreen").pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="紧急停止", command=self.emergency_stop,
                 bg="red", fg="white").pack(side=tk.RIGHT, padx=5)

        # 状态栏
        self.status = tk.Label(self.master, text="就绪", bd=1, relief=tk.SUNKEN)
        self.status.pack(side=tk.BOTTOM, fill=tk.X)

    def _create_arm_controls(self, parent, joints):
        """创建单臂控制界面"""
        # 表头
        header = tk.Frame(parent)
        header.pack(fill=tk.X, padx=5, pady=2)
        tk.Label(header, text="关节", width=12).pack(side=tk.LEFT)
        tk.Label(header, text="当前位置", width=10).pack(side=tk.LEFT)
        tk.Label(header, text="目标位置", width=10).pack(side=tk.LEFT)
        tk.Label(header, text="操作", width=8).pack(side=tk.LEFT)

        # 分隔线
        tk.Frame(parent, height=2, bg="gray").pack(fill=tk.X, padx=5)

        for label, joint_name in joints:
            row = tk.Frame(parent)
            row.pack(fill=tk.X, padx=5, pady=3)

            # 关节名称
            tk.Label(row, text=label, width=12, anchor="w").pack(side=tk.LEFT)

            # 当前位置显示（从观测更新）
            curr_var = tk.StringVar(value="--")
            tk.Label(row, textvariable=curr_var, width=10).pack(side=tk.LEFT)
            self.current_pos[joint_name] = curr_var

            # 目标位置输入框
            target_var = tk.StringVar(value="0")
            entry = tk.Entry(row, textvariable=target_var, width=10)
            entry.pack(side=tk.LEFT, padx=5)
            self.target_vars[joint_name] = target_var

            # 设置按钮
            btn = tk.Button(row, text="设置", width=6,
                          command=lambda j=joint_name: self.send_joint_cmd(j))
            btn.pack(side=tk.LEFT, padx=5)

    def send_joint_cmd(self, joint_name):
        """发送单个关节命令"""
        try:
            pos = float(self.target_vars[joint_name].get())
            cmd = {
                f"{joint_name}.pos": pos,
                "x.vel": 0.0,
                "y.vel": 0.0,
                "theta.vel": 0.0,
            }
            self.cmd_sock.send_json(cmd)
            self.status.config(text=f"设置 {joint_name} = {pos:.2f}")
        except ValueError:
            self.status.config(text=f"错误：{joint_name} 输入无效")

    def set_all(self, pos):
        """设置所有关节到同一位置"""
        for joint_name in self.target_vars:
            self.target_vars[joint_name].set(str(pos))
        # 发送一个包含所有关节的命令
        cmd = {f"{joint_name}.pos": pos for joint_name in self.target_vars}
        cmd.update({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
        self.cmd_sock.send_json(cmd)
        self.status.config(text=f"全部设置为 {pos}")

    def emergency_stop(self):
        """紧急停止"""
        self.cmd_sock.send_json({"type": "stop", "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
        self.status.config(text="紧急停止！")

    def _start_observation_thread(self):
        """启动观测数据接收线程"""
        def receive_obs():
            while True:
                try:
                    msg = self.obs_sock.recv_string()
                    obs = json.loads(msg)

                    # 更新当前位置显示
                    for joint_name in self.current_pos:
                        key = f"{joint_name}.pos"
                        if key in obs:
                            val = obs[key]
                            self.current_pos[joint_name].set(f"{val:.1f}")

                except Exception:
                    pass

        thread = threading.Thread(target=receive_obs, daemon=True)
        thread.start()


if __name__ == "__main__":
    root = tk.Tk()
    app = ArmControlGUI(root)
    root.mainloop()
