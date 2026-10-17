#!/usr/bin/env python3
"""
简化版双臂舵机控制 GUI
"""
import os
import sys

# 设置环境变量确保中文字体正常
os.environ['TCL_LIBRARY'] = '/usr/share/tcltk/tcl8.6'
os.environ['TK_LIBRARY'] = '/usr/share/tcltk/tk8.6'
os.environ['XDG_DATA_DIRS'] = '/usr/share:' + os.environ.get('XDG_DATA_DIRS', '/usr/local/share:/usr/share')

import tkinter as tk
from tkinter import ttk
import zmq
import json

# 关节列表
LEFT_ARM_JOINTS = [
    ("左肩旋转", "arm_left_shoulder_pan"),
    ("左肩抬起", "arm_left_shoulder_lift"),
    ("左肘弯曲", "arm_left_elbow_flex"),
    ("左腕弯曲", "arm_left_wrist_flex"),
    ("左腕旋转", "arm_left_wrist_yaw"),
    ("左腕滚动", "arm_left_wrist_roll"),
    ("左夹爪", "arm_left_gripper"),
]

RIGHT_ARM_JOINTS = [
    ("右肩旋转", "arm_right_shoulder_pan"),
    ("右肩抬起", "arm_right_shoulder_lift"),
    ("右肘弯曲", "arm_right_elbow_flex"),
    ("右腕弯曲", "arm_right_wrist_flex"),
    ("右腕旋转", "arm_right_wrist_yaw"),
    ("右腕滚动", "arm_right_wrist_roll"),
    ("右夹爪", "arm_right_gripper"),
]

ZMQ_ADDR = "tcp://127.0.0.1:5555"

class SimpleArmGUI:
    def __init__(self, master):
        self.master = master
        master.title("双臂舵机控制")
        master.geometry("800x600")

        # ZMQ 连接
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.PUSH)
        self.sock.connect(ZMQ_ADDR)

        # 创建界面
        self._create_ui()

    def _create_ui(self):
        # 标题
        tk.Label(self.master, text="双臂舵机控制面板", font=("Arial", 16)).pack(pady=10)

        # 创建左右臂框架
        main_frame = tk.Frame(self.master)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 左臂
        left_frame = tk.LabelFrame(main_frame, text="左臂")
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        self.left_sliders = self._create_joint_sliders(left_frame, LEFT_ARM_JOINTS)

        # 右臂
        right_frame = tk.LabelFrame(main_frame, text="右臂")
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)
        self.right_sliders = self._create_joint_sliders(right_frame, RIGHT_ARM_JOINTS)

        # 按钮框架
        btn_frame = tk.Frame(self.master)
        btn_frame.pack(fill=tk.X, padx=10, pady=10)

        tk.Button(btn_frame, text="全部归零", command=self.zero_all).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="全部中间", command=self.center_all).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="紧急停止", command=self.emergency_stop, bg="red", fg="white").pack(side=tk.RIGHT, padx=5)

        # 状态栏
        self.status = tk.Label(self.master, text="就绪", bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.status.pack(side=tk.BOTTOM, fill=tk.X)

    def _create_joint_sliders(self, parent, joints):
        """创建关节滑块"""
        sliders = {}
        for label, joint_name in joints:
            frame = tk.Frame(parent)
            frame.pack(fill=tk.X, padx=5, pady=2)

            tk.Label(frame, text=label, width=10).pack(side=tk.LEFT)

            var = tk.IntVar(value=2000)
            slider = tk.Scale(
                frame,
                from_=0,
                to=4095,
                orient=tk.HORIZONTAL,
                variable=var,
                length=200,
                command=lambda v, j=joint_name: self.on_slider_change(j, v)
            )
            slider.pack(side=tk.LEFT, fill=tk.X, expand=True)

            # 数值显示
            entry = tk.Entry(frame, width=6, textvariable=var)
            entry.pack(side=tk.LEFT, padx=5)

            sliders[joint_name] = {"var": var, "slider": slider, "entry": entry}

        return sliders

    def on_slider_change(self, joint_name, value):
        """滑块变化时发送命令"""
        try:
            pos = int(float(value))
            cmd = {f"{joint_name}.pos": pos}
            self.sock.send_json(cmd)
            self.status.config(text=f"设置 {joint_name} = {pos}")
        except Exception as e:
            self.status.config(text=f"错误: {e}")

    def zero_all(self):
        """所有关节归零"""
        for joint_name, widgets in {**self.left_sliders, **self.right_sliders}.items():
            widgets["var"].set(0)
            self.on_slider_change(joint_name, 0)
        self.status.config(text="全部归零")

    def center_all(self):
        """所有关节到中间位置"""
        for joint_name, widgets in {**self.left_sliders, **self.right_sliders}.items():
            widgets["var"].set(2000)
            self.on_slider_change(joint_name, 2000)
        self.status.config(text="全部中间位置")

    def emergency_stop(self):
        """紧急停止"""
        self.sock.send_json({"type": "stop"})
        self.status.config(text="紧急停止！")

if __name__ == "__main__":
    root = tk.Tk()
    app = SimpleArmGUI(root)
    root.mainloop()
