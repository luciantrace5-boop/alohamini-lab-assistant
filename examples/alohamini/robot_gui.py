#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# ========================================
# 强制设置环境变量以确保中文字体正常显示
# 必须在导入 tkinter 之前执行！
import os
import sys

# 强制使用系统的 tcl/tk 以支持中文字体
os.environ['TCL_LIBRARY'] = '/usr/share/tcltk/tcl8.6'
os.environ['TK_LIBRARY'] = '/usr/share/tcltk/tk8.6'
os.environ['XDG_DATA_DIRS'] = '/usr/share:' + os.environ.get('XDG_DATA_DIRS', '/usr/local/share:/usr/share')
# ========================================

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from typing import Dict
from typing import Iterable
from typing import List
from typing import Optional

import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog
from tkinter import messagebox
from tkinter import scrolledtext
from tkinter import simpledialog

import zmq
import threading
import subprocess
import requests
import tempfile
try:
    import speech_recognition as sr
except Exception:
    sr = None


SCRIPT_STORE = Path.home() / ".cache" / "lerobot" / "alohamini_gui_scripts.json"
SCRIPT_STORE.parent.mkdir(parents=True, exist_ok=True)

BASE_JOINTS = [
    "arm_left_shoulder_pan.pos",
    "arm_left_shoulder_lift.pos",
    "arm_left_elbow_flex.pos",
    "arm_left_wrist_flex.pos",
    "arm_left_wrist_yaw.pos",
    "arm_left_wrist_roll.pos",
    "arm_left_gripper.pos",
    "arm_right_shoulder_pan.pos",
    "arm_right_shoulder_lift.pos",
    "arm_right_elbow_flex.pos",
    "arm_right_wrist_flex.pos",
    "arm_right_wrist_yaw.pos",
    "arm_right_wrist_roll.pos",
    "arm_right_gripper.pos",
]

# 简写映射：a1-a7 左臂，b1-b7 右臂
SHORT_NAME_MAP = {
    "a1": "arm_left_shoulder_pan.pos",
    "a2": "arm_left_shoulder_lift.pos",
    "a3": "arm_left_elbow_flex.pos",
    "a4": "arm_left_wrist_flex.pos",
    "a5": "arm_left_wrist_yaw.pos",
    "a6": "arm_left_wrist_roll.pos",
    "a7": "arm_left_gripper.pos",
    "b1": "arm_right_shoulder_pan.pos",
    "b2": "arm_right_shoulder_lift.pos",
    "b3": "arm_right_elbow_flex.pos",
    "b4": "arm_right_wrist_flex.pos",
    "b5": "arm_right_wrist_yaw.pos",
    "b6": "arm_right_wrist_roll.pos",
    "b7": "arm_right_gripper.pos",
}

# 反向映射：全称 -> 简写
FULL_TO_SHORT = {v: k for k, v in SHORT_NAME_MAP.items()}

# 使用角度值范围（度），因为 host 发送的是角度值而不是原始位置值
MAX_POSITION = 180
MIN_POSITION = -180


@dataclass
class ScriptStep:
    action: Dict[str, float]
    duration: float


class AlohaMiniGui:
    def __init__(self, master: tk.Tk, remote_ip: str, cmd_port: int, obs_port: int):
        self.master = master
        self.remote_ip = remote_ip
        self.cmd_port = cmd_port
        self.obs_port = obs_port
        self.context = zmq.Context()
        self.cmd_socket = self.context.socket(zmq.PUSH)
        self.cmd_socket.connect(f"tcp://{remote_ip}:{cmd_port}")
        self.obs_socket = self.context.socket(zmq.PULL)
        self.obs_socket.connect(f"tcp://{remote_ip}:{obs_port}")
        self.poller = zmq.Poller()
        self.poller.register(self.obs_socket, zmq.POLLIN)

        self.state: Dict[str, float] = {joint: 0.0 for joint in BASE_JOINTS}  # 角度值，0 是中间位置
        self.state["lift_axis.height_mm"] = 0.0
        self.script_store = self._load_script_store()
        self.current_script_name: str | None = None
        self.stored_actions: List[Dict[str, Any]] = []  # 存储解析后的动作
        self.running_script: bool = False
        self.script_steps: List[ScriptStep] = []
        self.script_index = 0
        self.script_stop_requested = False

        self.joint_vars: Dict[str, tk.IntVar] = {}
        self.joint_entries: Dict[str, tk.StringVar] = {}
        self.joint_sliders: Dict[str, tk.Scale] = {}
        self.script_listbox: tk.Listbox | None = None
        self._lift_step_default = 50.0

        available_fonts = set(tkfont.families())
        print(f"[调试] 可用字体总数: {len(available_fonts)}")

        # 查找 CJK 字体
        cjk_fonts = [f for f in available_fonts if 'CJK' in f or 'cjk' in f.lower()]
        print(f"[调试] CJK 字体: {cjk_fonts[:5] if cjk_fonts else '无'}")

        preferred_fonts = [
            "Noto Sans CJK SC",
            "Noto Sans CJK JP",
            "Noto Sans CJK KR",
            "Noto Sans CJK TC",
            "Noto Serif CJK SC",
            "WenQuanYi Micro Hei",
            "WenQuanYi Zen Hei",
            "Microsoft YaHei",
            "SimHei",
            "SimSun",
            "Arial",
        ]
        # 尝试精确匹配
        chosen_font = next((f for f in preferred_fonts if f in available_fonts), None)

        # 如果没有精确匹配，尝试模糊匹配（不区分大小写）
        if chosen_font is None:
            available_lower = {f.lower(): f for f in available_fonts}
            for pf in preferred_fonts:
                if pf.lower() in available_lower:
                    chosen_font = available_lower[pf.lower()]
                    break

        # 如果还是没有，尝试任何包含 CJK 的字体
        if chosen_font is None:
            for f in available_fonts:
                if 'cjk' in f.lower():
                    chosen_font = f
                    break

        if chosen_font is not None:
            self.master.option_add("*Font", tkfont.Font(family=chosen_font, size=10))
            print(f"使用字体: {chosen_font}")
            self.font_warning = None
        else:
            print("未找到首选中文字体，使用默认字体")
            print(f"可用字体示例: {list(sorted(available_fonts))[:10]}")
            self.font_warning = (
                "当前 Python 环境未找到中文字体，界面可能无法正常显示。"
                "请安装中文字体或检查字体配置。"
            )

        self._build_ui()
        if self.font_warning is not None:
            self.status_label.config(text=self.font_warning)
        self._after_id: Optional[str | int] = None
        self.master.after(50, self._poll_observation)

    def _build_ui(self) -> None:
        self.master.title("AlohaMini 控制面板")
        self.master.geometry("1200x900")

        top_frame = tk.Frame(self.master)
        top_frame.pack(side=tk.TOP, fill=tk.X, padx=8, pady=8)

        tk.Label(top_frame, text="主机:").grid(row=0, column=0, sticky="w")
        self.host_label = tk.Label(top_frame, text=f"{self.remote_ip}:{self.cmd_port}/{self.obs_port}")
        self.host_label.grid(row=0, column=1, sticky="w", padx=(4, 16))

        self.connect_button = tk.Button(top_frame, text="发送当前关节命令", command=self._send_current_joint_positions)
        self.connect_button.grid(row=0, column=2, sticky="w", padx=4)

        base_frame = tk.LabelFrame(self.master, text="底盘控制 (WASD)")
        base_frame.pack(side=tk.TOP, fill=tk.X, padx=8, pady=4)

        self._add_base_buttons(base_frame)

        # 升降台控件（升高/降低/设定高度）
        lift_frame = tk.Frame(base_frame)
        lift_frame.grid(row=1, column=0, columnspan=5, sticky="w", padx=4, pady=(4,0))
        tk.Button(lift_frame, text="升高", width=10, command=lambda: self._change_lift(self._lift_step_default)).grid(row=0, column=0, padx=4)
        tk.Button(lift_frame, text="降低", width=10, command=lambda: self._change_lift(-self._lift_step_default)).grid(row=0, column=1, padx=4)
        tk.Button(lift_frame, text="停止升降", width=10, command=self._stop_lift).grid(row=0, column=2, padx=4)
        tk.Label(lift_frame, text="设定高度 (mm):").grid(row=0, column=3, padx=(12,2))
        self.lift_entry = tk.Entry(lift_frame, width=8)
        self.lift_entry.grid(row=0, column=4, padx=2)
        tk.Button(lift_frame, text="设定", width=8, command=self._set_lift_absolute).grid(row=0, column=5, padx=4)
        self.lift_label = tk.Label(lift_frame, text=f"升降高度: {self.state.get('lift_axis.height_mm', 0.0):.1f} mm")
        self.lift_label.grid(row=0, column=6, padx=(12,0))

        joints_frame = tk.LabelFrame(self.master, text="舵机滑块控制")
        joints_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=4)

        self._build_joint_sliders(joints_frame)
        # 开始轮询，并保存 after id 以便在退出时取消
        try:
            self._after_id = self.master.after(50, self._poll_observation)
        except Exception:
            self._after_id = None
        sequence_frame = tk.LabelFrame(self.master, text="脚本输入 / 已保存操作")
        sequence_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=4)

        self._build_script_editor(sequence_frame)

        # 助手面板（自然语言 -> 动作 -> 执行）
        try:
            self._build_assistant_panel()
        except Exception:
            pass

        status_frame = tk.Frame(self.master)
        status_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=8, pady=4)
        self.status_label = tk.Label(status_frame, text="准备就绪")
        self.status_label.pack(side=tk.LEFT)

    def _build_assistant_panel(self) -> None:
        frame = tk.LabelFrame(self.master, text="助手（文本/语音 -> 指令）")
        frame.pack(side=tk.BOTTOM, fill=tk.X, padx=8, pady=4)

        tk.Label(frame, text="指令文本：").grid(row=0, column=0, sticky='w')
        self.assistant_entry = tk.Entry(frame, width=80)
        self.assistant_entry.grid(row=0, column=1, padx=4, pady=2)

        self.simulate_var = tk.IntVar(value=1)
        self.fast_mode_var = tk.IntVar(value=1)  # 默认启用快速模式
        tk.Checkbutton(frame, text="模拟执行 (不会真的发到机器人)", variable=self.simulate_var).grid(row=1, column=1, sticky='w', padx=4)
        tk.Checkbutton(frame, text="快速模式 (使用轻量级解析，响应更快)", variable=self.fast_mode_var).grid(row=1, column=2, sticky='w', padx=4)

        btn_parse = tk.Button(frame, text="解析", command=lambda: threading.Thread(target=self._assistant_parse).start())
        btn_parse.grid(row=0, column=2, padx=4)

        # 新增：单独的执行按钮，只在解析成功后可用
        self.btn_execute_only = tk.Button(frame, text="执行", command=lambda: threading.Thread(target=self._execute_stored_actions).start(), state=tk.DISABLED)
        self.btn_execute_only.grid(row=0, column=3, padx=4)

        btn_exec = tk.Button(frame, text="解析并执行", command=lambda: threading.Thread(target=self._assistant_parse_and_execute).start())
        btn_exec.grid(row=0, column=4, padx=4)
        btn_rec = tk.Button(frame, text="录音并识别", command=lambda: threading.Thread(target=self._assistant_record_and_process).start())
        btn_rec.grid(row=0, column=5, padx=4)
        btn_rec_exec = tk.Button(frame, text="录音识别并执行", command=lambda: threading.Thread(target=self._assistant_record_parse_execute).start())
        btn_rec_exec.grid(row=0, column=6, padx=4)
        btn_upload = tk.Button(frame, text="上传音频并识别", command=lambda: threading.Thread(target=self._assistant_upload_and_process).start())
        btn_upload.grid(row=0, column=7, padx=4)

        tk.Label(frame, text="解析结果：").grid(row=2, column=0, sticky='nw')
        self.assistant_result = scrolledtext.ScrolledText(frame, height=6, width=120)
        self.assistant_result.grid(row=2, column=1, columnspan=3, padx=4, pady=4)

    def _execute_stored_actions(self) -> None:
        """执行已存储的动作序列"""
        if not self.stored_actions:
            self.status_label.config(text="没有可执行的动作，请先点击解析")
            return

        simulate = bool(self.simulate_var.get())
        if simulate:
            self.status_label.config(text="模拟模式：不实际执行")
            return

        self.status_label.config(text=f"执行 {len(self.stored_actions)} 个动作...")
        try:
            self._execute_actions(self.stored_actions)
            self.status_label.config(text="动作执行完成")
        except Exception as e:
            self.status_label.config(text=f"执行失败: {e}")

    def _assistant_record_parse_execute(self) -> None:
        """录音 -> 识别 -> 解析 -> 执行，一键完成"""
        # 1. 录音（复用 _assistant_record_and_process 的前半段逻辑）
        self.status_label.config(text="录音识别并执行：启动录音...")

        windows_desktop = "/mnt/c/Users/lenovo/Desktop"
        wav_path = os.path.join(windows_desktop, "voice_command.wav")

        win_python = "C:/Users/lenovo/AppData/Local/Programs/Python/Python311/python.exe"
        recorder_script = "C:/Users/lenovo/Desktop/windows_recorder.py"

        if os.path.exists(wav_path):
            os.remove(wav_path)

        ps_cmd = [
            "powershell.exe",
            "-Command",
            f"Start-Process -Wait -FilePath '{win_python}' -ArgumentList '{recorder_script}'"
        ]

        try:
            self.status_label.config(text="请在Windows上完成录音...")
            subprocess.run(ps_cmd, check=True, timeout=15)
        except subprocess.CalledProcessError as e:
            self.status_label.config(text=f"录音启动失败: {e}")
            return
        except Exception as e:
            self.status_label.config(text=f"录音异常: {e}")
            return

        if not os.path.exists(wav_path):
            self.status_label.config(text="未找到录音文件")
            return

        # 2. 识别
        self.status_label.config(text="录音识别并执行：识别中...")
        try:
            api_key = os.environ.get('LLM_API_KEY', '')
            api_url = "https://api.siliconflow.cn/v1/audio/transcriptions"

            headers = {'Authorization': f'Bearer {api_key}'}

            with open(wav_path, 'rb') as f_audio:
                files = {
                    'file': ('audio.wav', f_audio, 'audio/wav'),
                    'model': (None, 'FunAudioLLM/SenseVoiceSmall'),
                }
                response = requests.post(api_url, headers=headers, files=files, timeout=30)
                response.raise_for_status()
                result = response.json()

            if 'text' not in result:
                self.status_label.config(text=f"识别结果异常: {result}")
                return

            text = result['text']
            self.assistant_entry.delete(0, tk.END)
            self.assistant_entry.insert(0, text)
            self.status_label.config(text=f"识别完成: {text}，开始解析并执行...")
        except Exception as e:
            self.status_label.config(text=f"识别失败: {e}")
            return

        # 3. 解析并执行（复用 _assistant_parse_and_execute 的逻辑）
        if not text:
            self.status_label.config(text="识别结果为空")
            return

        try:
            python_path = sys.executable
            if 'miniconda' in python_path or 'conda' in python_path:
                python_path = '/usr/bin/python3'

            project_dir = str(Path(__file__).resolve().parents[2])
            adapter_path = os.path.join(project_dir, 'examples', 'alohamini', 'assistant_llm_adapter.py')

            env = os.environ.copy()
            env['PYTHONPATH'] = project_dir

            # 确保传递 API 配置，否则 adapter 会走规则回退
            for key in ('LLM_API_URL', 'LLM_API_KEY', 'LLM_MODEL'):
                val = os.environ.get(key)
                if val:
                    env[key] = val

            if self.fast_mode_var.get():
                env['LLM_MODEL'] = 'deepseek-ai/DeepSeek-V4-Flash'
                self.status_label.config(text="快速模式：解析中...")
            else:
                env['LLM_MODEL'] = os.environ.get('LLM_MODEL', 'Pro/moonshotai/Kimi-K2.6')
                self.status_label.config(text="标准模式：解析中...")

            proc = subprocess.run([
                python_path,
                adapter_path,
                text,
            ], capture_output=True, text=True, timeout=15, env=env, cwd=project_dir)
            out = proc.stdout.strip()
            if not out:
                out = proc.stderr.strip()

            self.assistant_result.delete('1.0', tk.END)
            self.assistant_result.insert(tk.END, out)

            try:
                parsed = json.loads(out)
            except Exception:
                self.status_label.config(text=f"解析输出不是 JSON，无法执行。原始输出: {out[:100]}")
                return

            if 'actions' not in parsed:
                self.status_label.config(text=f"解析结果不包含 actions 字段。原始输出: {out[:100]}")
                return

            simulate = bool(self.simulate_var.get())
            if simulate:
                self.status_label.config(text="模拟模式：不实际执行")
                return

            self.status_label.config(text="执行中...")
            self._execute_actions(parsed['actions'])
            self.status_label.config(text="录音识别并执行完成")

        except Exception as e:
            self.status_label.config(text=f"解析或执行异常: {e}")

    def _assistant_parse(self) -> None:
        text = self.assistant_entry.get().strip()
        if not text:
            self.status_label.config(text="请输入指令文本")
            return
        self.status_label.config(text="正在解析...")
        try:
            # 调用脚本作为子进程，回退解析器会在本地运行
            python_path = sys.executable
            # 如果是conda的python，可能缺少依赖，尝试使用系统python3
            if 'miniconda' in python_path or 'conda' in python_path:
                python_path = '/usr/bin/python3'

            # 获取项目根目录（examples/alohamini的上一级）
            project_dir = str(Path(__file__).resolve().parents[2])
            adapter_path = os.path.join(project_dir, 'examples', 'alohamini', 'assistant_llm_adapter.py')

            # 设置工作目录和PYTHONPATH
            env = os.environ.copy()
            env['PYTHONPATH'] = project_dir

            # 确保传递 API 配置
            for key in ('LLM_API_URL', 'LLM_API_KEY', 'LLM_MODEL'):
                val = os.environ.get(key)
                if val:
                    env[key] = val

            # 快速模式：使用轻量级模型
            if self.fast_mode_var.get():
                env['LLM_MODEL'] = 'deepseek-ai/DeepSeek-V4-Flash'  # 更快的模型
                self.status_label.config(text="快速模式：调用轻量级解析器...")
            else:
                env['LLM_MODEL'] = os.environ.get('LLM_MODEL', 'Pro/moonshotai/Kimi-K2.6')
                self.status_label.config(text=f"标准模式：调用 {env['LLM_MODEL']}...")

            proc = subprocess.run([
                python_path,
                adapter_path,
                text,
            ], capture_output=True, text=True, timeout=15, env=env, cwd=project_dir)
            out = proc.stdout.strip()
            if not out:
                out = proc.stderr.strip()
            self.assistant_result.delete('1.0', tk.END)
            self.assistant_result.insert(tk.END, out)

            # 尝试存储动作
            try:
                parsed = json.loads(out)
                if 'actions' in parsed:
                    self.stored_actions = parsed['actions']
                    self.btn_execute_only.config(state=tk.NORMAL)
                    self.status_label.config(text=f"解析完成，共 {len(self.stored_actions)} 个动作，可点击执行")
                else:
                    self.stored_actions = []
                    self.btn_execute_only.config(state=tk.DISABLED)
                    self.status_label.config(text="解析完成，但未找到actions字段")
            except json.JSONDecodeError:
                self.stored_actions = []
                self.btn_execute_only.config(state=tk.DISABLED)
                self.status_label.config(text="解析完成，但输出不是有效JSON")

        except Exception as e:
            self.status_label.config(text=f"解析失败: {e}")

    def _assistant_record_and_process(self) -> None:
        # 方案B: Windows录音 + WSL识别
        self.status_label.config(text="正在启动Windows录音...")

        # Windows桌面路径 (WSL可通过/mnt/c访问)
        windows_desktop = "/mnt/c/Users/lenovo/Desktop"
        wav_path = os.path.join(windows_desktop, "voice_command.wav")

        # 调用Windows的python录制音频
        win_python = "C:/Users/lenovo/AppData/Local/Programs/Python/Python311/python.exe"
        recorder_script = "C:/Users/lenovo/Desktop/windows_recorder.py"

        # 先删除旧文件
        if os.path.exists(wav_path):
            os.remove(wav_path)

        # 通过powershell调用Windows录音
        ps_cmd = [
            "powershell.exe",
            "-Command",
            f"Start-Process -Wait -FilePath '{win_python}' -ArgumentList '{recorder_script}'"
        ]

        try:
            self.status_label.config(text="请在Windows上完成录音...")
            subprocess.run(ps_cmd, check=True, timeout=15)
        except subprocess.CalledProcessError as e:
            self.status_label.config(text=f"Windows录音启动失败: {e}")
            return
        except Exception as e:
            self.status_label.config(text=f"录音异常: {e}")
            return

        # 检查录音文件是否生成
        if not os.path.exists(wav_path):
            self.status_label.config(text="未找到录音文件，请检查Windows录音是否成功")
            return

        self.status_label.config(text="识别中...")
        try:
            # 调用 SiliconFlow 语音识别 API
            import requests
            api_key = os.environ.get('LLM_API_KEY', '')
            api_url = "https://api.siliconflow.cn/v1/audio/transcriptions"

            headers = {
                'Authorization': f'Bearer {api_key}'
            }

            with open(wav_path, 'rb') as f_audio:
                files = {
                    'file': ('audio.wav', f_audio, 'audio/wav'),
                    'model': (None, 'FunAudioLLM/SenseVoiceSmall'),
                }
                response = requests.post(api_url, headers=headers, files=files, timeout=30)
                response.raise_for_status()
                result = response.json()

                if 'text' in result:
                    text = result['text']
                    self.assistant_entry.delete(0, tk.END)
                    self.assistant_entry.insert(0, text)
                    self.status_label.config(text=f"识别完成: {text}")
                else:
                    self.status_label.config(text=f"识别结果异常: {result}")
        except Exception as e:
            self.status_label.config(text=f"识别失败: {e}")

    def _assistant_upload_and_process(self) -> None:
        if sr is None:
            self.status_label.config(text="缺少 SpeechRecognition 库，请在终端运行: pip install --user SpeechRecognition")
            return
        path = filedialog.askopenfilename(title='选择音频文件', filetypes=[('WAV 文件', '*.wav'), ('所有文件', '*')])
        if not path:
            return
        self.status_label.config(text=f"识别文件: {path}")
        recognizer = sr.Recognizer()
        try:
            with sr.AudioFile(path) as source:
                audio = recognizer.record(source)
            text = recognizer.recognize_google(audio, language='zh-CN')
            self.assistant_entry.delete(0, tk.END)
            self.assistant_entry.insert(0, text)
            self.status_label.config(text="文件识别完成，可点击解析或解析并执行")
        except sr.UnknownValueError:
            self.status_label.config(text="无法识别音频内容")
        except Exception as e:
            self.status_label.config(text=f"识别失败: {e}")

    def _assistant_parse_and_execute(self) -> None:
        # 先解析
        text = self.assistant_entry.get().strip()
        if not text:
            self.status_label.config(text="请输入指令文本")
            return
        self.status_label.config(text="解析并执行中...")
        try:
            python_path = sys.executable
            # 如果是conda的python，可能缺少依赖，尝试使用系统python3
            if 'miniconda' in python_path or 'conda' in python_path:
                python_path = '/usr/bin/python3'

            # 获取项目根目录（examples/alohamini的上一级）
            project_dir = str(Path(__file__).resolve().parents[2])
            adapter_path = os.path.join(project_dir, 'examples', 'alohamini', 'assistant_llm_adapter.py')

            # 设置工作目录和PYTHONPATH
            env = os.environ.copy()
            env['PYTHONPATH'] = project_dir

            # 确保传递 API 配置
            for key in ('LLM_API_URL', 'LLM_API_KEY', 'LLM_MODEL'):
                val = os.environ.get(key)
                if val:
                    env[key] = val

            # 快速模式：使用轻量级模型
            if self.fast_mode_var.get():
                env['LLM_MODEL'] = 'deepseek-ai/DeepSeek-V4-Flash'  # 更快的模型
                self.status_label.config(text="快速模式：调用轻量级解析器...")
            else:
                env['LLM_MODEL'] = os.environ.get('LLM_MODEL', 'Pro/moonshotai/Kimi-K2.6')
                self.status_label.config(text=f"标准模式：调用 {env['LLM_MODEL']}...")

            proc = subprocess.run([
                python_path,
                adapter_path,
                text,
            ], capture_output=True, text=True, timeout=15, env=env, cwd=project_dir)
            out = proc.stdout.strip()
            if not out:
                out = proc.stderr.strip()
            # 显示解析结果
            self.assistant_result.delete('1.0', tk.END)
            self.assistant_result.insert(tk.END, out)
            try:
                parsed = json.loads(out)
            except Exception:
                self.status_label.config(text="解析输出不是 JSON，无法执行")
                return

            if 'actions' not in parsed:
                self.status_label.config(text="解析结果不包含 actions 字段")
                return

            simulate = bool(self.simulate_var.get())
            if simulate:
                self.status_label.config(text="模拟模式：不实际执行")
                return

            # 直接执行动作
            self._execute_actions(parsed['actions'])

        except Exception as e:
            self.status_label.config(text=f"解析或执行异常: {e}")

    def _execute_actions(self, actions: List[Dict[str, Any]]) -> None:
        """直接执行动作序列"""
        def run():
            for action in actions:
                action_type = action.get('type')
                if action_type == 'base_move':
                    self._send_base_velocity(
                        action.get('x_vel', 0.0),
                        action.get('y_vel', 0.0),
                        action.get('theta_vel', 0.0)
                    )
                    time.sleep(action.get('duration', 1.0))
                    self._send_base_velocity(0.0, 0.0, 0.0)
                elif action_type == 'stop':
                    self._send_base_velocity(0.0, 0.0, 0.0)
                elif action_type == 'lift':
                    self._send_command({"lift_axis.height_mm": action.get('height_mm', 0.0)})
                elif action_type == 'joint':
                    joint_name = action.get('joint', '')
                    pos = action.get('pos', 0.0)
                    self._send_command({joint_name: pos})
                    # 更新GUI显示
                    if joint_name in self.joint_vars:
                        self.joint_vars[joint_name].set(str(int(pos)))
                elif action_type == 'script_ref':
                    script_name = action.get('script_name', '')
                    if script_name in self.script_store:
                        self.script_text.delete('1.0', tk.END)
                        self.script_text.insert('1.0', self.script_store[script_name])
                        self._run_script()
                time.sleep(0.1)
            self.status_label.config(text="动作执行完成")

        threading.Thread(target=run, daemon=True).start()

    def _add_base_buttons(self, frame: tk.Frame) -> None:
        button_spec = [
            ("前进 (W)", lambda: self._send_base_velocity(0.15, 0.0, 0.0)),
            ("后退 (S)", lambda: self._send_base_velocity(-0.15, 0.0, 0.0)),
            ("左转 (A)", lambda: self._send_base_velocity(0.0, 0.0, 45.0)),
            ("右转 (D)", lambda: self._send_base_velocity(0.0, 0.0, -45.0)),
            ("停止底盘", lambda: self._send_base_velocity(0.0, 0.0, 0.0)),
        ]
        for idx, (text, command) in enumerate(button_spec):
            button = tk.Button(frame, text=text, width=16, command=command)
            button.grid(row=0, column=idx, padx=4, pady=4)

    def _build_joint_sliders(self, frame: tk.Frame) -> None:
        # 分成左右两列：左臂(a) 和 右臂(b)
        left_frame = tk.LabelFrame(frame, text="左臂 (a1-a7)")
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=4)

        right_frame = tk.LabelFrame(frame, text="右臂 (b1-b7)")
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=4, pady=4)

        for idx, joint in enumerate(BASE_JOINTS):
            short_name = FULL_TO_SHORT.get(joint, "")

            # 判断是左臂还是右臂
            if joint.startswith("arm_left"):
                parent = left_frame
            else:
                parent = right_frame

            row = idx % 7 if joint.startswith("arm_left") else (idx - 7) % 7

            # 列0：简写 (a1, a2, ...)
            tk.Label(parent, text=short_name, width=4, anchor="w", fg="blue").grid(row=row, column=0, sticky="w", padx=(5, 2))

            # 列1：舵机名
            tk.Label(parent, text=joint.replace(".pos", "").replace("arm_left_", "").replace("arm_right_", ""), width=18, anchor="w").grid(row=row, column=1, sticky="w", padx=(2, 5))

            # 列2：当前位置显示
            pos_var = tk.StringVar(value="0")
            tk.Label(parent, textvariable=pos_var, width=6).grid(row=row, column=2, padx=2)

            # 列3：目标位置输入框
            target_var = tk.StringVar(value="0")
            entry = tk.Entry(parent, textvariable=target_var, width=6)
            entry.grid(row=row, column=3, padx=2)

            # 列4：发送按钮
            btn = tk.Button(parent, text="设置", width=5,
                          command=lambda j=joint, t=target_var: self._on_joint_slider(j, t.get()))
            btn.grid(row=row, column=4, padx=2)

            # 保存引用
            self.joint_vars[joint] = pos_var
            self.joint_entries[joint] = target_var

    def _build_script_editor(self, frame: tk.Frame) -> None:
        left_frame = tk.Frame(frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=4)

        right_frame = tk.Frame(frame)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=4, pady=4)

        tk.Label(left_frame, text="脚本编辑器（每行一条命令）：").pack(anchor="w")
        self.script_text = scrolledtext.ScrolledText(left_frame, height=10, width=80)
        self.script_text.pack(fill=tk.BOTH, expand=True, pady=(0, 4))

        example = (
            "# 示例命令（支持简写 a1-a7=左臂, b1-b7=右臂）：\n"
            "# 左臂抬起 1 秒\n"
            "a2=30 1.0\n"
            "# 左臂肘弯曲\n"
            "a3=45 1.0\n"
            "# 等待 0.5 秒\n"
            "wait 0.5\n"
            "# 左夹爪闭合\n"
            "a7=10 0.5\n"
            "# 也可使用完整名称：arm_left_shoulder_lift.pos=30 1.0\n"
        )
        tk.Label(left_frame, text=example, justify=tk.LEFT, fg="gray").pack(anchor="w")

        button_frame = tk.Frame(left_frame)
        button_frame.pack(fill=tk.X, pady=4)
        tk.Button(button_frame, text="运行脚本", command=self._run_script).pack(side=tk.LEFT, padx=4)
        tk.Button(button_frame, text="停止脚本", command=self._stop_script).pack(side=tk.LEFT, padx=4)
        tk.Button(button_frame, text="保存脚本", command=self._save_script).pack(side=tk.LEFT, padx=4)
        tk.Button(button_frame, text="加载脚本文件", command=self._load_script_file).pack(side=tk.LEFT, padx=4)

        tk.Label(right_frame, text="已保存脚本：").pack(anchor="w")
        self.script_listbox = tk.Listbox(right_frame, height=16, width=32)
        self.script_listbox.pack(fill=tk.Y, expand=True)
        self.script_listbox.bind("<<ListboxSelect>>", self._on_script_select)

        bottom_buttons = tk.Frame(right_frame)
        bottom_buttons.pack(fill=tk.X, pady=4)
        tk.Button(bottom_buttons, text="加载", command=self._load_saved_script).pack(side=tk.LEFT, padx=2)
        tk.Button(bottom_buttons, text="删除", command=self._delete_saved_script).pack(side=tk.LEFT, padx=2)

        self._refresh_script_listbox()

    def _refresh_script_listbox(self) -> None:
        if self.script_listbox is None:
            return
        self.script_listbox.delete(0, tk.END)
        for name in sorted(self.script_store.keys()):
            self.script_listbox.insert(tk.END, name)

    def _load_script_store(self) -> Dict[str, str]:
        if not SCRIPT_STORE.exists():
            return {}
        try:
            with SCRIPT_STORE.open("r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def _save_script_store(self) -> None:
        with SCRIPT_STORE.open("w", encoding="utf-8") as f:
            json.dump(self.script_store, f, indent=2)

    def _send_command(self, command: Dict[str, Any]) -> None:
        try:
            payload = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0, **command}
            self.cmd_socket.send_string(json.dumps(payload))
            self.status_label.config(text=f"已发送 {len(payload)} 个键")
        except Exception as exc:
            self.status_label.config(text=f"发送失败：{exc}")

    def _send_base_velocity(self, x_vel: float, y_vel: float, theta_vel: float) -> None:
        self._send_command({"x.vel": x_vel, "y.vel": y_vel, "theta.vel": theta_vel})

    def _send_lift_relative(self, delta_mm: float) -> None:
        height = float(self.state.get("lift_axis.height_mm", 0.0) + delta_mm)
        height = max(0.0, height)
        self.state["lift_axis.height_mm"] = height
        self._send_command({"lift_axis.height_mm": height})
        try:
            if hasattr(self, 'lift_label') and self.lift_label is not None:
                self.lift_label.config(text=f"升降高度: {height:.1f} mm")
        except Exception:
            pass

    def _change_lift(self, delta_mm: float) -> None:
        self._send_lift_relative(delta_mm)

    def _on_slider_release(self, joint: str) -> None:
        if joint not in self.joint_vars:
            return
        value = self.joint_vars[joint].get()
        self._on_joint_slider(joint, str(value))

    def _set_lift_absolute(self) -> None:
        try:
            v = float(self.lift_entry.get())
            v = max(0.0, v)
        except Exception:
            self.status_label.config(text="无效高度值")
            return
        self.state["lift_axis.height_mm"] = v
        self._send_command({"lift_axis.height_mm": v})
        try:
            if hasattr(self, 'lift_label') and self.lift_label is not None:
                self.lift_label.config(text=f"升降高度: {v:.1f} mm")
        except Exception:
            pass

    def _stop_lift(self) -> None:
        self._send_command({"lift_axis.vel": 0.0})
        self.status_label.config(text="已发送：停止升降")

    def _on_joint_slider(self, joint: str, value: str) -> None:
        pos = int(float(value))
        self.state[joint] = float(pos)
        self._send_command({joint: pos})

    def _send_current_joint_positions(self) -> None:
        command = {joint: float(var.get()) for joint, var in self.joint_vars.items()}
        self._send_command(command)

    def _poll_observation(self) -> None:
        try:
            socks = dict(self.poller.poll(timeout=5))
            if self.obs_socket in socks:
                msg = self.obs_socket.recv_string(zmq.NOBLOCK)
                obs = json.loads(msg)
                for key, value in obs.items():
                    if isinstance(value, (int, float)):
                        self.state[key] = float(value)
                        if key in self.joint_sliders:
                            self.joint_vars[key].set(int(value))
                        if key == "lift_axis.height_mm":
                            try:
                                if hasattr(self, 'lift_label') and self.lift_label is not None:
                                    self.lift_label.config(text=f"升降高度: {float(value):.1f} mm")
                            except Exception:
                                pass
        except zmq.Again:
            pass
        except Exception as exc:
            self.status_label.config(text=f"观测错误：{exc}")

        if self._after_id is not None:
            self.master.after_cancel(self._after_id)
        self._after_id = self.master.after(50, self._poll_observation)

    def _expand_short_name(self, name: str) -> str:
        """将简写 a1-a7, b1-b7 转换为完整舵机名"""
        name_lower = name.lower().strip()
        if name_lower in SHORT_NAME_MAP:
            return SHORT_NAME_MAP[name_lower]
        return name

    def _parse_script_text(self, text: str) -> List[ScriptStep]:
        steps: List[ScriptStep] = []
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if parts[0].lower() == "wait":
                if len(parts) != 2:
                    raise ValueError(f"无效的 wait 语法：{line}")
                duration = float(parts[1])
                steps.append(ScriptStep(action={}, duration=duration))
                continue

            # 支持同一行多个舵机，用逗号分隔
            # 格式: a2=45,b3=45 1.0
            duration = 0.5
            if len(parts) > 1:
                try:
                    duration = float(parts[1])
                except ValueError:
                    pass

            # 解析所有舵机赋值（逗号分隔）
            action = {}
            assignments = parts[0].split(",")
            for assignment in assignments:
                if "=" not in assignment:
                    raise ValueError(f"无效的命令行：{line}")
                joint, raw_value = assignment.split("=", 1)
                joint = self._expand_short_name(joint.strip())
                try:
                    position = float(raw_value)
                except ValueError as exc:
                    raise ValueError(f"命令行中的数值无效：{line}") from exc
                action[joint] = position

            steps.append(ScriptStep(action=action, duration=duration))
        if not steps:
            raise ValueError("未找到有效的脚本步骤。")
        return steps

    def _run_script(self) -> None:
        if self.running_script:
            messagebox.showinfo("脚本", "已有脚本正在运行。")
            return
        text = self.script_text.get("1.0", tk.END)
        try:
            self.script_steps = self._parse_script_text(text)
        except ValueError as exc:
            messagebox.showerror("脚本错误", str(exc))
            return
        self.current_script_name = None
        self.script_index = 0
        self.script_stop_requested = False
        self.running_script = True
        self.status_label.config(text="脚本运行中...")
        self._advance_script()

    def _stop_script(self) -> None:
        self.script_stop_requested = True
        self.running_script = False
        self.status_label.config(text="脚本已停止")

    def _advance_script(self) -> None:
        if self.script_stop_requested:
            self.running_script = False
            return
        if self.script_index >= len(self.script_steps):
            self.running_script = False
            self.status_label.config(text="脚本执行完成")
            return
        step = self.script_steps[self.script_index]
        if step.action:
            self._send_command(step.action)
            for joint, value in step.action.items():
                if joint in self.joint_vars:
                    self.joint_vars[joint].set(int(value))
        self.script_index += 1
        if step.duration > 0:
            self.master.after(int(step.duration * 1000), self._advance_script)
        else:
            self.master.after(1, self._advance_script)

    def _save_script(self) -> None:
        name = tk.simpledialog.askstring("保存脚本", "请输入脚本名称：")
        if not name:
            return
        self.script_store[name] = self.script_text.get("1.0", tk.END)
        self._save_script_store()
        self._refresh_script_listbox()
        self.status_label.config(text=f"已保存脚本 '{name}'")

    def _load_script_file(self) -> None:
        path = filedialog.askopenfilename(
            title="打开脚本文件",
            filetypes=[("文本文件", "*.txt"), ("所有文件", "*")],
        )
        if not path:
            return
        with open(path, "r", encoding="utf-8") as f:
            self.script_text.delete("1.0", tk.END)
            self.script_text.insert(tk.END, f.read())
        self.status_label.config(text=f"已加载脚本文件 {path}")

    def _on_script_select(self, event: Any) -> None:
        if self.script_listbox is None:
            return
        selection = self.script_listbox.curselection()
        if not selection:
            return
        name = self.script_listbox.get(selection[0])
        self.current_script_name = name

    def _load_saved_script(self) -> None:
        if not self.current_script_name:
            messagebox.showinfo("加载脚本", "请先选择一个已保存脚本。")
            return
        script = self.script_store.get(self.current_script_name)
        if script is None:
            messagebox.showerror("加载脚本", "未找到选中的脚本。")
            return
        self.script_text.delete("1.0", tk.END)
        self.script_text.insert(tk.END, script)
        self.status_label.config(text=f"已加载保存脚本 '{self.current_script_name}'")

    def _delete_saved_script(self) -> None:
        if not self.current_script_name:
            messagebox.showinfo("删除脚本", "请先选择一个已保存脚本。")
            return
        if messagebox.askyesno("删除", f"确认删除脚本 '{self.current_script_name}'？"):
            self.script_store.pop(self.current_script_name, None)
            self._save_script_store()
            self._refresh_script_listbox()
            self.status_label.config(text=f"已删除 '{self.current_script_name}'")
            self.current_script_name = None

    def _cleanup_sockets(self) -> None:
        try:
            if getattr(self, 'cmd_socket', None) is not None:
                try:
                    self.cmd_socket.close()
                except Exception:
                    pass
        except Exception:
            pass
        try:
            if getattr(self, 'obs_socket', None) is not None:
                try:
                    self.obs_socket.close()
                except Exception:
                    pass
        except Exception:
            pass
        try:
            if getattr(self, 'context', None) is not None:
                try:
                    self.context.term()
                except Exception:
                    pass
        except Exception:
            pass

    def _on_close(self) -> None:
        try:
            self.script_stop_requested = True
            self.running_script = False
        except Exception:
            pass
        try:
            if self._after_id is not None:
                try:
                    self.master.after_cancel(self._after_id)
                except Exception:
                    pass
                self._after_id = None
        except Exception:
            pass
        try:
            self._cleanup_sockets()
        except Exception:
            pass
        try:
            self.master.destroy()
        except Exception:
            pass
        try:
            sys.exit(0)
        except SystemExit:
            raise
        except Exception:
            return


def main() -> None:
    parser = argparse.ArgumentParser(description="AlohaMini 舵机 GUI 控制器")
    parser.add_argument("--remote_ip", default="127.0.0.1", help="Host 主机地址")
    parser.add_argument("--cmd_port", type=int, default=5555, help="ZMQ 命令端口")
    parser.add_argument("--obs_port", type=int, default=5556, help="ZMQ 观测端口")
    args = parser.parse_args()

    root = tk.Tk()
    app = AlohaMiniGui(root, args.remote_ip, args.cmd_port, args.obs_port)
    root.mainloop()


if __name__ == "__main__":
    main()
