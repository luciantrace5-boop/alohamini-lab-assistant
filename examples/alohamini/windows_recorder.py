#!/usr/bin/env python3
"""
windows_recorder.py
在Windows上运行的录音程序
录制音频并保存到桌面，供WSL读取
"""
import wave
import time
import os
import sys

def record_audio(output_path, duration=5, sample_rate=16000):
    """
    使用Windows内置录音功能录制音频
    """
    try:
        import sounddevice as sd
        import numpy as np

        print(f"录音中... ({duration}秒)")
        print("请对着麦克风说话...")

        # 录制音频
        recording = sd.rec(int(duration * sample_rate),
                          samplerate=sample_rate,
                          channels=1,
                          dtype=np.int16)
        sd.wait()  # 等待录音完成

        # 保存为WAV
        with wave.open(output_path, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(sample_rate)
            wf.writeframes(recording.tobytes())

        print(f"录音已保存: {output_path}")
        return True

    except ImportError:
        print("错误: 需要安装 sounddevice 和 numpy")
        print("请运行: pip install sounddevice numpy")
        return False
    except Exception as e:
        print(f"录音失败: {e}")
        return False

if __name__ == '__main__':
    # 保存到桌面，方便WSL访问
    desktop = os.path.join(os.path.expanduser('~'), 'Desktop')
    output_file = os.path.join(desktop, 'voice_command.wav')

    duration = 5
    if len(sys.argv) > 1:
        duration = int(sys.argv[1])

    print("=" * 40)
    print("AlohaMini 语音录音工具")
    print("=" * 40)

    if record_audio(output_file, duration):
        print("录音完成!")
        print(f"文件位置: {output_file}")
        print("请在GUI中点击'上传音频并识别'按钮选择此文件")
    else:
        print("录音失败，请检查麦克风设置")
        sys.exit(1)
