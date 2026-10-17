#!/usr/bin/env python3
"""检查 tkinter 可用的字体"""
import tkinter as tk
import tkinter.font as tkfont

root = tk.Tk()
root.withdraw()

available_fonts = sorted(tkfont.families())
print("=" * 60)
print("Tkinter 可用字体列表 (共 {} 个)".format(len(available_fonts)))
print("=" * 60)

# 查找包含中文相关的字体
chinese_fonts = [f for f in available_fonts if any(kw in f.lower() for kw in ['noto', 'cjk', 'chinese', 'hei', 'song', 'kai', 'ming', 'yuan'])]
print("\n可能的中文字体:")
for f in chinese_fonts:
    print(f"  - {f}")

# 检查 robot_gui 使用的字体是否在列表中
print("\n检查特定字体:")
for font_name in ["Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans CJK KR", "Noto Sans CJK TC",
                  "WenQuanYi Micro Hei", "WenQuanYi Zen Hei", "AR PL UMing", "AR PL UKai",
                  "Droid Sans Fallback", "Microsoft YaHei", "SimHei", "SimSun"]:
    status = "✓" if font_name in available_fonts else "✗"
    print(f"  {status} {font_name}")

root.destroy()
