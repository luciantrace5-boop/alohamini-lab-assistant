#!/usr/bin/env python3
"""测试字体修复是否生效"""
import os
import sys

# 强制设置环境变量（和 robot_gui.py 一样）
os.environ['TCL_LIBRARY'] = '/usr/share/tcltk/tcl8.6'
os.environ['TK_LIBRARY'] = '/usr/share/tcltk/tk8.6'
os.environ['XDG_DATA_DIRS'] = '/usr/share:' + os.environ.get('XDG_DATA_DIRS', '/usr/local/share:/usr/share')

import tkinter as tk
import tkinter.font as tkfont

root = tk.Tk()
root.withdraw()

fonts = set(tkfont.families())
print("=" * 50)
print(f"总字体数: {len(fonts)}")
print("=" * 50)

test_fonts = ["Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans CJK KR", "Arial"]
found = False
for font_name in test_fonts:
    if font_name in fonts:
        print(f"✓ 找到中文字体: {font_name}")
        found = True
        break

if not found:
    print("✗ 未找到中文字体")
    print(f"\n可用字体示例: {list(sorted(fonts))[:10]}")

root.destroy()
