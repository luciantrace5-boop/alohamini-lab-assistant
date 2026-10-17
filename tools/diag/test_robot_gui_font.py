#!/usr/bin/env python3
"""测试 robot_gui.py 导入时的字体情况"""
import sys
sys.path.insert(0, "src")

# 模拟 robot_gui.py 的导入顺序
import os
print("Python 解释器:", sys.prefix)
print("TCL_LIBRARY 环境变量:", os.environ.get('TCL_LIBRARY', '未设置'))

# 设置环境变量（和 robot_gui.py 一样）
os.environ['TCL_LIBRARY'] = '/usr/share/tcltk/tcl8.6'
os.environ['TK_LIBRARY'] = '/usr/share/tcltk/tk8.6'
os.environ['XDG_DATA_DIRS'] = '/usr/share:' + os.environ.get('XDG_DATA_DIRS', '/usr/local/share:/usr/share')

print("设置后 TCL_LIBRARY:", os.environ.get('TCL_LIBRARY'))

# 现在导入 tkinter
import tkinter as tk
import tkinter.font as tkfont

root = tk.Tk()
root.withdraw()

fonts = set(tkfont.families())
print("=" * 50)
print(f"总字体数: {len(fonts)}")
print("=" * 50)

# 检查中文字体
chinese_fonts = [f for f in fonts if 'CJK' in f]
print(f"\nCJK 字体数量: {len(chinese_fonts)}")
if chinese_fonts:
    print(f"✓ 找到中文字体: {chinese_fonts[:3]}")
else:
    print("✗ 未找到中文字体")
    print(f"\n可用字体示例: {list(sorted(fonts))[:10]}")

root.destroy()
