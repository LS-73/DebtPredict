import sys
import os
# 添加当前目录到 Python 路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from gui.main_gui import run_gui
run_gui()
