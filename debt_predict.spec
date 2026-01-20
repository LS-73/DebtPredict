import os
import sys
from pathlib import Path
from PyInstaller.building.api import EXE, PYZ, COLLECT
from PyInstaller.building.build_main import Analysis
from PyInstaller.utils.hooks import collect_all

# ========== 关键：手动指定Anaconda的Python DLL路径 ==========
PYTHON_DLL_PATH = "D:\\anaconda\\envs\\debtpredict\\python310.dll"
# XGBoost DLL路径（你的实际路径）
XGBOOST_DLL_PATH = "D:\\anaconda\\envs\\debtpredict\\Library\\mingw-w64\\bin\\xgboost.dll"
# XGBoost包目录路径
XGBOOST_PACKAGE_DIR = "D:\\anaconda\\envs\\debtpredict\\Lib\\site-packages\\xgboost"
# ========== 新增：LightGBM相关路径 ==========
LIGHTGBM_PACKAGE_DIR = "D:\\anaconda\\envs\\debtpredict\\Lib\\site-packages\\lightgbm"
LIGHTGBM_DLL_PATH = "D:\\anaconda\\envs\\debtpredict\\Library\\bin\\lib_lightgbm.dll"

# 将DLL添加到binaries（打包到exe的_internal目录）
binaries = [
    (PYTHON_DLL_PATH, "_internal"),  # Python DLL
    (XGBOOST_DLL_PATH, "xgboost/lib"),  # XGBoost DLL放到xgboost/lib
    (LIGHTGBM_DLL_PATH, "bin"),  # LightGBM DLL
]

# ========== 修复：替换 __file__，适配打包环境 ==========
if len(sys.argv) > 0 and os.path.exists(sys.argv[0]):
    BASE_DIR = os.path.dirname(os.path.abspath(sys.argv[0]))
else:
    try:
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        BASE_DIR = os.getcwd()

# ========== 模型/日志/配置文件路径 ==========
MODELS_SRC_DIR = os.path.join(BASE_DIR, "resources/models")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
CONFIG_SRC = os.path.join(BASE_DIR, "config/config.yaml")

# 确保logs目录存在
if not os.path.exists(LOGS_DIR):
    os.makedirs(LOGS_DIR)

# ========== 收集要打包的文件（datas） ==========
datas = []  # 先定义datas变量！

# 1. 打包XGBoost完整包文件（含VERSION）- 放到datas定义之后
datas.append((XGBOOST_PACKAGE_DIR, "xgboost"))
datas.append((LIGHTGBM_PACKAGE_DIR, "lightgbm"))  # 打包LightGBM
# 2. 打包模型文件（递归收集所有pkl/joblib）
if os.path.exists(MODELS_SRC_DIR):
    for root, dirs, files in os.walk(MODELS_SRC_DIR):
        for file_name in files:
            if file_name.endswith((".pkl", ".joblib")):
                src = os.path.join(root, file_name)
                rel_path = os.path.relpath(root, MODELS_SRC_DIR)
                dst = os.path.join("models", rel_path)
                datas.append((src, dst))
else:
    print(f"⚠️ 警告：模型目录不存在 {MODELS_SRC_DIR}")

# 3. 打包配置文件
if os.path.exists(CONFIG_SRC):
    datas.append((CONFIG_SRC, "config"))
else:
    print(f"⚠️ 警告：配置文件不存在 {CONFIG_SRC}")

# 4. 打包日志目录
datas.append((LOGS_DIR, "logs"))

# ========== 分析主程序（核心：删除重复的binaries参数） ==========
analysis = Analysis(
    ["gui/main_gui.py"],  # 你的主程序入口
    pathex=[BASE_DIR],
    binaries=binaries,  # 仅保留这一个binaries参数（包含Python DLL + XGBoost DLL）
    datas=datas,
    hiddenimports=[
        # 基础依赖
        "pandas", "numpy", "xgboost", "sklearn", "yaml", "logging",
        "joblib", "pickle", "threadpoolctl", "dateutil", "tkinter",
        "tkinter.filedialog", "tkinter.messagebox",
        # 自定义模块
        "core", "core.flow_manager", "core.result_formatter",
        "core.model_loader", "core.config_loader", "core.data_processor",
        "gui.ui_utils", "gui.main_gui",
        # 科学计算库依赖
        "numpy.testing","scipy.sparse","scipy._lib", "sklearn.utils._param_validation",
        "sklearn.base", "unittest", "importlib.resources",
        "scipy.stats", "scipy.stats._sobol", "scipy.stats._qmc",
        # XGBoost隐藏依赖
        "xgboost.core", "xgboost.sklearn",
        "lightgbm", "lightgbm.sklearn", "lightgbm.basic",
        # 标准库
        "pathlib", "re", "datetime", "os", "sys", "typing", "collections"
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "pytest",  "tests", "matplotlib", "seaborn"
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=None,
    noarchive=False,
)

# ========== 构建PYZ和EXE ==========
pyz = PYZ(analysis.pure, analysis.zipped_data, cipher=None)
exe = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="案件质量预测工具",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,  # 关闭UPX压缩，避免DLL损坏
    console=False,  # 保留控制台，方便查看报错
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    win_no_prefer_redirects=True,
    win_private_assemblies=False,
)

# ========== 收集文件并构建最终目录 ==========
coll = COLLECT(
    exe,
    analysis.binaries,
    analysis.zipfiles,
    analysis.datas,
    strip=False,
    upx=False,  # 关闭UPX压缩
    upx_exclude=[],
    name="案件质量预测工具_dist",
)
