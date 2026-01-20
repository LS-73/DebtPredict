# build_exe.py
import os
import shutil
import subprocess
import sys


def clean_old_build():
    """清理旧的打包文件"""
    clean_paths = [
        "案件质量预测工具_dist",
        "案件质量预测工具_build",
        "__pycache__",
    ]
    for path in clean_paths:
        if os.path.exists(path):
            if os.path.isdir(path):
                shutil.rmtree(path)
            else:
                os.remove(path)
    print("✅ 旧打包文件清理完成")


def check_spec_file():
    """检查spec文件是否存在，不存在则提示"""
    spec_path = "debt_predict.spec"
    if not os.path.exists(spec_path):
        print(f"❌ 错误：找不到spec文件 {spec_path}")
        print("请确认：")
        print("1. spec文件已创建并命名为 debt_predict.spec")
        print("2. spec文件与build_exe.py在同一目录")
        sys.exit(1)
    print("✅ spec文件检查通过")


def build_exe():
    """执行打包命令"""
    # 安装/升级依赖
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade",
                           "pyinstaller", "pandas", "xgboost", "scikit-learn", "pyyaml", "joblib"])

    # 执行打包（添加 -y 参数，强制覆盖输出目录）
    spec_path = os.path.abspath("debt_predict.spec")
    cmd = ["pyinstaller", "--clean", "-y", spec_path]  # 新增 -y 参数
    subprocess.check_call(cmd)
    print("✅ PyInstaller打包完成")


def organize_files():
    """整理最终文件结构"""
    dist_dir = "案件质量预测工具_dist"
    target_exe = os.path.join(dist_dir, "案件质量预测工具.exe")
    target_models = os.path.join(dist_dir, "models")
    target_logs = os.path.join(dist_dir, "logs")

    # 移动EXE到根目录
    if os.path.exists(target_exe):
        shutil.move(target_exe, "./案件质量预测工具.exe")
        print("✅ EXE文件已移至根目录")

    # 移动models目录到根目录
    if os.path.exists(target_models):
        if os.path.exists("./models"):
            shutil.rmtree("./models")
        shutil.move(target_models, "./")
        print("✅ models目录已移至根目录")

    # 移动logs目录到根目录
    if os.path.exists(target_logs):
        if os.path.exists("./logs"):
            shutil.rmtree("./logs")
        shutil.move(target_logs, "./")
        print("✅ logs目录已移至根目录")

    # 清理临时目录
    if os.path.exists(dist_dir):
        shutil.rmtree(dist_dir)
    if os.path.exists("案件质量预测工具_build"):
        shutil.rmtree("案件质量预测工具_build")
    print("✅ 临时文件清理完成")


if __name__ == "__main__":
    try:
        clean_old_build()
        check_spec_file()  # 新增：检查spec文件
        build_exe()
        organize_files()
        print("\n🎉 打包完成！最终结构：")
        print("├── 案件质量预测工具.exe")
        print("├── models/")
        print("│   └── (实际模型文件)")
        print("└── logs/")
    except Exception as e:
        print(f"❌ 打包失败：{e}")
        sys.exit(1)