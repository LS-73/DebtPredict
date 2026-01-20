import os
import shutil
import subprocess
import sys


def clean_old_build():
    """清理旧的打包文件"""
    clean_paths = [
        "dist",
        "build",
        "__pycache__",
        "案件质量预测工具.exe",
    ]
    for path in clean_paths:
        if os.path.exists(path):
            try:
                if os.path.isdir(path):
                    shutil.rmtree(path)
                else:
                    os.remove(path)
                print(f"已清理: {path}")
            except Exception as e:
                print(f"警告：清理 {path} 失败: {e}")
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


def check_dependencies():
    """检查必要的依赖是否已安装"""
    required = ["pyinstaller", "pandas", "xgboost", "scikit-learn", "pyyaml", "joblib", "lightgbm"]
    missing = []
    
    for pkg in required:
        try:
            __import__(pkg if pkg != "scikit-learn" else "sklearn")
        except ImportError:
            missing.append(pkg)
    
    if missing:
        print(f"✗ 缺少依赖: {', '.join(missing)}")
        print("正在安装缺失的依赖...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing)
            print("✓ 依赖安装完成")
        except subprocess.CalledProcessError as e:
            print(f"✗ 依赖安装失败: {e}")
            sys.exit(1)
    else:
        print("✓ 所有依赖已安装")


def check_resources():
    """检查必要的资源文件是否存在"""
    required_paths = [
        ("resources/models", "模型目录"),
        ("config/config.yaml", "配置文件"),
        ("gui/main_gui.py", "主程序"),
    ]
    
    missing = []
    for path, name in required_paths:
        if not os.path.exists(path):
            missing.append(f"{name} ({path})")
    
    if missing:
        print(f"✗ 缺少必要文件:")
        for item in missing:
            print(f"  - {item}")
        sys.exit(1)
    
    print("✓ 资源文件检查通过")


def build_exe():
    """执行打包命令"""
    spec_path = os.path.abspath("debt_predict.spec")
    cmd = ["pyinstaller", "--clean", "-y", spec_path]
    
    print("开始打包...")
    try:
        subprocess.check_call(cmd)
        print("✓ PyInstaller打包完成")
    except subprocess.CalledProcessError as e:
        print(f"✗ 打包失败: {e}")
        sys.exit(1)


def organize_files():
    """整理最终文件结构"""
    # PyInstaller默认输出到dist目录下
    dist_dir = os.path.join("dist", "案件质量预测工具_dist")
    
    # 检查生成的目录是否存在
    if not os.path.exists(dist_dir):
        print(f"✗ 错误：打包输出目录不存在: {dist_dir}")
        sys.exit(1)
    
    # 检查必要文件
    exe_in_dist = os.path.join(dist_dir, "案件质量预测工具.exe")
    internal_dir = os.path.join(dist_dir, "_internal")
    
    if not os.path.exists(exe_in_dist):
        print(f"✗ 错误：EXE文件未生成: {exe_in_dist}")
        sys.exit(1)
    
    if not os.path.exists(internal_dir):
        print(f"✗ 错误：_internal目录未生成: {internal_dir}")
        sys.exit(1)
    
    # 将dist目录下的所有内容移动到根目录
    try:
        # 遍历dist目录中的所有文件和文件夹
        for item in os.listdir(dist_dir):
            src = os.path.join(dist_dir, item)
            dst = os.path.join(".", item)
            
            # 如果目标已存在，先删除
            if os.path.exists(dst):
                if os.path.isdir(dst):
                    shutil.rmtree(dst)
                else:
                    os.remove(dst)
            
            # 移动文件或目录
            shutil.move(src, dst)
            print(f"✓ 已移动: {item}")
        
        print("✓ 所有文件已移至根目录")
    except Exception as e:
        print(f"✗ 移动文件失败: {e}")
        sys.exit(1)
    
    # 清理临时目录
    try:
        if os.path.exists("dist"):
            shutil.rmtree("dist")
        if os.path.exists("build"):
            shutil.rmtree("build")
        print("✓ 临时文件清理完成")
    except Exception as e:
        print(f"警告：清理临时文件失败: {e}")


if __name__ == "__main__":
    try:
        print("=" * 50)
        print("开始打包案件质量预测工具")
        print("=" * 50)
        
        clean_old_build()
        check_spec_file()
        check_dependencies()
        check_resources()
        build_exe()
        organize_files()
        
        print("\n" + "=" * 50)
        print("✓ 打包完成！")
        print("=" * 50)
        print("生成文件：")
        print("  - 案件质量预测工具.exe")
        print("  - _internal/ (依赖库目录)")
        print("  - models/ (模型文件目录)")
        print("  - logs/ (日志目录)")
        print("\n使用说明：")
        print("  1. 确保以下文件/目录在同一位置：")
        print("     • 案件质量预测工具.exe")
        print("     • _internal/")
        print("     • models/")
        print("  2. 双击运行 案件质量预测工具.exe")
        print("\n注意：不要删除或移动 _internal 目录！")
        
    except KeyboardInterrupt:
        print("\n✗ 用户中断打包")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ 打包失败：{e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)