# -*- coding: utf-8 -*-
"""
模型加载模块
实现双模型（分类/金额回归）加载、单例管理、加载异常处理
"""

import os
import sys
import logging
import joblib
import pickle
from typing import Tuple, Any

# 只在需要时导入StackingEnsemble
def get_app_root():
    """
    获取应用程序根目录，处理PyInstaller打包后的路径问题
    特别处理macOS系统下.app包的路径结构
    """
    if getattr(sys, 'frozen', False):
        # PyInstaller打包后的路径
        exec_dir = os.path.dirname(sys.executable)

        # 处理macOS系统下.app包的特殊路径结构
        if sys.platform == 'darwin' and 'Contents/MacOS' in exec_dir:
            # macOS .app包结构：.app/Contents/MacOS/executable
            # 资源文件应该在.app/Contents/Resources/目录下
            return os.path.join(exec_dir, '../Resources')
        else:
            return exec_dir
    else:
        # 开发环境下的路径
        return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# 初始化日志
logger = logging.getLogger(__name__)

"""模型加载器，采用单例模式管理分类（堆叠）和回归模型"""


class ModelLoader:
    """模型加载器，采用单例模式管理分类和回归模型"""

    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(ModelLoader, cls).__new__(cls)
        return cls._instance

    def __init__(self):
        # 获取应用程序根目录
        app_root = get_app_root()

        # 根据环境配置模型路径
        if getattr(sys, 'frozen', False):
            # 打包环境：模型文件在根目录的models/下
            models_dir = os.path.join(app_root, "models")
        else:
            # 开发环境：模型文件在resources/models/下
            models_dir = os.path.join(app_root, "resources", "models")

        # 动态确定分类模型路径 - 优先使用XGBoost分类器
        stacking_model_path = os.path.join(models_dir, "stacking_model_20251222_194645.pkl")
        xgb_classifier_model_path = os.path.join(models_dir, "xgb_classifier_20260114_123647.pkl")
        
        # 检查哪个模型文件存在，优先使用XGBoost分类器
        if os.path.exists(xgb_classifier_model_path):
            self.class_model_path = xgb_classifier_model_path
            self.is_stacking_model = False
        elif os.path.exists(stacking_model_path):
            self.class_model_path = stacking_model_path
            self.is_stacking_model = True
        else:
            # 如果都不存在，使用默认的路径（可能是stacking）
            self.class_model_path = stacking_model_path
            self.is_stacking_model = True

        self.reg_model_path = os.path.join(models_dir, "xgb_reg_model_20251222_232441.pkl")  # 回归模型路径

        # 加载状态
        self._class_model_loaded = False
        self._reg_model_loaded = False

        # 模型实例
        self.class_model = None  # 单一XGBoost或StackingEnsemble实例
        self.reg_model = None

    def load_model(self, model_path):
        """复用通用模型加载逻辑，兼容 joblib/pickle，适配不同模型类型"""
        logger.info(f"📂 加载模型: {model_path}")
        model = None
        try:
            model = joblib.load(model_path)
        except Exception as e1:
            try:
                with open(model_path, 'rb') as f:
                    model = pickle.load(f)
            except Exception as e2:
                raise RuntimeError(f"无法加载模型 {model_path}：joblib 失败 ({e1})，pickle 也失败 ({e2})")

        # 根据模型路径判断模型类型并设置验证要求
        is_regression = 'reg' in model_path.lower()
        is_stacking = 'stacking' in model_path.lower()
        
        if is_regression:  # 回归模型
            required_methods = ['predict']  # 回归模型只需要 predict 方法
        else:  # 分类模型
            required_methods = ['predict', 'predict_proba']  # 分类模型需要这两个方法

        for method in required_methods:
            if not hasattr(model, method):
                raise ValueError(f"加载的模型缺少 '{method}' 方法: {model_path}")

        logger.info("✅ 模型加载完成")
        return model

    def _find_latest_reg_model(self, model_dir: str = None) -> str:
        """
        查找最新的回归模型文件（原有逻辑不变）
        """
        try:
            # 如果没有提供模型目录，使用默认的models目录
            if model_dir is None:
                app_root = get_app_root()
                # 根据环境配置模型目录
                if getattr(sys, 'frozen', False):
                    model_dir = os.path.join(app_root, "models")
                else:
                    model_dir = os.path.join(app_root, "resources", "models")

            if not os.path.exists(model_dir):
                raise FileNotFoundError(f"回归模型目录不存在: {model_dir}")

            model_files = []
            for file in os.listdir(model_dir):
                if file.startswith("xgb_reg_model_") and file.endswith(".pkl"):
                    file_path = os.path.join(model_dir, file)
                    model_files.append((os.path.getmtime(file_path), file_path))

            if not model_files:
                raise FileNotFoundError(f"回归模型目录中未找到模型文件: {model_dir}")

            latest_model = sorted(model_files, reverse=True)[0][1]
            logger.info(f"找到最新回归模型: {latest_model}")
            return latest_model

        except Exception as e:
            logger.error(f"查找最新回归模型失败: {e}")
            raise

    def load_classification_model(self) -> None:
        """加载分类模型（支持单一XGBoost和堆叠模型）"""
        try:
            if not os.path.exists(self.class_model_path):
                raise FileNotFoundError(f"分类模型文件不存在: {self.class_model_path}")

            # 根据模型类型进行适当的加载处理
            if self.is_stacking_model:
                # 如果是堆叠模型，需要导入类定义
                from core.ensemble_models import StackingEnsemble
                sys.modules['__main__'].StackingEnsemble = StackingEnsemble
                model_type_name = "堆叠"
            else:
                model_type_name = "XGBoost分类"
                
            logger.info(f"开始加载{model_type_name}模型: {self.class_model_path}")
            self.class_model = self.load_model(self.class_model_path)
            self._class_model_loaded = True
            logger.info(f"{model_type_name}模型加载成功")

        except Exception as e:
            logger.error(f"加载{'堆叠' if self.is_stacking_model else 'XGBoost分类'}模型失败: {e}")
            self._class_model_loaded = False
            raise

    def load_regression_model(self, model_path: str = None) -> None:
        """加载回归模型（原有逻辑不变，仅替换加载方式为通用load_model）"""
        try:
            if model_path is None:
                self.reg_model_path = self._find_latest_reg_model()
            else:
                self.reg_model_path = model_path

            if not os.path.exists(self.reg_model_path):
                raise FileNotFoundError(f"回归模型文件不存在: {self.reg_model_path}")

            logger.info(f"开始加载回归模型: {self.reg_model_path}")
            self.reg_model = self.load_model(self.reg_model_path)  # 复用通用加载逻辑
            self._reg_model_loaded = True
            logger.info("回归模型加载成功")

        except Exception as e:
            logger.error(f"加载回归模型失败: {e}")
            self._reg_model_loaded = False
            raise

    def load_all_models(self, reg_model_path: str = None) -> Tuple[Any, Any]:
        """加载所有模型（原有逻辑不变）"""
        try:
            logger.info("开始加载所有模型")
            self.load_classification_model()
            self.load_regression_model(reg_model_path)
            logger.info("所有模型加载完成")
            return self.class_model, self.reg_model

        except Exception as e:
            logger.error(f"加载所有模型失败: {e}")
            raise

    @property
    def is_class_model_loaded(self) -> bool:
        return self._class_model_loaded

    @property
    def is_reg_model_loaded(self) -> bool:
        return self._reg_model_loaded

    @property
    def is_all_models_loaded(self) -> bool:
        return self._class_model_loaded and self._reg_model_loaded


# 单例实例化
model_loader = ModelLoader()