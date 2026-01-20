# -*- coding: utf-8 -*-
"""
配置加载模块
实现YAML配置文件的加载、解析和管理
"""

import os
import yaml
import logging
from typing import Dict, Any

# 初始化日志
logger = logging.getLogger(__name__)


class ConfigLoader:
    """
    配置加载器，用于加载和管理YAML配置文件
    """

    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(ConfigLoader, cls).__new__(cls)
        return cls._instance

    def __init__(self, config_path: str = None):
        """
        初始化配置加载器

        Args:
            config_path: 配置文件路径，如果为None则使用默认路径
        """
        if not hasattr(self, '_config'):
            self._config = {}
            self._config_path = config_path or os.path.join(os.path.dirname(__file__), '..', 'config', 'config.yaml')
            self.load_config()

    def load_config(self) -> None:
        """
        加载配置文件
        """
        try:
            logger.info(f"正在加载配置文件: {self._config_path}")

            with open(self._config_path, 'r', encoding='utf-8') as f:
                self._config = yaml.safe_load(f)

            logger.info(f"配置文件加载成功")

        except FileNotFoundError:
            logger.error(f"配置文件不存在: {self._config_path}")
            raise
        except yaml.YAMLError as e:
            logger.error(f"配置文件解析错误: {e}")
            raise
        except Exception as e:
            logger.error(f"加载配置文件失败: {e}")
            raise

    def get_config(self, key_path: str = None, default: Any = None) -> Any:
        """
        获取配置参数

        Args:
            key_path: 配置参数的路径，使用点号分隔，如 "model.common.random_state"
            default: 默认值，如果配置参数不存在则返回该值

        Returns:
            配置参数值
        """
        if key_path is None:
            return self._config

        keys = key_path.split('.')
        value = self._config

        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            logger.warning(f"配置参数不存在: {key_path}，返回默认值: {default}")
            return default

    def reload_config(self) -> None:
        """
        重新加载配置文件
        """
        logger.info("重新加载配置文件...")
        self.load_config()


# 创建全局配置加载器实例
config_loader = ConfigLoader()


# 简化的配置获取函数
def get_config(key_path: str = None, default: Any = None) -> Any:
    """
    获取配置参数的简化接口

    Args:
        key_path: 配置参数的路径，使用点号分隔，如 "model.common.random_state"
        default: 默认值，如果配置参数不存在则返回该值

    Returns:
        配置参数值
    """
    return config_loader.get_config(key_path, default)


# 简化的配置重新加载函数
def reload_config() -> None:
    """
    重新加载配置文件的简化接口
    """
    config_loader.reload_config()