# core/ensemble_models.py
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from typing import List, Tuple, Any, Union

class StackingEnsemble(BaseEstimator, ClassifierMixin):
    """堆叠集成模型类（统一模块路径，适配序列化/反序列化）"""
    def __init__(self, base_models: List[Any], meta_model: Any):
        self.base_models = base_models  # 基模型列表
        self.meta_model = meta_model    # 元模型
        self.fitted = False
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "StackingEnsemble":
        """训练堆叠模型（兼容sklearn接口）"""
        # 训练基模型并生成元特征
        meta_features = []
        for model in self.base_models:
            model.fit(X, y)
            meta_features.append(model.predict_proba(X)[:, 1].reshape(-1, 1))
        
        # 拼接元特征并训练元模型
        meta_X = np.hstack(meta_features)
        self.meta_model.fit(meta_X, y)
        self.fitted = True
        return self
    
    def predict_proba(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """预测概率（堆叠模型核心接口）"""
        # 确保 fitted 属性存在（处理模型加载时未调用 __init__ 的情况）
        if not hasattr(self, 'fitted'):
            self.fitted = True  # 假设加载的模型已经训练过
        
        if not self.fitted:
            raise RuntimeError("StackingEnsemble 未训练，无法预测")
        
        # 基模型生成元特征
        meta_features = []
        
        # 检查输入类型并处理特征名称
        is_dataframe = isinstance(X, pd.DataFrame)
        
        # 对于DataFrame输入，统一转换为numpy数组以避免所有模型的特征名称问题
        # 因为训练时使用的特征处理方式可能与推理时不同
        if is_dataframe:
            X_input = X.values
        else:
            X_input = X
        
        # 检查base_models是实际模型对象还是字符串列表
        if self.base_models and isinstance(self.base_models[0], str):
            # 训练脚本实现方式：base_models是字符串列表，实际模型存储在base_models_trained字典中
            for model_name in self.base_models:
                if hasattr(self, 'base_models_trained') and model_name in self.base_models_trained:
                    model = self.base_models_trained[model_name]
                    # 统一使用numpy数组输入
                    meta_features.append(model.predict_proba(X_input)[:, 1].reshape(-1, 1))
        else:
            # 标准实现方式：base_models是实际模型对象列表
            for model in self.base_models:
                # 统一使用numpy数组输入
                meta_features.append(model.predict_proba(X_input)[:, 1].reshape(-1, 1))
        
        # 元模型预测最终概率
        meta_X = np.hstack(meta_features)
        return self.meta_model.predict_proba(meta_X)
    
    def predict(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """预测类别（堆叠模型核心接口）"""
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)
    
    # 兼容你原有代码的空fit方法（可选，保留向后兼容）
    def fit_dummy(self, X, y):
        return self