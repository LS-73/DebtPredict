# -*- coding: utf-8 -*-
"""
模型预测模块
实现双模型（分类/金额回归）推理，生成评分/金额/指标等原始预测值
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Tuple, Optional

# 导入业务常量
from .constants import PROB_THRESHOLD, RATING_THRESHOLDS, COMMON_FEATURES
from .model_loader import model_loader
from .data_processor import DataProcessor

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class Predictor:
    def __init__(self, class_model=None, reg_model=None):
        self.data_processor = DataProcessor()  # 复用原有数据处理器
        self.prediction_results = None
        self.class_model = class_model
        self.reg_model = reg_model
        
    def load_models(self, reg_model_path: str = None):
        """加载模型（复用 ModelLoader 单例）"""
        model_loader.load_all_models(reg_model_path)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        执行预测：分类模型预测回款类别/概率，回归模型预测回款金额
        """
        try:
            logger.info("开始执行预测 | 特征数: %d", len(features))
            
            # 分类预测（回款类别+概率）
            class_preds = self.class_model.predict(features)
            class_probs = self.class_model.predict_proba(features)[:, 1]  # 正类概率
            
            # 回归预测（回款金额）
            reg_preds = self.reg_model.predict(features)
            
            # 整合预测结果
            self.prediction_results = features.copy()
            self.prediction_results['预测回款类别'] = class_preds
            self.prediction_results['预测回款概率'] = class_probs
            self.prediction_results['预测回款金额'] = reg_preds
            
            logger.info("预测完成 | 生成结果数: %d", len(self.prediction_results))
            return self.prediction_results
            
        except Exception as e:
            logger.error(f"预测失败: {e}")
            raise
    
    def predict_classification(self, features: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        使用分类模型预测回款概率
        
        Args:
            features: 特征数据DataFrame
            
        Returns:
            (预测类别, 预测概率)
        """
        try:
            logger.info("开始分类模型预测")
            
            # 检查模型是否已加载
            if not model_loader.is_class_model_loaded:
                raise RuntimeError("分类模型未加载")
            
            # 获取分类模型
            class_model = model_loader.class_model
            
            # 预测类别
            y_pred_class = class_model.predict(features)
            
            # 预测概率
            y_pred_prob = class_model.predict_proba(features)[:, 1]
            
            logger.info(f"分类模型预测完成 | 样本数: {len(features)}")
            logger.info(f"预测回款概率分布: 最小值={y_pred_prob.min():.4f}, 平均值={y_pred_prob.mean():.4f}, 最大值={y_pred_prob.max():.4f}")
            
            return y_pred_class, y_pred_prob
            
        except Exception as e:
            logger.error(f"分类模型预测失败: {e}")
            raise
    
    def predict_regression(self, features: pd.DataFrame, y_pred_prob: np.ndarray) -> np.ndarray:
        """
        使用回归模型预测回款金额
        
        Args:
            features: 特征数据DataFrame
            y_pred_prob: 分类模型预测的回款概率
            
        Returns:
            预测回款金额数组
        """
        try:
            logger.info("开始回归模型预测")
            
            # 检查模型是否已加载
            if not model_loader.is_reg_model_loaded:
                raise RuntimeError("回归模型未加载")
            
            # 获取回归模型
            reg_model = model_loader.reg_model
            
            # 准备回归模型输入（添加分类模型概率作为特征）
            regression_features = features.copy()
            regression_features['还款概率'] = y_pred_prob
            
            # 预测回款金额
            y_pred_amount = reg_model.predict(regression_features)
            
            # 确保预测金额不为负数
            y_pred_amount = np.maximum(y_pred_amount, 0)
            
            # 合理性约束：金额≤借款金额
            if '借款金额' in features.columns:
                max_amounts = features['借款金额'].values
                y_pred_amount = np.minimum(y_pred_amount, max_amounts)
                logger.info("已应用金额上限约束（≤借款金额）")
            
            logger.info(f"回归模型预测完成 | 样本数: {len(features)}")
            logger.info(f"预测回款金额分布: 最小值={y_pred_amount.min():.2f}, 平均值={y_pred_amount.mean():.2f}, 最大值={y_pred_amount.max():.2f}")
            
            return y_pred_amount
            
        except Exception as e:
            logger.error(f"回归模型预测失败: {e}")
            raise
    
    def calculate_rating(self, prob: float) -> str:
        """
        根据预测概率计算回款评级
        
        Args:
            prob: 预测回款概率
            
        Returns:
            回款评级（A-E）
        """
        for rating, threshold in RATING_THRESHOLDS.items():
            if prob >= threshold:
                return rating
        return 'E'
    
    def batch_predict(self, data: pd.DataFrame, prob_threshold: float = PROB_THRESHOLD) -> pd.DataFrame:
        """
        批量预测（核心修改：适配 StackingEnsemble 堆叠模型，使用指定的10个自变量）
        Args:
            data: 预处理后的推理特征DataFrame
            prob_threshold: 分类概率阈值
        Returns:
            预测结果DataFrame（含回款类别、概率、金额）
        """
        try:
            logger.info(f"开始批量预测 | 样本数: {len(data)}")
            
            # 1. 选择模型推理所需的10个自变量
            inference_data = data[COMMON_FEATURES].copy()
            logger.info(f"使用COMMON_FEATURES定义的{len(COMMON_FEATURES)}个自变量进行推理")
            
            # 2. 直接使用DataFrame进行预测（保留特征名称，避免警告）
            
            # 3. 堆叠分类模型预测（回款类别+概率）
            pred_class = self.class_model.predict(inference_data)  # StackingEnsemble.predict
            pred_proba = self.class_model.predict_proba(inference_data)[:, 1]  # 回款概率（正类）
            
            # 4. 回归预测（仅对高概率样本）
            pred_amount = np.zeros(len(inference_data))  # 初始化金额数组
            
            # 筛选满足概率阈值的样本进行回归预测
            regression_mask = pred_proba >= prob_threshold
            eligible_count = regression_mask.sum()
            logger.info(f"筛选回归样本 | 满足条件（概率 ≥ {prob_threshold}）: {eligible_count} 个")
            
            if eligible_count > 0:
                # 构造回归输入：基础特征 + 还款概率
                X_reg = inference_data.loc[regression_mask].copy()
                X_reg['还款概率'] = pred_proba[regression_mask]
                
                logger.info("💰 进行回归预测...")
                y_pred_amount = self.reg_model.predict(X_reg)
                
                # 合理性约束：金额 ≥ 0，且 ≤ 借款金额
                if '借款金额' in inference_data.columns:
                    max_amounts = inference_data.loc[regression_mask, '借款金额'].values
                    y_pred_amount = np.clip(y_pred_amount, 0, max_amounts)
                
                # 写回结果
                pred_amount[regression_mask] = y_pred_amount
            else:
                logger.info("⚠️ 无满足条件的样本，跳过回归预测")
            
            # 5. 构造预测结果
            self.prediction_results = pd.DataFrame({
                '预测回款类别': pred_class.astype(int),
                '预测回款概率': pred_proba.round(4),
                '预测回款金额': pred_amount.round(2)
            })
            
            logger.info("批量预测完成")
            return self.prediction_results
            
        except Exception as e:
            logger.error(f"批量预测失败: {e}")
            raise
    
    def predict_from_file(self, file_path: str, encoding: str = 'utf-8', include_original: bool = True) -> pd.DataFrame:
        """
        从文件中加载数据并进行预测
        
        Args:
            file_path: 数据文件路径
            encoding: 文件编码
            include_original: 是否包含原始数据
            
        Returns:
            包含预测结果的DataFrame
        """
        try:
            logger.info(f"从文件进行预测: {file_path}")
            
            # 1. 加载并预处理数据
            processed_df = self.data_processor.load_and_preprocess(file_path, encoding, include_targets=False)
            
            # 2. 准备推理数据
            inference_data = self.data_processor.prepare_inference_data(processed_df)
            
            # 3. 批量预测
            prediction_results = self.batch_predict(inference_data)
            
            # 4. 合并原始数据（如果需要）
            if include_original:
                original_df = self.data_processor.load_data(file_path, encoding)
                # 重置索引以确保正确合并
                original_df = original_df.reset_index(drop=True)
                prediction_results = prediction_results.reset_index(drop=True)
                final_results = pd.concat([original_df, prediction_results], axis=1)
            else:
                final_results = prediction_results
            
            logger.info("文件预测完成")
            
            return final_results
            
        except Exception as e:
            logger.error(f"从文件预测失败: {e}")
            raise
    
    def get_prediction_metrics(self, y_true_class: Optional[np.ndarray] = None, 
                              y_pred_class: Optional[np.ndarray] = None,
                              y_true_amount: Optional[np.ndarray] = None,
                              y_pred_amount: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        计算预测指标
        
        Args:
            y_true_class: 真实类别
            y_pred_class: 预测类别
            y_true_amount: 真实金额
            y_pred_amount: 预测金额
            
        Returns:
            预测指标字典
        """
        metrics = {}
        
        try:
            # 计算分类指标
            if y_true_class is not None and y_pred_class is not None:
                from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
                
                metrics['分类准确率'] = accuracy_score(y_true_class, y_pred_class)
                metrics['分类精确率'] = precision_score(y_true_class, y_pred_class)
                metrics['分类召回率'] = recall_score(y_true_class, y_pred_class)
                metrics['分类F1分数'] = f1_score(y_true_class, y_pred_class)
                
                # 如果有概率值，计算AUC
                if hasattr(self.prediction_results, '预测回款概率'):
                    metrics['分类AUC'] = roc_auc_score(y_true_class, self.prediction_results['预测回款概率'])
            
            # 计算回归指标
            if y_true_amount is not None and y_pred_amount is not None:
                from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
                
                # 仅计算有效样本（真实金额>0）
                valid_mask = y_true_amount > 0
                if valid_mask.any():
                    y_true_amount_valid = y_true_amount[valid_mask]
                    y_pred_amount_valid = y_pred_amount[valid_mask]
                    
                    metrics['回归MAE'] = mean_absolute_error(y_true_amount_valid, y_pred_amount_valid)
                    metrics['回归RMSE'] = mean_squared_error(y_true_amount_valid, y_pred_amount_valid, squared=False)
                    metrics['回归R2'] = r2_score(y_true_amount_valid, y_pred_amount_valid)
                else:
                    metrics['回归MAE'] = 0.0
                    metrics['回归RMSE'] = 0.0
                    metrics['回归R2'] = 0.0
            
            logger.info(f"计算预测指标完成: {metrics}")
            
            return metrics
            
        except Exception as e:
            logger.error(f"计算预测指标失败: {e}")
            raise
    
    def close(self) -> None:
        """清理资源"""
        logger.info("清理预测器资源")
        self.prediction_results = None
        self.class_model = None  # 释放模型内存
        self.reg_model = None
