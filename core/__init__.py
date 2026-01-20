# -*- coding: utf-8 -*-
"""
核心业务逻辑层入口模块
封装统一预测接口，简化GUI调用
"""

import logging
import warnings
import sys
from typing import Dict, List, Tuple, Optional
import pandas as pd
import numpy as np
from core.flow_manager import FlowManager
from core.result_formatter import ResultFormatter
from core.model_loader import ModelLoader
from core.constants import (
    COMMON_FEATURES,
    PROB_THRESHOLD,
    BASE_NUMERIC_COLS,
    CATEGORICAL_COLS,
    AMOUNT_COLS,
    TARGET_CLASS_COL,
    TARGET_REG_COL,
    RATING_THRESHOLDS,
    COST_PARAMS,
    BATCH_SUMMARY_RULES
)

# 配置日志输出到文件，避免在GUI程序中弹出控制台
import os
log_dir = "logs"
if not os.path.exists(log_dir):
    os.makedirs(log_dir)

# 禁用所有警告信息
warnings.filterwarnings('ignore')

# 重定向stderr到文件，彻底避免控制台弹出
if getattr(sys, 'frozen', False):
    # 如果是打包后的exe运行
    sys.stderr = open(os.path.join(log_dir, 'stderr.log'), 'w', encoding='utf-8')
    sys.stdout = open(os.path.join(log_dir, 'stdout.log'), 'w', encoding='utf-8')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(log_dir, 'debt_predict.log'), encoding='utf-8'),
    ]
)
logger = logging.getLogger(__name__)


class DebtPredictCore:
    """
    债务预测核心类，提供统一的预测接口
    """
    
    def __init__(self, reg_model_path: str = None):
        """
        初始化债务预测核心类
        
        Args:
            reg_model_path: 回归模型路径（可选，不提供则自动查找最新模型）
        """
        self.flow_manager = FlowManager()
        self.result_formatter = ResultFormatter()
        self.reg_model_path = reg_model_path
        self._initialized = False
        
    def initialize(self) -> None:
        """
        初始化核心组件
        """
        try:
            logger.info("初始化债务预测核心...")
            
            # FlowManager不需要显式初始化，它的方法会自己处理模型加载
            self._initialized = True
            
            logger.info("债务预测核心初始化完成")
            
        except Exception as e:
            logger.error(f"初始化债务预测核心失败: {e}")
            self._initialized = False
            raise
    
    def predict_from_file(self, file_path: str, encoding: str = 'utf-8') -> Dict[str, any]:
        """
        从文件进行预测
        
        Args:
            file_path: 数据文件路径
            encoding: 文件编码
            
        Returns:
            预测结果字典，包含：
            - '案件明细': 案件明细DataFrame
            - '批次汇总': 批次汇总字典
            - '回款预测表': 回款预测表DataFrame
        """
        try:
            logger.info(f"开始从文件预测: {file_path}")
            
            # 确保核心已初始化
            self._ensure_initialized()
            
            # 使用FlowManager执行完整流程
            case_details = self.flow_manager.run_full_pipeline(file_path, encoding)
            
            # 生成批次汇总
            batch_summary = self.result_formatter.generate_batch_summary(case_details)
            
            # 生成回款预测表
            forecast_table = self.result_formatter.generate_forecast_table(case_details)
            
            logger.info("文件预测完成")
            
            return {
                '案件明细': case_details,
                '批次汇总': batch_summary,
                '回款预测表': forecast_table
            }
            
        except Exception as e:
            logger.error(f"从文件预测失败: {e}")
            raise
    
    # 重构predict_from_dataframe，对齐flow_manager的预测逻辑
    def predict_from_dataframe(self, data: pd.DataFrame) -> Dict[str, any]:
        try:
            logger.info(f"📥 开始从DataFrame预测 | 样本数: {len(data)}")
            
            # 步骤1：预处理（复用补全后的data_processor）
            processed_df = self.predictor.data_processor.preprocess_data(data, include_targets=False)
            
            # 步骤2：选择特征列（对齐基准的COMMON_FEATURES）
            X_class = processed_df[COMMON_FEATURES].copy()
            logger.info(f"✅ 特征列选择完成 | 特征名称: {list(X_class.columns)}")
            
            # 步骤3：加载模型（对齐基准的单例模式）
            logger.info("📂 加载模型...")
            model_loader = ModelLoader()
            class_model, reg_model = model_loader.load_all_models()
            
            # 步骤4：分类预测（对齐基准）
            logger.info("🔍 进行分类预测...")
            y_pred_class = class_model.predict(X_class)
            y_pred_prob = class_model.predict_proba(X_class)[:, 1]
            
            # 步骤5：整合结果（对齐基准）
            result_df = data.copy()
            result_df['预测回款类别'] = y_pred_class.astype(int)
            result_df['预测回款概率'] = y_pred_prob
            result_df['预测回款金额'] = 0.0
            
            # 步骤6：回归预测（对齐基准的高概率筛选+金额约束）
            regression_mask = result_df['预测回款概率'] >= PROB_THRESHOLD
            eligible_count = regression_mask.sum()
            logger.info(f"🔍 筛选回归样本 | 满足条件（概率 ≥ {PROB_THRESHOLD}）: {eligible_count} 个")
            
            if eligible_count > 0:
                X_reg = processed_df.loc[regression_mask, COMMON_FEATURES].copy()
                X_reg['还款概率'] = result_df.loc[regression_mask, '预测回款概率']
                y_pred_amount = reg_model.predict(X_reg)
                
                # 金额约束（对齐基准）
                if '借款金额' in result_df.columns:
                    max_amounts = result_df.loc[regression_mask, '借款金额'].values
                    y_pred_amount = np.clip(y_pred_amount, 0, max_amounts)
                
                result_df.loc[regression_mask, '预测回款金额'] = y_pred_amount
            
            # 步骤7：统一小数位数（对齐基准）
            result_df['预测回款概率'] = result_df['预测回款概率'].round(4)
            result_df['预测回款金额'] = result_df['预测回款金额'].round(2)
            
            # 步骤8：生成统计摘要（对齐基准）
            total = len(result_df)
            repay_count = (result_df['预测回款类别'] == 1).sum()
            avg_prob = result_df['预测回款概率'].mean()
            avg_amount = result_df['预测回款金额'].mean()
            logger.info("📈 结果统计:")
            logger.info(f"总样本数: {total} | 预计还款样本数: {repay_count}")
            logger.info(f"平均还款概率: {avg_prob:.4f} | 平均预计还款金额: {avg_amount:.2f}")
            
            # 生成返回结果（保留原有结构，填充基准逻辑的结果）
            case_details = result_df
            batch_summary = {
                "总样本数": total,
                "预计还款样本数": repay_count,
                "预计不还款样本数": total - repay_count,
                "平均还款概率": round(avg_prob, 4),
                "平均预计还款金额": round(avg_amount, 2),
                "总预计回款金额": round(result_df['预测回款金额'].sum(), 2)
            }
            forecast_table = result_df[['预测回款类别', '预测回款概率', '预测回款金额']].copy()
            
            logger.info("🎉 DataFrame预测完成")
            return {
                '案件明细': case_details,
                '批次汇总': batch_summary,
                '回款预测表': forecast_table
            }
            
        except Exception as e:
            logger.error(f"从DataFrame预测失败 | 样本数: {len(data)} | 错误: {e}")
            raise
    
    def export_results(self, results: Dict[str, any], output_path: str, formats: List[str] = ['excel']) -> None:
        """
        导出预测结果
        
        Args:
            results: 预测结果字典
            output_path: 输出路径（不含文件扩展名）
            formats: 导出格式列表，支持['excel', 'csv']
        """
        try:
            logger.info(f"开始导出结果 | 输出路径: {output_path}, 格式: {formats}")
            
            # 更新结果格式化器的结果
            if '案件明细' in results:
                self.result_formatter.case_details = results['案件明细']
            if '批次汇总' in results:
                self.result_formatter.batch_summary = results['批次汇总']
            if '回款预测表' in results:
                self.result_formatter.forecast_table = results['回款预测表']
            
            # 导出结果
            self.result_formatter.export_results(output_path, formats)
            
            logger.info("结果导出完成")
            
        except Exception as e:
            logger.error(f"导出结果失败: {e}")
            raise
    
    def _ensure_initialized(self) -> None:
        """
        确保核心已初始化
        """
        if not self._initialized:
            self.initialize()
    
    def close(self) -> None:
        """
        清理资源
        """
        logger.info("清理债务预测核心资源...")
        # FlowManager不需要显式清理资源
        logger.info("债务预测核心资源清理完成")


# 全局核心实例
_core_instance = None


def get_core(reg_model_path: str = None) -> DebtPredictCore:
    """
    获取债务预测核心实例（单例模式）
    
    Args:
        reg_model_path: 回归模型路径（可选，不提供则自动查找最新模型）
        
    Returns:
        DebtPredictCore实例
    """
    global _core_instance
    
    if _core_instance is None:
        _core_instance = DebtPredictCore(reg_model_path)
    
    return _core_instance


# 简化的预测接口
def predict(file_path: str, encoding: str = 'utf-8', reg_model_path: str = None) -> Dict[str, any]:
    """
    简化的预测接口
    
    Args:
        file_path: 数据文件路径
        encoding: 文件编码
        reg_model_path: 回归模型路径（可选，不提供则自动查找最新模型）
        
    Returns:
        预测结果字典
    """
    core = get_core(reg_model_path)
    core.initialize()
    return core.predict_from_file(file_path, encoding)


# 简化的导出接口
def export(results: Dict[str, any], output_path: str, formats: List[str] = ['excel']) -> None:
    """
    简化的导出接口
    
    Args:
        results: 预测结果字典
        output_path: 输出路径（不含文件扩展名）
        formats: 导出格式列表，支持['excel', 'csv']
    """
    core = get_core()
    core.export_results(results, output_path, formats)


# 导出常量
__all__ = [
    'DebtPredictCore',
    'get_core',
    'predict',
    'export',
    'BASE_NUMERIC_COLS',
    'CATEGORICAL_COLS',
    'AMOUNT_COLS',
    'TARGET_CLASS_COL',
    'TARGET_REG_COL',
    'PROB_THRESHOLD',
    'RATING_THRESHOLDS',
    'COST_PARAMS',
    'BATCH_SUMMARY_RULES'
]
