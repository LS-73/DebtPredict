# -*- coding: utf-8 -*-
"""
数据处理模块
实现要素表解析、格式校验、特征预处理（与模型训练逻辑1:1对齐）
"""

import pandas as pd
import numpy as np
import logging
import re
from typing import Dict, List, Optional, Tuple

# 导入业务常量
from .constants import (
    BASE_NUMERIC_COLS, CATEGORICAL_COLS, AMOUNT_COLS,
    TARGET_CLASS_COL, TARGET_REG_COL, ALL_RAW_FEATURES,
    PLATFORM_MAP, PLATFORM_SCALE_MAP
)

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DataProcessor:
    """数据处理器，实现数据加载、解析、校验和预处理"""
    
    def __init__(self):
        self.processed_data = None
        self.features = None
        self.targets = None
        self.GENDER_MAP = {'男': 1, '女': 0}
        
    def load_data(self, file_path: str, encoding: str = 'utf-8') -> pd.DataFrame:
        """
        加载数据文件
        
        Args:
            file_path: 数据文件路径
            encoding: 文件编码
            
        Returns:
            加载的原始数据DataFrame
        """
        try:
            logger.info(f"开始加载数据文件: {file_path}")
            
            # 支持不同文件格式
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path, encoding=encoding)
            elif file_path.endswith('.xlsx') or file_path.endswith('.xls'):
                df = pd.read_excel(file_path)
            else:
                raise ValueError(f"不支持的文件格式: {file_path}")
            
            logger.info(f"数据加载完成 | 行数: {len(df)}, 列数: {len(df.columns)}")
            logger.info(f"数据列: {list(df.columns)}")
            
            return df
            
        except Exception as e:
            logger.error(f"加载数据失败: {e}")
            raise
    
    def validate_data(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        验证数据格式和完整性
        
        Args:
            df: 原始数据DataFrame
            
        Returns:
            (验证是否通过, 错误信息列表)
        """
        errors = []
        
        # 首先检查数据是否为空
        if len(df) == 0:
            errors.append("数据文件为空")
            return False, errors
        
        # 检查必要字段是否存在（平台规模_数字是生成的，不是原始数据中必须存在的）
        required_cols = BASE_NUMERIC_COLS + [col for col in CATEGORICAL_COLS if col != '平台规模_数字'] + AMOUNT_COLS
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            errors.append(f"缺少必要字段: {missing_cols}")
        
        # 检查数据类型
        for col in BASE_NUMERIC_COLS + AMOUNT_COLS:
            if col in df.columns:
                # 检查数值列是否包含非数值值
                if not pd.api.types.is_numeric_dtype(df[col]):
                    errors.append(f"字段 {col} 应为数值类型")
        
        for col in CATEGORICAL_COLS:
            if col in df.columns:
                # 检查分类列是否包含有效值
                if col == '性别':
                    # 支持0/1数字和'男'/'女'中文
                    valid_gender_values = [0, 1, '0', '1', '男', '女']
                    if df[col].dropna().apply(lambda x: x not in valid_gender_values).any():
                        errors.append(f"字段 {col} 应包含有效值 [0, 1, '男', '女']")
        
        # 检查缺失值情况
        missing_info = df.isnull().sum()
        high_missing_cols = missing_info[missing_info / len(df) > 0.5].index.tolist()
        if high_missing_cols:
            errors.append(f"以下字段缺失值超过50%: {high_missing_cols}")
        
        is_valid = len(errors) == 0
        
        if is_valid:
            logger.info("数据验证通过")
        else:
            logger.error(f"数据验证失败: {errors}")
        
        return is_valid, errors
    
    def _generate_platform_scale(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        生成平台规模和平台规模_数字列
        
        Args:
            df: 原始数据DataFrame
            
        Returns:
            添加了平台规模相关列的DataFrame
        """
        def get_platform_size(row):
            # 先从借款平台列获取
            if '借款平台' in row and pd.notna(row['借款平台']):
                borrow_platform = str(row['借款平台']).strip()
                if borrow_platform in PLATFORM_MAP:
                    return PLATFORM_MAP[borrow_platform]
            
            # 再从案件批次列获取
            if '案件批次' in row and pd.notna(row['案件批次']):
                case_batch = str(row['案件批次']).strip()
                cb_clean = re.sub(r'[\-_\(\)【】\s]+|云诉|共债|批次|分公司|客服|工单|非借款|号文', '', case_batch)
                for plat_name in sorted(PLATFORM_MAP.keys(), key=len, reverse=True):
                    if plat_name in cb_clean:
                        return PLATFORM_MAP[plat_name]
            
            return None
        
        df['平台规模'] = df.apply(get_platform_size, axis=1)
        df['平台规模_数字'] = df['平台规模'].map(PLATFORM_SCALE_MAP).fillna(0).astype(int)

        # ========== 新增：对齐测试脚本的category类型转换 ==========
        categorical_cols = ['性别', '平台规模_数字']
        for col in categorical_cols:
            if col in df.columns:
                df[col] = df[col].astype('category')
        
        return df

        # 补充立案状态清洗方法（对齐flow_manager）
    def _clean_and_encode_case_status(self, status: str) -> str:
        if pd.isna(status):
            return "未知"
        status_clean = str(status).strip()
        status_map = {
            "已立案": "立案",
            "未立案": "未立案",
            "立案中": "立案中",
            "撤销": "撤销"
        }
        return status_map.get(status_clean, "未知")

    # 补全汇总金额计算逻辑（对齐flow_manager）
    def _calculate_total_amount(self, df: pd.DataFrame) -> pd.DataFrame:
        if all(col in df.columns for col in ['借款金额', '最低还款额', '委案金额', '诉讼总额']):
            df['汇总金额'] = (
                df['借款金额']
                .fillna(df['最低还款额'])
                .fillna(df['委案金额'])
                .fillna(df['诉讼总额'])
            )
        return df

    # 简化分类列转换（对齐flow_manager）
    def _convert_categorical_cols(self, df: pd.DataFrame) -> pd.DataFrame:
        categorical_cols = ['性别', '平台规模_数字']
        for col in categorical_cols:
            if col in df.columns:
                df[col] = df[col].astype('category')
        return df

    # 重构preprocess_data（补全所有基准步骤）
    def preprocess_data(self, df: pd.DataFrame, include_targets: bool = True) -> pd.DataFrame:
        try:
            logger.info("🔧 开始完整数据清洗流程...")
            processed_df = df.copy()
            
            # 1. 清洗数值列（对齐基准）
            logger.info("   清洗数值列...")
            numeric_cols = ['年龄', '委案金额', '利息', '诉讼总额', '最低还款额', '借款金额', 'APP待还金额']
            for col in numeric_cols:
                if col in processed_df.columns:
                    processed_df[col] = (
                        processed_df[col]
                        .astype(str)
                        .str.replace(r'[^\d.-]', '', regex=True)
                        .replace('', np.nan)
                    )
                    processed_df[col] = pd.to_numeric(processed_df[col], errors='coerce')
            
            # 2. 清洗性别列（对齐基准）
            logger.info("   清洗性别列...")
            if '性别' in processed_df.columns:
                processed_df['性别'] = processed_df['性别'].map(self.GENDER_MAP)
            
            # 3. 新增：清洗立案状态（补全基准逻辑）
            logger.info("   清洗立案状态列...")
            if '立案状态' in processed_df.columns:
                processed_df['立案状态'] = processed_df['立案状态'].apply(self._clean_and_encode_case_status)
            
            # 4. 清洗平台规模（对齐基准的_clean_platform_scale）
            logger.info("   清洗平台规模列...")
            processed_df = self._generate_platform_scale(processed_df)
            
            # 5. 新增：计算汇总金额（补全基准逻辑）
            logger.info("   计算汇总金额...")
            processed_df = self._calculate_total_amount(processed_df)
            
            # 6. 简化分类列转换（对齐基准）
            logger.info("   转换分类列类型...")
            processed_df = self._convert_categorical_cols(processed_df)
            
            logger.info(f"✅ 数据清洗完成 | 特征数量: {len(processed_df.columns)}")
            return processed_df
        except Exception as e:
            logger.error(f"数据预处理失败: {e}")
            raise
    
    def load_and_preprocess(self, file_path: str, encoding: str = 'utf-8', include_targets: bool = True) -> pd.DataFrame:
        """
        加载并预处理数据（一站式方法）
        
        Args:
            file_path: 数据文件路径
            encoding: 文件编码
            include_targets: 是否包含目标列
            
        Returns:
            预处理后的数据DataFrame
        """
        try:
            # 加载数据
            raw_df = self.load_data(file_path, encoding)
            
            # 验证数据
            is_valid, errors = self.validate_data(raw_df)
            if not is_valid:
                # 非严重错误，记录警告但继续处理
                logger.warning(f"数据存在警告: {errors}")
            
            # 预处理数据
            processed_df = self.preprocess_data(raw_df, include_targets)
            
            self.processed_data = processed_df
            
            # 分离特征和目标
            if include_targets:
                feature_cols = [col for col in processed_df.columns 
                               if col not in [TARGET_CLASS_COL, TARGET_REG_COL]]
                self.features = processed_df[feature_cols]
                self.targets = processed_df[[TARGET_CLASS_COL, TARGET_REG_COL]]
            else:
                self.features = processed_df
                self.targets = None
            
            return processed_df
            
        except Exception as e:
            logger.error(f"数据加载和预处理失败: {e}")
            raise
    
    def prepare_inference_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        准备推理数据（用于模型预测）
        
        Args:
            df: 预处理后的数据DataFrame
            
        Returns:
            推理数据DataFrame
        """
        try:
            # 导入COMMON_FEATURES
            from .constants import COMMON_FEATURES
            
            # 提取特征列
            feature_cols = [col for col in COMMON_FEATURES if col in df.columns]
            
            inference_data = df[feature_cols].copy()
            logger.info(f"推理数据准备完成 | 特征列: {feature_cols}")
            
            return inference_data
            
        except Exception as e:
            logger.error(f"准备推理数据失败: {e}")
            raise

