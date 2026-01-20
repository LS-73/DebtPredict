# -*- coding: utf-8 -*-
"""
数据处理模块测试
测试data_processor模块的功能
"""

import unittest
import os
import sys
import pandas as pd
import numpy as np
import logging
from unittest.mock import patch, MagicMock

# 配置日志
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.data_processor import DataProcessor
from core.constants import COMMON_FEATURES, BASE_NUMERIC_COLS, CATEGORICAL_COLS, AMOUNT_COLS


class TestDataProcessor(unittest.TestCase):
    """测试数据处理模块的功能"""
    
    def setUp(self):
        """设置测试环境"""
        self.data_processor = DataProcessor()
        
        # 创建测试用的有效数据
        self.valid_data = pd.DataFrame({
            '年龄': [20, 40, 50, 25],
            '逾期天数': [10, 20, 30, 5],
            '性别': [0, 1, 0, 1],
            '借款平台': ['360借条', '你我贷', '好分期', '哈啰'],
            '案件批次': ['360云栖', '你我贷共债', '好分期app', '哈啰贷'],
            '诉讼总额': [1000, 2000, 3000, 500],
            'APP待还金额': [500, 1500, 2500, 200],
            '最低还款额': [100, 300, 500, 50],
            '借款金额': [2000, 4000, 6000, 1000],
            '委案金额': [1500, 3000, 4500, 800],
            '利息': [50, 100, 150, 25]
        })
    
    def test_load_excel_data(self):
        """测试加载Excel文件功能"""
        # 创建一个临时Excel文件进行测试
        temp_file = './temp_test_data.xlsx'
        self.valid_data.to_excel(temp_file, index=False)
        
        try:
            # 测试加载Excel文件
            loaded_data = self.data_processor.load_data(temp_file)
            
            # 验证加载的数据与原始数据一致
            pd.testing.assert_frame_equal(loaded_data, self.valid_data)
        finally:
            # 清理临时文件
            if os.path.exists(temp_file):
                os.remove(temp_file)
    
    def test_load_csv_data(self):
        """测试加载CSV文件功能"""
        # 创建一个临时CSV文件进行测试
        temp_file = './temp_test_data.csv'
        self.valid_data.to_csv(temp_file, index=False, encoding='utf-8')
        
        try:
            # 测试加载CSV文件
            loaded_data = self.data_processor.load_data(temp_file)
            
            # 验证加载的数据与原始数据一致
            pd.testing.assert_frame_equal(loaded_data, self.valid_data)
        finally:
            # 清理临时文件
            if os.path.exists(temp_file):
                os.remove(temp_file)
    
    def test_validate_valid_data(self):
        """测试验证有效数据"""
        is_valid, errors = self.data_processor.validate_data(self.valid_data)
        
        # 验证数据有效
        self.assertTrue(is_valid)
        self.assertEqual(len(errors), 0)
    
    def test_validate_missing_columns(self):
        """测试验证缺少必要字段的数据"""
        # 创建缺少字段的数据
        missing_data = self.valid_data.drop(['年龄', '逾期天数'], axis=1)
        
        is_valid, errors = self.data_processor.validate_data(missing_data)
        
        # 验证数据无效
        self.assertFalse(is_valid)
        self.assertGreater(len(errors), 0)
        self.assertIn('缺少必要字段', errors[0])
    
    def test_validate_wrong_data_types(self):
        """测试验证数据类型错误的数据"""
        # 创建数据类型错误的数据
        wrong_type_data = self.valid_data.copy()
        wrong_type_data['年龄'] = ['30', '40', '50', '25']  # 将数值类型改为字符串
        
        is_valid, errors = self.data_processor.validate_data(wrong_type_data)
        
        # 验证数据无效
        self.assertFalse(is_valid)
        self.assertGreater(len(errors), 0)
        self.assertIn('字段 年龄 应为数值类型', errors[0])
    
    def test_validate_empty_data(self):
        """测试验证空数据文件"""
        # 创建空数据
        empty_data = pd.DataFrame()
        
        is_valid, errors = self.data_processor.validate_data(empty_data)
        
        # 验证数据无效
        self.assertFalse(is_valid)
        self.assertGreater(len(errors), 0)
        self.assertIn('数据文件为空', errors[0])
    
    def test_preprocess_data(self):
        """测试数据预处理功能"""
        # 预处理数据
        processed_data = self.data_processor.preprocess_data(self.valid_data, include_targets=False)
        
        # 验证预处理后的数据包含所有必要特征
        expected_features = BASE_NUMERIC_COLS + CATEGORICAL_COLS + AMOUNT_COLS
        expected_features.remove('平台规模_数字')  # 平台规模_数字是生成的，不是原始输入
        
        for feature in expected_features:
            if feature != '平台规模_数字':
                self.assertIn(feature, processed_data.columns)
        
        # 验证生成了平台规模相关列
        self.assertIn('平台规模', processed_data.columns)
        self.assertIn('平台规模_数字', processed_data.columns)
        
        # 验证预处理后的数据没有缺失值
        self.assertEqual(processed_data.isnull().sum().sum(), 0)
    
    def test_prepare_inference_data(self):
        """测试准备推理数据功能"""
        # 预处理数据
        processed_data = self.data_processor.preprocess_data(self.valid_data, include_targets=False)
        
        # 准备推理数据
        inference_data = self.data_processor.prepare_inference_data(processed_data)
        
        # 验证推理数据包含所有共同特征
        for feature in COMMON_FEATURES:
            self.assertIn(feature, inference_data.columns)
        
        # 验证特征维度与模型输入维度匹配
        self.assertEqual(len(inference_data.columns), len(COMMON_FEATURES))
    
    def test_feature_dimension_matching(self):
        """测试预处理后的特征维度与模型输入维度匹配"""
        # 预处理数据
        processed_data = self.data_processor.preprocess_data(self.valid_data, include_targets=False)
        
        # 准备推理数据
        inference_data = self.data_processor.prepare_inference_data(processed_data)
        
        # 验证特征数量与模型期望的特征数量一致
        self.assertEqual(len(inference_data.columns), len(COMMON_FEATURES))
        
        # 验证特征名称与模型期望的特征名称一致
        self.assertEqual(set(inference_data.columns), set(COMMON_FEATURES))
    
    def test_platform_scale_generation(self):
        """测试平台规模生成功能"""
        # 预处理数据
        processed_data = self.data_processor.preprocess_data(self.valid_data, include_targets=False)
        
        # 验证平台规模和平台规模_数字列被生成
        self.assertIn('平台规模', processed_data.columns)
        self.assertIn('平台规模_数字', processed_data.columns)
        
        # 验证平台规模值符合预期
        self.assertEqual(processed_data['平台规模'].unique().tolist(), ['知名大平台'])
        self.assertEqual(processed_data['平台规模_数字'].unique().tolist(), [1])
    
    def test_load_and_preprocess(self):
        """测试一站式数据加载和预处理功能"""
        # 创建一个临时Excel文件进行测试
        temp_file = './temp_test_data.xlsx'
        self.valid_data.to_excel(temp_file, index=False)
        
        try:
            # 测试加载和预处理数据
            processed_data = self.data_processor.load_and_preprocess(temp_file, include_targets=False)
            
            # 验证预处理后的数据包含所有必要特征
            for feature in BASE_NUMERIC_COLS + CATEGORICAL_COLS + AMOUNT_COLS:
                if feature != '平台规模_数字':  # 平台规模_数字是生成的
                    self.assertIn(feature, processed_data.columns)
            
            # 验证生成了平台规模相关列
            self.assertIn('平台规模', processed_data.columns)
            self.assertIn('平台规模_数字', processed_data.columns)
            
            # 验证预处理后的数据没有缺失值
            self.assertEqual(processed_data.isnull().sum().sum(), 0)
        finally:
            # 清理临时文件
            if os.path.exists(temp_file):
                os.remove(temp_file)
    
    def test_invalid_file_format(self):
        """测试加载不支持的文件格式"""
        # 创建一个临时不支持的格式文件
        temp_file = './temp_test_data.txt'
        with open(temp_file, 'w') as f:
            f.write('This is a test file with unsupported format.')
        
        try:
            # 测试加载不支持的文件格式
            with self.assertRaises(ValueError):
                self.data_processor.load_data(temp_file)
        finally:
            # 清理临时文件
            if os.path.exists(temp_file):
                os.remove(temp_file)
    
    def test_yanan_real_dataset(self):
        """测试真实的延安数据集处理流程"""
        # 定义延安数据集的路径
        yanan_dataset_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '延安20221117宜信30.csv')
        
        # 确保文件存在
        self.assertTrue(os.path.exists(yanan_dataset_path), f"延安数据集文件不存在: {yanan_dataset_path}")
        
        try:
            # 测试加载真实数据集
            logger.info("测试加载延安真实数据集")
            raw_data = self.data_processor.load_data(yanan_dataset_path)
            self.assertGreater(len(raw_data), 0, "加载的延安数据集为空")
            logger.info(f"延安数据集加载成功 | 行数: {len(raw_data)}, 列数: {len(raw_data.columns)}")
            
            # 测试验证真实数据集
            logger.info("测试验证延安真实数据集")
            is_valid, errors = self.data_processor.validate_data(raw_data)
            logger.info(f"延安数据集验证结果: {'有效' if is_valid else '无效'}, 错误: {errors}")
            
            # 即使有警告，也继续测试预处理功能
            # 测试预处理真实数据集
            logger.info("测试预处理延安真实数据集")
            processed_data = self.data_processor.preprocess_data(raw_data, include_targets=False)
            self.assertGreater(len(processed_data), 0, "预处理后的延安数据集为空")
            
            # 验证生成了必要的特征列
            self.assertIn('平台规模', processed_data.columns, "预处理后缺少平台规模列")
            self.assertIn('平台规模_数字', processed_data.columns, "预处理后缺少平台规模_数字列")
            
            # 测试准备推理数据
            logger.info("测试准备延安真实数据集的推理数据")
            inference_data = self.data_processor.prepare_inference_data(processed_data)
            self.assertGreater(len(inference_data), 0, "推理数据为空")
            
            # 验证推理数据包含所有共同特征
            for feature in COMMON_FEATURES:
                self.assertIn(feature, inference_data.columns, f"推理数据缺少特征: {feature}")
            
            logger.info("延安真实数据集处理测试完成")
            
        except Exception as e:
            logger.error(f"处理延安数据集时出错: {e}")
            raise


if __name__ == '__main__':
    unittest.main()
