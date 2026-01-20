# -*- coding: utf-8 -*-
"""
双模型（分类/回归）测试模块
测试model_loader和predictor模块的功能
"""

import unittest
import os
import sys
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
import warnings

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.model_loader import ModelLoader
from core.predictor import Predictor
from core.constants import COMMON_FEATURES


class TestDoubleModel(unittest.TestCase):
    """测试双模型加载和预测功能"""
    
    def setUp(self):
        """设置测试环境"""
        self.model_loader = ModelLoader()
        self.predictor = Predictor()
        
    def test_singleton_behavior(self):
        """测试ModelLoader的单例模式是否生效"""
        # 创建两个ModelLoader实例
        loader1 = ModelLoader()
        loader2 = ModelLoader()
        
        # 验证两个实例是同一个对象
        self.assertIs(loader1, loader2)
        
        # 修改一个实例的属性，验证另一个实例也受影响
        loader1.class_model_path = "./test_model.pkl"
        self.assertEqual(loader2.class_model_path, "./test_model.pkl")
    
    @patch('joblib.load')
    @patch('os.path.exists', return_value=True)
    def test_model_loading_success(self, mock_exists, mock_joblib_load):
        """测试模型文件存在时能否正常加载"""
        # 模拟模型加载
        mock_model = MagicMock()
        mock_joblib_load.return_value = mock_model
        
        # 加载模型
        self.model_loader.load_classification_model()
        
        # 验证模型加载成功
        self.assertTrue(self.model_loader.is_class_model_loaded)
        self.assertIsNotNone(self.model_loader.class_model)
        
        # 验证joblib.load被调用
        mock_joblib_load.assert_called_once()
    
    @patch('os.path.exists', return_value=False)
    def test_model_file_missing(self, mock_exists):
        """测试模型文件缺失时的错误提示"""
        # 验证加载模型会引发FileNotFoundError
        with self.assertRaises(FileNotFoundError) as context:
            self.model_loader.load_classification_model()
        
        # 验证错误消息包含模型路径
        self.assertIn(self.model_loader.class_model_path, str(context.exception))
    
    # 这行确实被装饰器使用，用来模拟 joblib.load 抛出异常，确保测试能验证模型文件损坏时的错误处理逻辑
    @patch('joblib.load', side_effect=Exception("损坏的模型文件"))
    @patch('os.path.exists', return_value=True)
    def test_model_file_corrupted(self, mock_exists, mock_joblib_load):
        """测试模型文件损坏时的错误处理"""
        # 验证加载损坏模型会引发异常
        with self.assertRaises(Exception) as context:
            self.model_loader.load_classification_model()
        
        # 验证错误消息包含相关信息
        self.assertIn("损坏的模型文件", str(context.exception))
    
    @patch('xgboost.__version__', '1.0.0')
    @patch('joblib.load')
    @patch('os.path.exists', return_value=True)
    def test_xgboost_version_warning(self, mock_exists, mock_joblib_load):
        """测试xgboost版本不兼容时的警告"""
        # 模拟模型加载
        mock_model = MagicMock()
        mock_joblib_load.return_value = mock_model
        
        # 模拟模型的_xgb_version属性
        mock_model._xgb_version = '2.0.0'
        
        # 捕获警告
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self.model_loader.load_classification_model()
            
            # 验证是否产生警告
            if hasattr(self.model_loader, '_check_xgb_version'):
                self.assertGreater(len(w), 0)
                self.assertIn("xgboost版本", str(w[0].message))
    
    @patch.object(ModelLoader, 'load_classification_model')
    @patch.object(ModelLoader, 'load_regression_model')
    def test_load_all_models(self, mock_load_reg, mock_load_class):
        """测试同时加载所有模型"""
        # 模拟模型
        mock_class_model = MagicMock()
        mock_reg_model = MagicMock()
        
        # 设置模拟返回值
        mock_load_class.return_value = None
        mock_load_reg.return_value = None
        self.model_loader.class_model = mock_class_model
        self.model_loader.reg_model = mock_reg_model
        
        # 调用加载所有模型的方法
        class_model, reg_model = self.model_loader.load_all_models()
        
        # 验证两个模型都被加载
        mock_load_class.assert_called_once()
        mock_load_reg.assert_called_once()
        self.assertIs(class_model, mock_class_model)
        self.assertIs(reg_model, mock_reg_model)


class TestPredictor(unittest.TestCase):
    """测试预测器功能"""
    
    def setUp(self):
        """设置测试环境"""
        self.predictor = Predictor()
        
        # 创建测试用的特征数据
        self.valid_features = pd.DataFrame({
            '年龄': [30, 40, 50],
            '逾期天数': [10, 20, 30],
            '性别': [0, 1, 0],
            '平台规模_数字': [1, 2, 1],
            '诉讼总额': [1000, 2000, 3000],
            'APP待还金额': [500, 1500, 2500],
            '最低还款额': [100, 300, 500],
            '借款金额': [2000, 4000, 6000],
            '委案金额': [1500, 3000, 4500],
            '利息': [50, 100, 150]
        })
    
    def test_predictor_load_models(self):
        """测试预测器能否正确加载模型"""
        # 导入model_loader实例
        from core.model_loader import model_loader
        
        # 设置模型未加载的标志
        model_loader._class_model_loaded = False
        model_loader._reg_model_loaded = False
        
        # 创建模拟方法
        original_load_class = model_loader.load_classification_model
        original_load_reg = model_loader.load_regression_model
        
        # 模拟方法调用
        load_class_called = False
        load_reg_called = False
        
        def mock_load_class():
            nonlocal load_class_called
            load_class_called = True
            model_loader._class_model_loaded = True
            model_loader.class_model = MagicMock()
            
        def mock_load_reg(path=None):
            nonlocal load_reg_called
            load_reg_called = True
            model_loader._reg_model_loaded = True
            model_loader.reg_model = MagicMock()
        
        # 替换方法
        model_loader.load_classification_model = mock_load_class
        model_loader.load_regression_model = mock_load_reg
        
        # 加载模型
        self.predictor.load_models()
        
        # 验证模型加载方法被调用
        self.assertTrue(load_class_called)
        self.assertTrue(load_reg_called)
        
        # 恢复原始方法
        model_loader.load_classification_model = original_load_class
        model_loader.load_regression_model = original_load_reg
    
    @patch.object(Predictor, 'predict_classification')
    @patch.object(Predictor, 'predict_regression')
    def test_batch_predict(self, mock_predict_reg, mock_predict_class):
        """测试批量预测功能"""
        # 模拟分类模型预测结果
        mock_predict_class.return_value = (np.array([1, 0, 1]), np.array([0.8, 0.3, 0.9]))
        
        # 模拟回归模型预测结果
        mock_predict_reg.return_value = np.array([1000, 2000])
        
        # 执行批量预测
        results = self.predictor.batch_predict(self.valid_features)
        
        # 验证预测结果
        self.assertIn('预测回款类别', results.columns)
        self.assertIn('预测回款概率', results.columns)
        self.assertIn('预测回款金额', results.columns)
        self.assertIn('评级', results.columns)
        
        # 验证结果数量与输入一致
        self.assertEqual(len(results), len(self.valid_features))
    
    def test_feature_dimension_mismatch(self):
        """测试特征维度错误时的异常处理"""
        # 创建缺少特征的DataFrame
        invalid_features = self.valid_features.drop(['年龄', '逾期天数'], axis=1)
        
        # 模拟模型
        mock_class_model = MagicMock()
        mock_class_model.predict.side_effect = ValueError("特征维度不匹配")
        
        # 导入model_loader实例并设置必要的属性
        from core.model_loader import model_loader
        
        # 直接修改底层实例变量，因为is_class_model_loaded是一个属性
        model_loader._class_model_loaded = True
        model_loader.class_model = mock_class_model
        
        # 执行测试
        with self.assertRaises(Exception):
            self.predictor.batch_predict(invalid_features)
        
        # 恢复原始状态
        model_loader._class_model_loaded = False
        model_loader.class_model = None
    
    @patch.object(Predictor, 'predict_classification')
    def test_prediction_output_format(self, mock_predict_class):
        """测试预测输出的格式是否正确"""
        # 模拟分类模型预测结果
        mock_predict_class.return_value = (np.array([1, 0, 1]), np.array([0.8, 0.3, 0.9]))
        
        # 模拟回归模型预测结果（仅返回有效样本的预测值）
        with patch.object(self.predictor, 'predict_regression', return_value=np.array([1000, 2000])):
            results = self.predictor.batch_predict(self.valid_features)
            
            # 验证预测回款概率范围在0-1之间
            self.assertTrue((results['预测回款概率'] >= 0).all())
            self.assertTrue((results['预测回款概率'] <= 1).all())
            
            # 验证预测回款金额非负
            self.assertTrue((results['预测回款金额'] >= 0).all())
            
            # 验证评级在预期范围内
            expected_ratings = ['A', 'B', 'C', 'D', 'E']
            self.assertTrue(all(rating in expected_ratings for rating in results['评级']))


if __name__ == '__main__':
    unittest.main()
