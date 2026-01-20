# -*- coding: utf-8 -*-
"""
核心模块集成测试
测试统一入口函数的全流程功能
"""

import unittest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
from core import DebtPredictCore, predict, export
from core.model_loader import model_loader
from core.constants import PROB_THRESHOLD


class TestCoreIntegration(unittest.TestCase):
    """核心模块集成测试"""
    
    def setUp(self):
        """设置测试环境"""
        # 加载实际的CSV测试数据
        csv_path = '/Users/ls/Projects/DebtPredict/tests/延安20221117宜信30.csv'
        self.test_data = pd.read_csv(csv_path)
        
        # 重命名列以匹配预测器期望的格式
        self.test_data = self.test_data.rename(columns={
            '姓名': '客户姓名',
            '合同号': '案件ID',  # 使用合同号作为案件ID
            '诉讼总额': '诉讼总额',
            'APP待还金额': 'APP待还金额',
            '最低还款额': '最低还款额',
            '借款金额': '借款金额',
            '委案金额': '委案金额',
            '利息': '利息'
        })
        
        # 添加平台规模_数字列（如果不存在）
        if '平台规模_数字' not in self.test_data.columns:
            self.test_data['平台规模_数字'] = 1  # 默认值
        
        # 创建模拟的预测结果
        # 先创建足够长的列表，然后切片到所需长度
        prob_pattern = [0.85, 0.75, 0.55, 0.65, 0.45]
        amount_pattern = [8500, 15000, 0, 26000, 0]
        rating_pattern = ['A', 'B', 'D', 'C', 'E']
        
        # 重复模式直到足够长
        required_length = len(self.test_data)
        prob_list = (prob_pattern * (required_length // len(prob_pattern) + 1))[:required_length]
        amount_list = (amount_pattern * (required_length // len(amount_pattern) + 1))[:required_length]
        rating_list = (rating_pattern * (required_length // len(rating_pattern) + 1))[:required_length]
        
        self.mock_prediction_results = pd.DataFrame({
            '预测回款类别': [1] * required_length,
            '预测回款概率': prob_list,
            '预测回款金额': amount_list,
            '评级': rating_list
        })
    
    def _mock_model_loader(self):
        """模拟模型加载器"""
        # 获取测试数据长度
        data_length = len(self.test_data)
        
        # 模拟分类模型 - 返回与测试数据长度一致的结果
        mock_class_model = MagicMock()
        
        # 创建重复模式的预测结果，确保长度与测试数据一致
        base_predictions = np.array([1, 1, 0, 1, 0])
        predictions = np.tile(base_predictions, data_length // len(base_predictions) + 1)[:data_length]
        mock_class_model.predict.return_value = predictions
        
        # 创建重复模式的概率结果，确保长度与测试数据一致
        base_probabilities = np.array([
            [0.15, 0.85],
            [0.25, 0.75],
            [0.45, 0.55],
            [0.35, 0.65],
            [0.55, 0.45]
        ])
        probabilities = np.tile(base_probabilities, (data_length // len(base_probabilities) + 1, 1))[:data_length]
        mock_class_model.predict_proba.return_value = probabilities
        
        # 模拟回归模型 - 返回与测试数据长度一致的结果
        mock_reg_model = MagicMock()
        base_reg_predictions = np.array([8500, 15000, 0, 26000, 0])
        reg_predictions = np.tile(base_reg_predictions, data_length // len(base_reg_predictions) + 1)[:data_length]
        mock_reg_model.predict.return_value = reg_predictions
        
        # 设置模型加载器状态
        model_loader._class_model_loaded = True
        model_loader._reg_model_loaded = True
        model_loader.class_model = mock_class_model
        model_loader.reg_model = mock_reg_model
    
    def test_core_initialize(self):
        """测试核心模块初始化"""
        with patch.object(model_loader, 'load_classification_model') as mock_load_class, patch.object(model_loader, 'load_regression_model') as mock_load_reg:
            
            # 模拟模型已加载
            model_loader._class_model_loaded = True
            model_loader._reg_model_loaded = True
            
            # 创建核心实例并初始化
            core = DebtPredictCore()
            core.initialize()
            
            # 验证模型加载方法未被调用（因为模型已加载）
            mock_load_class.assert_not_called()
            mock_load_reg.assert_not_called()
    
    def test_predict_from_dataframe(self):
        """测试从DataFrame进行预测的完整流程"""
        self._mock_model_loader()
        
        # 创建核心实例
        core = DebtPredictCore()
        
        # 模拟预处理和推理准备
        with patch.object(core.predictor.data_processor, 'preprocess_data') as mock_preprocess, patch.object(core.predictor.data_processor, 'prepare_inference_data') as mock_prepare_inference, patch.object(core.predictor, 'batch_predict') as mock_batch_predict:
            
            # 设置模拟返回值
            mock_preprocess.return_value = self.test_data
            mock_prepare_inference.return_value = self.test_data
            mock_batch_predict.return_value = self.mock_prediction_results
            
            # 执行预测
            results = core.predict_from_dataframe(self.test_data)
            
            # 验证结果
            self.assertIsNotNone(results)
            self.assertIn('案件明细', results)
            self.assertIn('批次汇总', results)
            self.assertIn('回款预测表', results)
            
            # 验证各结果不为空
            self.assertIsNotNone(results['案件明细'])
            self.assertIsNotNone(results['批次汇总'])
            self.assertIsNotNone(results['回款预测表'])
            
            # 验证预测记录数
            self.assertEqual(len(results['案件明细']), len(self.test_data))
    
    def test_predict_from_file(self):
        """测试从文件进行预测的完整流程"""
        self._mock_model_loader()
        
        # 创建核心实例
        core = DebtPredictCore()
        
        # 模拟预测文件加载和处理
        with patch.object(core.predictor, 'predict_from_file') as mock_predict_from_file:
            
            # 合并测试数据和预测结果作为返回值
            mock_prediction_data = pd.concat([self.test_data, self.mock_prediction_results], axis=1)
            mock_predict_from_file.return_value = mock_prediction_data
            
            # 执行预测
            results = core.predict_from_file('/tmp/test_data.xlsx')
            
            # 验证结果
            self.assertIsNotNone(results)
            self.assertIn('案件明细', results)
            self.assertIn('批次汇总', results)
            self.assertIn('回款预测表', results)
            
            # 验证预测记录数
            self.assertEqual(len(results['案件明细']), len(self.test_data))
    
    def test_export_results(self):
        """测试导出结果功能"""
        # 创建核心实例和测试结果
        core = DebtPredictCore()
        
        # 模拟预测结果
        mock_results = {
            '案件明细': pd.concat([self.test_data, self.mock_prediction_results], axis=1),
            '批次汇总': {'测试汇总': '数据'},
            '回款预测表': pd.DataFrame()
        }
        
        # 模拟导出方法
        with patch.object(core.result_formatter, 'export_results') as mock_export:
            # 执行导出
            core.export_results(mock_results, '/tmp/test_output', formats=['excel'])
            
            # 验证导出调用
            mock_export.assert_called_once_with('/tmp/test_output', ['excel'])
    
    def test_predict_simplified_interface(self):
        """测试简化的预测接口"""
        # 模拟模型加载和预测
        with patch('core.get_core') as mock_get_core:
            # 创建模拟核心实例
            mock_core = MagicMock()
            mock_core.predict_from_file.return_value = {'测试结果': '数据'}
            mock_get_core.return_value = mock_core
            
            # 执行简化预测接口
            results = predict('/tmp/test_data.xlsx')
            
            # 验证调用
            mock_get_core.assert_called_once()
            mock_core.initialize.assert_called_once()
            mock_core.predict_from_file.assert_called_once_with('/tmp/test_data.xlsx', 'utf-8')
            self.assertEqual(results, {'测试结果': '数据'})
    
    def test_export_simplified_interface(self):
        """测试简化的导出接口"""
        # 模拟核心实例和导出方法
        with patch('core.get_core') as mock_get_core:
            # 创建模拟核心实例
            mock_core = MagicMock()
            mock_get_core.return_value = mock_core
            
            # 执行简化导出接口
            export({'测试结果': '数据'}, '/tmp/test_output')
            
            # 验证调用
            mock_get_core.assert_called_once()
            mock_core.export_results.assert_called_once_with({'测试结果': '数据'}, '/tmp/test_output', ['excel'])
    
    def test_error_handling_initialization(self):
        """测试初始化过程中的错误处理"""
        # 模拟模型加载失败
        with patch.object(model_loader, 'load_classification_model') as mock_load_class:
            mock_load_class.side_effect = Exception("模型加载失败")
            
            # 确保模型未加载状态
            model_loader._class_model_loaded = False
            model_loader._reg_model_loaded = False
            
            # 创建核心实例并尝试初始化
            core = DebtPredictCore()
            
            # 验证初始化失败并抛出异常
            with self.assertRaises(Exception):
                core.initialize()
    
    def test_error_handling_predict_from_file(self):
        """测试从文件预测过程中的错误处理"""
        # 创建核心实例
        core = DebtPredictCore()
        
        # 模拟文件预测失败
        with patch.object(core.predictor, 'predict_from_file') as mock_predict_from_file:
            mock_predict_from_file.side_effect = Exception("文件预测失败")
            
            # 模拟已初始化
            model_loader._class_model_loaded = True
            model_loader._reg_model_loaded = True
            
            # 验证预测失败并抛出异常
            with self.assertRaises(Exception):
                core.predict_from_file('/tmp/nonexistent_file.xlsx')
    
    def test_error_handling_predict_from_dataframe(self):
        """测试从DataFrame预测过程中的错误处理"""
        # 创建核心实例
        core = DebtPredictCore()
        
        # 模拟预处理失败
        with patch.object(core.predictor.data_processor, 'preprocess_data') as mock_preprocess:
            mock_preprocess.side_effect = Exception("数据预处理失败")
            
            # 模拟已初始化
            model_loader._class_model_loaded = True
            model_loader._reg_model_loaded = True
            
            # 验证预测失败并抛出异常
            with self.assertRaises(Exception):
                core.predict_from_dataframe(self.test_data)
    
    def test_error_handling_export_results(self):
        """测试导出结果过程中的错误处理"""
        # 创建核心实例
        core = DebtPredictCore()
        
        # 模拟导出失败
        with patch.object(core.result_formatter, 'export_results') as mock_export:
            mock_export.side_effect = Exception("导出失败")
            
            # 验证导出失败并抛出异常
            with self.assertRaises(Exception):
                core.export_results({'测试结果': '数据'}, '/tmp/test_output')
    
    def test_core_singleton_pattern(self):
        """测试核心模块的单例模式"""
        # 获取两个核心实例
        core1 = DebtPredictCore()
        core2 = DebtPredictCore()
        
        # 验证它们是不同的实例（DebtPredictCore不是单例，单例是通过get_core函数实现的）
        self.assertIsNot(core1, core2)
        
        # 测试get_core函数的单例模式
        from core import get_core
        core_singleton1 = get_core()
        core_singleton2 = get_core()
        
        # 验证它们是同一个实例
        self.assertIs(core_singleton1, core_singleton2)
    
    def test_predict_full_flow_integration(self):
        """测试完整的预测流程集成"""
        self._mock_model_loader()
        
        # 创建核心实例
        core = DebtPredictCore()
        
        # 模拟预处理、推理准备和批量预测
        with patch.object(core.predictor.data_processor, 'preprocess_data', return_value=self.test_data), \
             patch.object(core.predictor.data_processor, 'prepare_inference_data', return_value=self.test_data), \
             patch.object(core.predictor, 'batch_predict', return_value=self.mock_prediction_results):
            
            # 执行完整预测流程
            results = core.predict_from_dataframe(self.test_data)
            
            # 验证所有结果组件都已生成
            self.assertIn('案件明细', results)
            self.assertIn('批次汇总', results)
            self.assertIn('回款预测表', results)
            
            # 验证案件明细数据
            case_details = results['案件明细']
            self.assertEqual(len(case_details), len(self.test_data))
            self.assertIn('预测回款类别', case_details.columns)
            self.assertIn('预测回款概率', case_details.columns)
            self.assertIn('预测回款金额', case_details.columns)
            self.assertIn('评级', case_details.columns)
            
            # 验证批次汇总数据
            batch_summary = results['批次汇总']
            self.assertIn('批次信息', batch_summary)
            self.assertIn('预测汇总', batch_summary)
            self.assertEqual(batch_summary['批次信息']['总案件数'], len(self.test_data))
            
            # 验证回款预测表数据
            forecast_table = results['回款预测表']
            self.assertIsNotNone(forecast_table)


if __name__ == '__main__':
    unittest.main()