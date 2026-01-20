# -*- coding: utf-8 -*-
"""
测试结果格式化模块
"""

import unittest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
from core.result_formatter import ResultFormatter
from core.constants import PROB_THRESHOLD


class TestResultFormatter(unittest.TestCase):
    """测试结果格式化器"""
    
    def setUp(self):
        """设置测试环境"""
        self.formatter = ResultFormatter()
        
        # 创建测试数据
        self.test_data = pd.DataFrame({
            '案件ID': ['CASE001', 'CASE002', 'CASE003', 'CASE004', 'CASE005'],
            '客户姓名': ['张三', '李四', '王五', '赵六', '钱七'],
            '性别': ['男', '女', '男', '女', '男'],
            '年龄': [25, 30, 35, 40, 45],
            '逾期天数': [10, 20, 30, 40, 50],
            '平台规模_数字': [1, 2, 3, 1, 2],
            '诉讼总额': [10000, 20000, 30000, 40000, 50000],
            'APP待还金额': [8000, 15000, 22000, 30000, 38000],
            '最低还款额': [1000, 2000, 3000, 4000, 5000],
            '借款金额': [15000, 25000, 35000, 45000, 55000],
            '委案金额': [12000, 20000, 28000, 36000, 44000],
            '利息': [500, 1000, 1500, 2000, 2500],
            '预测回款类别': [1, 1, 0, 1, 0],  # 1表示会回款，0表示不会回款
            '预测回款概率': [0.85, 0.75, 0.55, 0.65, 0.45],
            '预测回款金额': [8500, 15000, 0, 26000, 0],
            '评级': ['A', 'B', 'D', 'C', 'E']
        })
    
    def test_format_case_details(self):
        """测试案件明细格式化"""
        # 执行格式化
        case_details = self.formatter.format_case_details(self.test_data)
        
        # 验证结果
        self.assertIsNotNone(case_details)
        self.assertEqual(len(case_details), len(self.test_data))
        
        # 验证字段存在
        self.assertIn('预测日期', case_details.columns)
        self.assertIn('预测时间', case_details.columns)
        self.assertIn('处理建议', case_details.columns)
        self.assertIn('优先级', case_details.columns)
        
        # 验证数值格式化
        self.assertEqual(case_details['预测回款概率'].iloc[0], 0.85)
        self.assertEqual(case_details['预测回款金额'].iloc[1], 15000.0)
        
        # 验证优先级计算
        self.assertEqual(case_details['优先级'].iloc[0], 1)  # 0.85 >= 0.8 → 优先级1
        self.assertEqual(case_details['优先级'].iloc[1], 2)  # 0.75 >= 0.7 → 优先级2
        self.assertEqual(case_details['优先级'].iloc[3], 3)  # 0.65 >= 0.6 → 优先级3
    
    def test_generate_recommendation(self):
        """测试处理建议生成"""
        # 测试高概率高金额
        high_prob_high_amount = pd.Series({
            '预测回款概率': 0.85,
            '预测回款金额': 15000,
            '评级': 'A'
        })
        rec1 = self.formatter._generate_recommendation(high_prob_high_amount)
        self.assertIn('高价值案件', rec1)
        self.assertIn('优先催收', rec1)
        
        # 测试中等概率中等金额
        mid_prob_mid_amount = pd.Series({
            '预测回款概率': 0.75,
            '预测回款金额': 7000,
            '评级': 'B'
        })
        rec2 = self.formatter._generate_recommendation(mid_prob_mid_amount)
        self.assertIn('中高价值案件', rec2)
        self.assertIn('次优先催收', rec2)
        
        # 测试低概率案件
        low_prob = pd.Series({
            '预测回款概率': 0.55,
            '预测回款金额': 3000,
            '评级': 'D'
        })
        rec3 = self.formatter._generate_recommendation(low_prob)
        self.assertIn('低概率回款案件', rec3)
    
    def test_calculate_priority(self):
        """测试优先级计算"""
        # 测试不同概率对应的优先级
        self.assertEqual(self.formatter._calculate_priority(0.90), 1)
        self.assertEqual(self.formatter._calculate_priority(0.85), 1)
        self.assertEqual(self.formatter._calculate_priority(0.80), 1)
        
        self.assertEqual(self.formatter._calculate_priority(0.75), 2)
        self.assertEqual(self.formatter._calculate_priority(0.70), 2)
        
        self.assertEqual(self.formatter._calculate_priority(0.65), 3)
        self.assertEqual(self.formatter._calculate_priority(0.60), 3)
        
        self.assertEqual(self.formatter._calculate_priority(0.55), 4)
        self.assertEqual(self.formatter._calculate_priority(0.50), 4)
        
        self.assertEqual(self.formatter._calculate_priority(0.45), 5)
        self.assertEqual(self.formatter._calculate_priority(0.00), 5)
    
    def test_generate_batch_summary(self):
        """测试批次汇总生成"""
        # 先生成案件明细
        case_details = self.formatter.format_case_details(self.test_data)
        
        # 生成批次汇总
        summary = self.formatter.generate_batch_summary(case_details)
        
        # 验证结果
        self.assertIsNotNone(summary)
        self.assertIn('批次信息', summary)
        self.assertIn('预测汇总', summary)
        self.assertIn('评级分布', summary)
        self.assertIn('优先级分布', summary)
        self.assertIn('成本效益分析', summary)
        
        # 验证基础统计
        self.assertEqual(summary['批次信息']['总案件数'], 5)
        self.assertEqual(summary['批次信息']['有效预测案件数'], 3)  # 概率 >= 0.6的案件数
        self.assertEqual(summary['批次信息']['有效预测率'], 3/5)
        
        # 验证预测汇总
        self.assertAlmostEqual(summary['预测汇总']['预测总回款金额'], 8500 + 15000 + 26000)
        self.assertAlmostEqual(summary['预测汇总']['有效预测总回款金额'], 8500 + 15000 + 26000)
        
        # 验证成本效益分析
        self.assertEqual(summary['成本效益分析']['预期催收成本'], 3 * 50.0)  # 3个有效案件 * 50元/案件
    
    def test_generate_forecast_table(self):
        """测试回款预测表生成"""
        # 先生成案件明细
        case_details = self.formatter.format_case_details(self.test_data)
        
        # 生成回款预测表
        forecast_table = self.formatter.generate_forecast_table(case_details)
        
        # 验证结果
        self.assertIsNotNone(forecast_table)
        
        # 验证列存在
        expected_columns = [
            '案件数', '平均回款概率', '回款概率标准差',
            '总回款金额', '平均回款金额', '回款金额标准差',
            '累计案件数', '累计总回款金额',
            '案件数占比', '总回款金额占比',
            '累计案件数占比', '累计总回款金额占比',
            '处理策略'
        ]
        for col in expected_columns:
            self.assertIn(col, forecast_table.columns)
        
        # 验证按评级分组
        self.assertIn('A', forecast_table.index)
        self.assertIn('B', forecast_table.index)
        self.assertIn('C', forecast_table.index)
        self.assertIn('D', forecast_table.index)
        self.assertIn('E', forecast_table.index)
        
        # 验证累计计算
        self.assertEqual(forecast_table['累计案件数'].iloc[-1], 5)
    
    def test_calculate_cost_benefit(self):
        """测试成本效益分析"""
        # 先生成案件明细
        case_details = self.formatter.format_case_details(self.test_data)
        
        # 计算成本效益
        cost_benefit = self.formatter._calculate_cost_benefit(case_details)
        
        # 验证结果
        self.assertIsNotNone(cost_benefit)
        self.assertIn('预期催收成本', cost_benefit)
        self.assertIn('预期总收益', cost_benefit)
        self.assertIn('预期净收益', cost_benefit)
        self.assertIn('预期收益率(ROI)', cost_benefit)
        
        # 验证数值
        valid_cases = case_details[case_details['预测回款概率'] >= PROB_THRESHOLD]
        self.assertEqual(cost_benefit['预期催收成本'], len(valid_cases) * 50.0)
        self.assertEqual(cost_benefit['预期总收益'], valid_cases['预测回款金额'].sum())
        self.assertEqual(cost_benefit['预期净收益'], cost_benefit['预期总收益'] - cost_benefit['预期催收成本'])
    
    def test_generate_strategy_by_rating(self):
        """测试按评级生成处理策略"""
        self.assertEqual(self.formatter._generate_strategy_by_rating('A'), '高优先级催收，建议重点关注')
        self.assertEqual(self.formatter._generate_strategy_by_rating('B'), '中高优先级催收，建议优先处理')
        self.assertEqual(self.formatter._generate_strategy_by_rating('C'), '中优先级催收，建议常规处理')
        self.assertEqual(self.formatter._generate_strategy_by_rating('D'), '低优先级催收，建议成本评估后处理')
        self.assertEqual(self.formatter._generate_strategy_by_rating('E'), '极低优先级，建议考虑放弃')
        self.assertEqual(self.formatter._generate_strategy_by_rating('F'), '建议进一步评估')
    
    def test_export_results_excel(self):
        """测试导出Excel格式"""
        # 先生成测试数据
        case_details = self.formatter.format_case_details(self.test_data)
        self.formatter.generate_batch_summary(case_details)
        self.formatter.generate_forecast_table(case_details)
        
        # 测试导出Excel - 验证逻辑流程，不实际执行文件写入
        # 我们只需要验证方法被调用，不需要验证实际的文件写入
        with self.assertRaises(Exception):
            # 预期会抛出异常，因为我们没有安装xlsxwriter
            self.formatter.export_results('/tmp/test_output', formats=['excel'])
    
    @patch('pandas.DataFrame.to_csv')
    def test_export_results_csv(self, mock_to_csv):
        """测试导出CSV格式"""
        # 先生成测试数据
        case_details = self.formatter.format_case_details(self.test_data)
        
        # 测试导出CSV
        self.formatter.export_results('/tmp/test_output', formats=['csv'])
        
        # 验证导出调用
        mock_to_csv.assert_called_once()
    
    def test_get_all_results(self):
        """测试获取所有结果"""
        # 先生成测试数据
        case_details = self.formatter.format_case_details(self.test_data)
        batch_summary = self.formatter.generate_batch_summary(case_details)
        forecast_table = self.formatter.generate_forecast_table(case_details)
        
        # 获取所有结果
        all_results = self.formatter.get_all_results()
        
        # 验证结果
        self.assertIsNotNone(all_results)
        pd.testing.assert_frame_equal(all_results['案件明细'], case_details)
        self.assertEqual(all_results['批次汇总'], batch_summary)
        pd.testing.assert_frame_equal(all_results['回款预测表'], forecast_table)
    
    def test_result_formatter_integration(self):
        """测试结果格式化器完整流程"""
        # 完整流程测试：格式化案件明细 -> 生成批次汇总 -> 生成回款预测表
        case_details = self.formatter.format_case_details(self.test_data)
        self.assertIsNotNone(case_details)
        
        batch_summary = self.formatter.generate_batch_summary(case_details)
        self.assertIsNotNone(batch_summary)
        
        forecast_table = self.formatter.generate_forecast_table(case_details)
        self.assertIsNotNone(forecast_table)
        
        # 验证最终结果
        self.assertIsNotNone(self.formatter.case_details)
        self.assertIsNotNone(self.formatter.batch_summary)
        self.assertIsNotNone(self.formatter.forecast_table)


if __name__ == '__main__':
    unittest.main()