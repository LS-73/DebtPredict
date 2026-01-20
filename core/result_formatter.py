# -*- coding: utf-8 -*-
"""
结果格式化模块
将原始预测值转换为业务化结果，生成案件明细/批次汇总/回款预测表数据
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Tuple, Optional

# 导入业务常量
from .constants import (
    RATING_THRESHOLDS, COST_PARAMS, BATCH_SUMMARY_RULES,
    PROB_THRESHOLD
)

# 配置日志（如果已经在其他地方配置过，这里只获取logger即可）
logger = logging.getLogger(__name__)


class ResultFormatter:
    """结果格式化器，将原始预测值转换为业务化结果"""
    
    def __init__(self):
        self.case_details = None
        self.batch_summary = None
        self.forecast_table = None
        
    def format_case_details(self, prediction_results: pd.DataFrame) -> pd.DataFrame:
        """
        生成案件明细数据
        
        Args:
            prediction_results: 原始预测结果DataFrame
            
        Returns:
            格式化后的案件明细DataFrame
        """
        try:
            logger.info("开始生成案件明细")
            
            # 复制数据
            case_df = prediction_results.copy()
            
            # 【新增】必选字段校验（对齐原流程的字段要求，但支持字段名变体）
            # 定义必选字段及其可能的变体
            required_field_variants = {
                '预测回款概率': ['预测回款概率'],
                '预测回款金额': ['预测回款金额'],
                
                '客户姓名': ['客户姓名', '姓名'],
                '逾期天数': ['逾期天数'],
                '诉讼总额': ['诉讼总额'],
                '借款金额': ['借款金额']
            }#'案件ID': ['案件ID', '委案编号', '合同号'],
            
            # 检查是否有每个必选字段的至少一个变体存在
            missing_fields = []
            field_map = {}
            
            for required_field, variants in required_field_variants.items():
                found = False
                for variant in variants:
                    if variant in case_df.columns:
                        field_map[required_field] = variant
                        found = True
                        break
                if not found:
                    missing_fields.append(required_field)
            
            if missing_fields:
                raise ValueError(f"缺失必选字段，无法生成案件明细: {missing_fields}")

            
            # 格式化数值字段
            numeric_cols = ['预测回款概率', '预测回款金额']
            for col in numeric_cols:
                if col in case_df.columns:
                    case_df[col] = case_df[col].round(4 if col == '预测回款概率' else 2)
            
            # 添加处理建议
            case_df['处理建议'] = case_df.apply(self._generate_recommendation, axis=1)
            
            # 添加优先级
            case_df['优先级'] = case_df['预测回款概率'].apply(self._calculate_priority)
            
            # 创建标准字段顺序的映射，将标准字段名映射到实际存在的字段名
            standard_columns = [
                 '客户姓名', '性别', '年龄', '逾期天数',
                '平台规模_数字', '诉讼总额', 'APP待还金额', '最低还款额',
                '借款金额', '委案金额', '利息', '预测回款类别',
                '预测回款概率', '预测回款金额', '优先级'
            ]#'案件ID',

            # 映射标准列名到实际存在的列名
            mapped_standard_columns = []
            for col in standard_columns:
                if col in field_map:
                    # 如果是必选字段的标准名，使用实际存在的变体名
                    mapped_standard_columns.append(field_map[col])
                elif col in case_df.columns:
                    # 如果是可选字段，直接使用
                    mapped_standard_columns.append(col)

            # 收集其他非标准列
            other_cols = [col for col in case_df.columns if col not in mapped_standard_columns]
            
            # 重新排列列
            case_df = case_df[mapped_standard_columns + other_cols]
            
            self.case_details = case_df
            
            logger.info(f"案件明细生成完成 | 案件数: {len(case_df)}")
            
            return case_df
            
        except Exception as e:
            logger.error(f"生成案件明细失败: {e}")
            raise
    
    def _generate_recommendation(self, row: pd.Series) -> str:
        """
        生成处理建议
        
        Args:
            row: 案件数据行
            
        Returns:
            处理建议文本
        """
        prob = row['预测回款概率']
        amount = row['预测回款金额']
        
        if prob >= PROB_THRESHOLD:
            if amount > 10000:
                return f"高价值案件（金额: {amount:.2f}），建议优先催收"
            elif amount > 5000:
                return f"中高价值案件（金额: {amount:.2f}），建议次优先催收"
            else:
                return f"普通价值案件（金额: {amount:.2f}），建议常规催收"
        else:
            return "低概率回款案件，建议评估成本后决定是否催收"
    
    def _calculate_priority(self, prob: float) -> int:
        """
        计算案件优先级（1-5，1为最高）
        
        Args:
            prob: 预测回款概率
            
        Returns:
            优先级整数
        """
        if prob >= 0.8:
            return 1
        elif prob >= 0.7:
            return 2
        elif prob >= 0.6:
            return 3
        elif prob >= 0.5:
            return 4
        else:
            return 5
    
    def calculate_debt_quality_score(self, litigation_total, r1_amount, r2_amount, prob_list,
                                    r1_high=0.08, r2_high=0.07, r1_mid=0.06, r2_mid=0.05):
        """
        法律催债场景质量评分计算
        :param litigation_total: 诉讼总额（对应原总订单金额，元）
        :param r1_amount: 还款概率≥0.5的合同诉讼总和（元）
        :param r2_amount: 回归模型预测的回款金额总和（元）
        :param prob_list: 所有订单的还款概率列表（list）
        :param r1_high: 优质R1阈值（默认8%）
        :param r2_high: 优质R2阈值（默认7%）
        :param r1_mid: 中等R1阈值（默认6%）
        :param r2_mid: 中等R2阈值（默认5%）
        :return: 字典，包含综合质量评分和质量标签
        """
        try:
            # 确保输入参数都是Python原生类型
            litigation_total = float(litigation_total) if litigation_total is not None else 0.0
            r1_amount = float(r1_amount) if r1_amount is not None else 0.0
            r2_amount = float(r2_amount) if r2_amount is not None else 0.0
            
            # 1. 基础校验：诉讼总额异常处理
            if litigation_total <= 0:
                return {
                    "综合质量评分": 0.0,
                    "质量标签": "劣质",
                    "分类回款率R1": 0.0,
                    "回归回款率R2": "异常",
                    "还款概率均值": 0.0
                }
            
            # 2. 核心指标计算
            # 分类回款率R1（还款概率≥0.5的金额/诉讼总额）
            r1 = r1_amount / litigation_total if r1_amount >= 0 else 0
            # 回归回款率R2（异常值：<0或>诉讼总额则置为None）
            r2 = r2_amount / litigation_total if (0 <= r2_amount <= litigation_total) else None
            # 还款概率均值（限制在0-1区间）
            p_mean = np.mean(prob_list) if prob_list else 0
            p_mean = max(0, min(1, p_mean))

            # 3. 指标标准化（0-100分）
            s1 = min(100, max(0, (r1 / 0.08) * 100))  # R1标准化（8%为满分）
            s2 = min(100, max(0, (r2 / 0.08) * 100)) if r2 is not None else 0  # R2标准化
            s3 = min(100, max(0, p_mean * 100))  # 概率均值标准化

            # 4. 综合评分计算（适配R2异常）
            if r2 is None:
                # R2异常时：R1(60%) + 概率均值(40%)
                total_score = round(s1 * 0.6 + s3 * 0.4, 2)
            else:
                # 正常权重：R1(35%) + R2(15%) + 概率均值(50%)
                total_score = round(s1 * 0.35 + s2 * 0.15 + s3 * 0.5, 2)

            # 5. 标签判定（满足任一条件即可）
            quality_label = "劣质"

            # 优质判定 - 去掉r2判断，只考虑r1和综合评分
            if (r1 >= r1_high) or (total_score >= 80 and r1 >= 0.05):
                quality_label = "优质"
            # 中等判定（未达优质时）- 去掉r2判断，只考虑r1和综合评分
            elif ((r1 >= r1_mid) or (50 <= total_score < 80 and r1 >= 0.04)):
                quality_label = "中等"

            return {
                "综合质量评分": float(total_score),
                "质量标签": str(quality_label),
                "分类回款率R1": float(round(r1, 4)),
                "回归回款率R2": str(round(r2, 4)) if r2 is not None else "异常",
                "还款概率均值": float(round(p_mean, 4))
            }
        except Exception as e:
            logger.error(f"质量评分计算失败: {e}")
            raise

    def generate_batch_summary(self, case_details: pd.DataFrame) -> Dict[str, any]:
        """
        生成批次汇总数据

        Args:
            case_details: 案件明细DataFrame

        Returns:
            批次汇总字典（扁平结构，适配BatchSummaryCard组件）
        """
        try:
            logger.info("开始生成批次汇总")

            # 基础统计信息
            total_cases = len(case_details)
            total_forecast_amount = case_details['预测回款金额'].sum()
            avg_forecast_prob = case_details['预测回款概率'].mean()
            avg_forecast_amount = case_details['预测回款金额'].mean() if total_cases > 0 else 0

            # 有效预测（概率高于阈值）统计
            valid_cases = case_details[case_details['预测回款概率'] >= PROB_THRESHOLD]
            valid_cases_count = len(valid_cases)
            valid_rate = valid_cases_count / total_cases if total_cases > 0 else 0
            valid_forecast_amount = valid_cases['预测回款金额'].sum()

            # 计算评分相关指标
            # 确保诉讼总额列是数字类型
            if '诉讼总额' in case_details.columns:
                case_details['诉讼总额'] = pd.to_numeric(case_details['诉讼总额'], errors='coerce').fillna(0)
            if '诉讼总额' in valid_cases.columns:
                valid_cases = valid_cases.copy()
                valid_cases['诉讼总额'] = pd.to_numeric(valid_cases['诉讼总额'], errors='coerce').fillna(0)
            
            litigation_total = case_details['诉讼总额'].sum() if '诉讼总额' in case_details.columns else 0
            r1_amount = valid_cases['诉讼总额'].sum() if '诉讼总额' in valid_cases.columns and len(valid_cases) > 0 else 0
            r2_amount = valid_cases['预测回款金额'].sum() if '预测回款金额' in valid_cases.columns and len(valid_cases) > 0 else 0
            
            # 确保数值类型为Python原生类型，避免numpy类型在字符串拼接时出错
            litigation_total = float(litigation_total) if litigation_total is not None else 0.0
            r1_amount = float(r1_amount) if r1_amount is not None else 0.0
            r2_amount = float(r2_amount) if r2_amount is not None else 0.0
            
            prob_list = case_details['预测回款概率'].tolist()

            # 计算综合质量评分和质量标签
            quality_score_result = self.calculate_debt_quality_score(
                litigation_total=litigation_total,
                r1_amount=r1_amount,
                r2_amount=r2_amount,
                prob_list=prob_list
            )
            logger.info(f"质量评分计算完成: {quality_score_result}")

            # 汇总数据（扁平结构，适配BatchSummaryCard组件）
            summary = {
                # 基础信息
                'total_cases': int(total_cases),  # 确保为整数类型
                'valid_cases': int(valid_cases_count),  # 确保为整数类型

                # 预测金额相关
                'avg_forecast_amount': float(avg_forecast_amount),
                'total_forecast_amount': float(total_forecast_amount),

                # 有效率
                'valid_rate': float(valid_rate),

                # 质量评分相关
                'quality_score': quality_score_result['综合质量评分'],
                'quality_label': quality_score_result['质量标签'],
                'r1': quality_score_result['分类回款率R1'],
                'r2': quality_score_result['回归回款率R2'],
                'avg_prob': quality_score_result['还款概率均值'],
            }

            self.batch_summary = summary

            logger.info("批次汇总生成完成")

            return summary

        except Exception as e:
            logger.error(f"生成批次汇总失败: {e}")
            import traceback
            logger.error(f"详细错误堆栈:\n{traceback.format_exc()}")
            raise


    
    def _calculate_cost_benefit(self, case_details: pd.DataFrame) -> Dict[str, float]:
        """
        计算成本效益分析
        
        Args:
            case_details: 案件明细DataFrame
            
        Returns:
            成本效益分析字典
        """
        # 筛选有效预测案件
        valid_cases = case_details[case_details['预测回款概率'] >= PROB_THRESHOLD]
        valid_count = len(valid_cases)
        
        # 计算成本
        collection_cost = valid_count * COST_PARAMS['collection_cost_per_case']
        total_cost = collection_cost
        
        # 计算预期收益
        expected_revenue = valid_cases['预测回款金额'].sum()
        
        # 计算净收益
        net_profit = expected_revenue - total_cost
        
        # 计算收益率
        roi = (net_profit / total_cost) * 100 if total_cost > 0 else 0
        
        return {
            '预期催收成本': collection_cost,
            '预期总收益': expected_revenue,
            '预期净收益': net_profit,
            '预期收益率(ROI)': roi
        }
    
    def generate_forecast_table(self, case_details: pd.DataFrame) -> pd.DataFrame:
        """
        生成回款预测表
        
        Args:
            case_details: 案件明细DataFrame
            
        Returns:
            回款预测表DataFrame
        """
        try:
            logger.info("开始生成回款预测表")
            
            # 简化的预测表，只保留核心信息
            forecast_df = case_details.groupby('优先级').agg({
                '案件ID': 'count',
                '预测回款概率': 'mean',
                '预测回款金额': 'sum'
            }).round(4)
            
            # 重命名列
            forecast_df.columns = ['案件数', '平均回款概率', '总回款金额']
            
            # 添加处理建议
            forecast_df['处理策略'] = forecast_df.index.map(self._generate_strategy_by_priority)
            
            self.forecast_table = forecast_df
            
            logger.info("回款预测表生成完成")
            
            return forecast_df
            
        except Exception as e:
            logger.error(f"生成回款预测表失败: {e}")
            raise
    
    def _generate_strategy_by_priority(self, priority: int) -> str:
        """
        根据优先级生成处理策略
        
        Args:
            priority: 案件优先级
            
        Returns:
            处理策略文本
        """
        strategies = {
            1: '最高优先级催收，建议立即处理',
            2: '高优先级催收，建议优先处理',
            3: '中优先级催收，建议常规处理',
            4: '低优先级催收，建议成本评估后处理',
            5: '极低优先级，建议考虑放弃'
        }
        return strategies.get(priority, '建议进一步评估')
    
    def export_results(self, output_path: str, formats: List[str] = ['excel']) -> None:
        """
        导出结果数据
        
        Args:
            output_path: 输出路径（不含文件扩展名）
            formats: 导出格式列表，支持['excel', 'csv']
        """
        try:
            logger.info(f"开始导出结果 | 输出路径: {output_path}, 格式: {formats}")
            
            # 确保至少有一个结果
            if self.case_details is None and self.batch_summary is None and self.forecast_table is None:
                raise ValueError("没有可导出的结果数据")
            
            # 导出Excel格式
            if 'excel' in formats:
                excel_path = f"{output_path}.xlsx"
                with pd.ExcelWriter(excel_path, engine='xlsxwriter') as writer:
                    # 导出案件明细
                    if self.case_details is not None:
                        self.case_details.to_excel(writer, sheet_name='案件明细', index=False)
                    
                    # 导出批次汇总
                    if self.batch_summary is not None:
                        # 将字典转换为DataFrame
                        summary_data = []
                        for section, data in self.batch_summary.items():
                            if isinstance(data, dict):
                                for key, value in data.items():
                                    summary_data.append([str(section), str(key), value])
                            else:
                                summary_data.append([str(section), '값', data])
                        summary_df = pd.DataFrame(summary_data, columns=['分类', '字段', '값'])
                        summary_df.to_excel(writer, sheet_name='批次汇总', index=False)
                    
                    # 导出回款预测表
                    if self.forecast_table is not None:
                        self.forecast_table.to_excel(writer, sheet_name='回款预测表')
                
                logger.info(f"Excel文件导出成功: {excel_path}")
            
            # 导出CSV格式
            if 'csv' in formats and self.case_details is not None:
                csv_path = f"{output_path}.csv"
                self.case_details.to_csv(csv_path, index=False, encoding='utf-8-sig')
                logger.info(f"CSV文件导出成功: {csv_path}")
            
        except Exception as e:
            logger.error(f"导出结果失败: {e}")
            raise
    
    def get_all_results(self) -> Dict[str, any]:
        """
        获取所有生成的结果
        
        Returns:
            包含所有结果的字典
        """
        return {
            '案件明细': self.case_details,
            '批次汇总': self.batch_summary,
            '回款预测表': self.forecast_table
        }
