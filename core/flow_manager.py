import logging
import pandas as pd
import numpy as np
import re
from core.model_loader import ModelLoader
from core.constants import COMMON_FEATURES, PROB_THRESHOLD


logger = logging.getLogger(__name__)

class FlowManager:
    """全流程调度器，严格对齐原单例全流程测试1.py和最终版数据清洗1.py的逻辑"""
    
    def __init__(self):
        # 初始化数据清洗所需的映射关系
        self.GENDER_MAP = {'男': 1, '女': 0}
        self.PLATFORM_SCALE_MAP = {'知名大平台': 1, '小型P2P平台': 2}
        self.CASE_STATUS_MAP = {'未诉': 1, '诉前': 2, '电话': 3, '诉中': 4}
        
        # 知名大平台映射
        self.platform_map = {
            "国美": "知名大平台", "哈啰臻有钱": "知名大平台", "好分期": "知名大平台",
            "哈啰": "知名大平台", "嘉银-你我贷": "知名大平台", "哈啰APP": "知名大平台",
            "你我贷": "知名大平台", "小花钱包": "知名大平台", "易得花": "知名大平台",
            "融360(易得花)": "知名大平台", "宜人小贷": "知名大平台", "360": "知名大平台",
            "360借条": "知名大平台", "360云栖": "知名大平台", "云栖360": "知名大平台",
            "宜享花": "知名大平台", "美易借钱(原国美易卡)": "知名大平台",
            "好分期app": "知名大平台", "哈啰贷": "知名大平台", "美易借钱": "知名大平台",
            "Rong360": "知名大平台", "三六零": "知名大平台", "宜信": "知名大平台", "新浪": "知名大平台",
            
            # 小型P2P平台
            "时光分期": "小型P2P平台", "全民钱包": "小型P2P平台", "桔多多": "小型P2P平台",
            "桔多多app": "小型P2P平台", "优选": "小型P2P平台", "信用飞": "小型P2P平台",
            "好会借": "小型P2P平台", "锦程": "小型P2P平台", "期贷": "小型P2P平台",
            "乐借": "小型P2P平台", "乐享家": "小型P2P平台", "花鸭": "小型P2P平台",
            "分期易": "小型P2P平台", "人品借款": "小型P2P平台", "乐享借": "小型P2P平台",
            "好享管家": "小型P2P平台"
        }
    
    def _clean_platform_scale(self, df):
        """清洗平台规模列（与最终版数据清洗1.py一致）"""
        def get_platform_size(row):
            borrow_platform = row.get('借款平台')
            if pd.notna(borrow_platform):
                bp_str = str(borrow_platform).strip()
                if bp_str in self.platform_map:
                    return self.platform_map[bp_str]

            case_batch = row.get('案件批次')
            if pd.notna(case_batch):
                cb_str = str(case_batch).strip()
                cb_clean = re.sub(r'[\-_\(\)【】\s]+|云诉|共债|批次|分公司|客服|工单|非借款|号文', '', cb_str)
                for plat_name in sorted(self.platform_map.keys(), key=len, reverse=True):
                    if plat_name in cb_clean:
                        return self.platform_map[plat_name]
            return np.nan

        df['平台规模'] = df.apply(get_platform_size, axis=1)
        df['平台规模_数字'] = df['平台规模'].map(self.PLATFORM_SCALE_MAP).fillna(0).astype(int)
        return df
    
    def _clean_and_encode_case_status(self, x):
        """清洗并编码立案状态（与最终版数据清洗1.py一致）"""
        if pd.isna(x) or str(x).strip().lower() in ['', 'nan', 'none']:
            return 0
        x_clean = str(x).strip()
        return self.CASE_STATUS_MAP.get(x_clean, 0)
    
    def run_full_pipeline(self, feature_table_path: str, encoding: str = 'utf-8') -> pd.DataFrame:
        """
        执行完整流程：加载要素表→预处理→模型加载→预测→结果格式化→资源清理
        
        Args:
            feature_table_path: 要素表文件路径
            encoding: 文件编码
            
        Returns:
            格式化后的案件明细数据
        """
        try:
            logger.info("开始执行全流程 | 要素表路径: %s", feature_table_path)
            
            # 1. 加载原始数据（与参考文件一致）
            logger.info("加载数据: %s", feature_table_path)
            if feature_table_path.endswith('.csv'):
                raw_df = pd.read_csv(feature_table_path, encoding=encoding)
            elif feature_table_path.endswith('.xlsx') or feature_table_path.endswith('.xls'):
                raw_df = pd.read_excel(feature_table_path)
            else:
                raise ValueError(f"不支持的文件格式: {feature_table_path}")
            logger.info("数据加载完成 | 行数: %d", len(raw_df))
            
            # 2. 预处理数据（与最终版数据清洗1.py一致的完整流程）
            logger.info("开始数据清洗...")
            processed_df = raw_df.copy()
            
            # 2.1 清洗数值列
            logger.info("  清洗数值列...")
            numeric_cols = ['年龄', '委案金额', '利息', '诉讼总额', '最低还款额', '借款金额', 'APP待还金额']
            invalid_data_errors = []
            nan_warnings = []
            
            for col in numeric_cols:
                if col in processed_df.columns:
                    original_count = len(processed_df)
                    
                    # 先过滤掉空值和'nan'字符串，只检测真正的无效字符
                    valid_check_mask = (
                        processed_df[col].notna() & 
                        (~processed_df[col].astype(str).str.strip().str.lower().isin(['', 'nan', 'none']))
                    )
                    
                    # 在有效数据中检测是否包含非数字字符（汉字、特殊符号等）
                    # 注意：排除千分位逗号，允许数字、小数点、负号、空格、逗号
                    non_numeric_mask = (
                        valid_check_mask & 
                        processed_df[col].astype(str).str.contains(r'[^\d.\-,\s]', regex=True, na=False)
                    )
                    non_numeric_count = non_numeric_mask.sum()
                    
                    if non_numeric_count > 0:
                        # 获取示例值（真正的无效字符，不包括nan和千分位逗号）
                        sample_values = processed_df.loc[non_numeric_mask, col].head(3).tolist()
                        logger.error(f"列'{col}'中检测到{non_numeric_count}个无效值，示例: {sample_values}")
                        
                        invalid_data_errors.append({
                            'column': col,
                            'invalid_count': non_numeric_count,
                            'samples': sample_values
                        })
            
            # 如果检测到无效数据（真正的汉字、特殊符号等），立即抛出错误，中断处理
            if invalid_data_errors:
                error_details = []
                for err in invalid_data_errors:
                    samples_str = "、".join([f"'{s}'" for s in err['samples'][:3]])
                    error_details.append(f"列'{err['column']}'包含{err['invalid_count']}个无效值（如：{samples_str}）")
                
                error_msg = "数值列包含无效数据：\n" + "\n".join(error_details)
                logger.error(error_msg)
                raise ValueError(error_msg)
            
            # 没有检测到无效数据时，执行数据清洗并检查NaN占比
            for col in numeric_cols:
                if col in processed_df.columns:
                    original_count = len(processed_df)
                    
                    # 执行清洗：移除千分位逗号和其他非数字字符
                    processed_df[col] = (
                        processed_df[col]
                        .astype(str)
                        .str.replace(',', '', regex=False)  # 先移除千分位逗号
                        .str.replace(r'[^\d.-]', '', regex=True)  # 再移除其他非数字字符
                        .replace('', np.nan)
                    )
                    processed_df[col] = pd.to_numeric(processed_df[col], errors='coerce')
                    
                    # 统计转换后的NaN数量
                    nan_count = processed_df[col].isna().sum()
                    nan_ratio = nan_count / original_count
                    
                    # 如果NaN占比超过30%，记录警告
                    if nan_ratio > 0.3:
                        nan_warnings.append({
                            'column': col,
                            'nan_count': nan_count,
                            'nan_ratio': nan_ratio
                        })
            
            # 如果有缺失值警告，记录到日志并传递给GUI
            if nan_warnings:
                warning_msg = "数据质量提醒：\n"
                for w in nan_warnings:
                    warning_msg += f"  '{w['column']}'列缺失值较多（{w['nan_count']}个，占比{w['nan_ratio']:.1%}）\n"
                logger.warning(warning_msg)
                # 将警告信息存储到processed_df的属性中，供后续使用
                processed_df.attrs['data_quality_warning'] = warning_msg
            
            # 2.2 清洗性别列
            logger.info("  清洗性别列...")
            if '性别' in processed_df.columns:
                processed_df['性别'] = processed_df['性别'].map(self.GENDER_MAP)
            
            # 2.3 清洗立案状态列
            logger.info("  清洗立案状态列...")
            if '立案状态' in processed_df.columns:
                processed_df['立案状态'] = processed_df['立案状态'].apply(self._clean_and_encode_case_status)
            
            # 2.4 清洗平台规模列
            logger.info("  清洗平台规模列...")
            processed_df = self._clean_platform_scale(processed_df)
            
            # 2.5 计算汇总金额
            logger.info("  计算汇总金额...")
            if all(col in processed_df.columns for col in ['借款金额', '最低还款额', '委案金额', '诉讼总额']):
                processed_df['汇总金额'] = (
                    processed_df['借款金额']
                    .fillna(processed_df['最低还款额'])
                    .fillna(processed_df['委案金额'])
                    .fillna(processed_df['诉讼总额'])
                )
            
            # 2.6 转换分类列类型
            logger.info("  转换分类列类型...")
            categorical_cols = ['性别', '平台规模_数字']
            for col in categorical_cols:
                if col in processed_df.columns:
                    processed_df[col] = processed_df[col].astype('category')
            
            # 3. 选择与参考文件一致的特征列
            logger.info("  选择特征列...")
            try:
                X_class = processed_df[COMMON_FEATURES].copy()
                logger.info("数据清洗完成 | 特征数量: %d", len(X_class.columns))
                logger.info("特征名称: %s", list(X_class.columns))
            except KeyError as e:
                # 提取缺失的字段名
                if isinstance(e.args[0], set):
                    # 当缺少多个字段时，args[0]是一个set
                    missing_fields = list(e.args[0])
                else:
                    # 当缺少单个字段时，args[0]是一个字符串
                    missing_fields = [str(e.args[0])]
                # 生成更清晰的错误信息
                missing_cols_str = "、".join(missing_fields)
                logger.error(f"特征选择失败，缺少字段：{missing_cols_str}")
                # 直接返回字段名列表，便于前端解析
                raise ValueError(f"缺少字段：{missing_cols_str}") from e
            
            # 4. 加载模型（单例模式）
            logger.info("加载模型...")
            model_loader = ModelLoader()
            class_model, reg_model = model_loader.load_all_models()
            logger.info("模型加载完成")
            
            # 5. 执行分类预测（与参考文件一致的调用方式）
            logger.info("进行分类预测...")
            y_pred_class = class_model.predict(X_class)
            y_pred_prob = class_model.predict_proba(X_class)[:, 1]
            logger.info("分类预测完成 | 预计还款样本数: %d", (y_pred_class == 1).sum())
            
            # 6. 整合结果（与参考文件一致）
            logger.info("整合分类结果...")
            result_df = raw_df.copy()
            
            # 基于概率和阈值动态确定预测回款类别
            # 概率 >= PROB_THRESHOLD 则类别为 1（回款），否则为 0（不回款）
            y_pred_class_dynamic = (y_pred_prob >= PROB_THRESHOLD).astype(int)
            
            result_df['预测回款类别'] = y_pred_class_dynamic.astype(int)
            result_df['预测回款概率'] = y_pred_prob
            result_df['预测回款金额'] = 0.0
            
            # 7. 回归预测（仅对高概率样本，与参考文件一致）
            regression_mask = result_df['预测回款概率'] >= PROB_THRESHOLD
            eligible_count = regression_mask.sum()
            logger.info("筛选回归样本 | 满足条件（概率 ≥ %.1f）: %d 个", PROB_THRESHOLD, eligible_count)
            
            if eligible_count > 0:
                # 构造回归输入：基础特征 + 还款概率
                X_reg = processed_df.loc[regression_mask, COMMON_FEATURES].copy()
                X_reg['还款概率'] = result_df.loc[regression_mask, '预测回款概率']
                
                logger.info("进行回归预测...")
                y_pred_amount = reg_model.predict(X_reg)
                
                # 合理性约束：金额 ≥ 0
                y_pred_amount = np.clip(y_pred_amount, 0, None)
                
                # 写回结果
                result_df.loc[regression_mask, '预测回款金额'] = y_pred_amount
                logger.info("回归预测完成 | 预测金额分布: 最小值=%.2f, 平均值=%.2f, 最大值=%.2f", y_pred_amount.min(), y_pred_amount.mean(), y_pred_amount.max())
            else:
                logger.info("无满足条件的样本，跳过回归预测")
            
            # 8. 统一精度（与参考文件一致）
            result_df['预测回款概率'] = result_df['预测回款概率'].round(4)
            result_df['预测回款金额'] = result_df['预测回款金额'].round(2)
            
            logger.info("全流程执行完成 | 最终行数: %d", len(result_df))
            
            # 打印统计摘要（与参考文件一致）
            total = len(result_df)
            repay_count = (result_df['预测回款类别'] == 1).sum()
            avg_prob = result_df['预测回款概率'].mean()
            avg_amount = result_df['预测回款金额'].mean()
            
            logger.info("结果统计:")
            logger.info("总样本数: %d | 预计还款样本数: %d", total, repay_count)
            logger.info("平均还款概率: %.4f | 平均预计还款金额: %.2f", avg_prob, avg_amount)
            
            # 如果有数据质量警告，将其附加到结果中
            if hasattr(processed_df, 'attrs') and 'data_quality_warning' in processed_df.attrs:
                result_df.attrs['data_quality_warning'] = processed_df.attrs['data_quality_warning']
            
            return result_df
            
        except Exception as e:
            logger.error(f"全流程执行失败: {e}")
            raise