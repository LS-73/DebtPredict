import pandas as pd
import numpy as np
import joblib
import os
import argparse
import re
from datetime import datetime
from core.model_loader import ModelLoader
from core.constants import COMMON_FEATURES, PROB_THRESHOLD

# ====================== 全局配置 ======================
# 使用与系统内部完全一致的特征配置
CATEGORICAL_COLS = ['性别', '平台规模_数字']
BASE_NUMERIC_COLS = ['年龄', '逾期天数']
AMOUNT_COLS = ['诉讼总额', 'APP待还金额', '最低还款额', '借款金额', '委案金额', '利息']

# 与系统内部完全一致的特征列表
ALL_FEATURES = BASE_NUMERIC_COLS + CATEGORICAL_COLS + AMOUNT_COLS

class SystemConsistentDataProcessor:
    """与系统内部完全一致的数据处理器"""

    def __init__(self):
        # 与系统内部完全一致的映射关系
        self.GENDER_MAP = {'男': 1, '女': 0}
        self.PLATFORM_SCALE_MAP = {'知名大平台': 1, '小型P2P平台': 2}
        self.CASE_STATUS_MAP = {'未诉': 1, '诉前': 2, '电话': 3, '诉中': 4}

        # 知名大平台映射（与系统内部完全一致）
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
        """与系统内部完全一致的平台规模清洗"""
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
        """与系统内部完全一致的立案状态清洗"""
        if pd.isna(x) or str(x).strip().lower() in ['', 'nan', 'none']:
            return 0
        x_clean = str(x).strip()
        return self.CASE_STATUS_MAP.get(x_clean, 0)

    def preprocess_data(self, df):
        """与系统内部完全一致的数据预处理流程"""
        print(f"🔧 开始预处理数据")
        processed_df = df.copy()

        # 1. 清洗数值列（与系统内部完全一致）
        print("  清洗数值列...")
        numeric_cols = ['年龄', '委案金额', '利息', '诉讼总额', '最低还款额', '借款金额', 'APP待还金额', '逾期天数']
        invalid_data_errors = []
        nan_warnings = []

        # 检查无效数据（真正的汉字、特殊符号等）
        for col in numeric_cols:
            if col in processed_df.columns:
                original_count = len(processed_df)

                # 先过滤掉空值和'nan'字符串，只检测真正的无效字符
                valid_check_mask = (
                    processed_df[col].notna() &
                    (~processed_df[col].astype(str).str.strip().str.lower().isin(['', 'nan', 'none']))
                )

                # 在有效数据中检测是否包含非数字字符（汉字、特殊符号等）
                non_numeric_mask = (
                    valid_check_mask &
                    processed_df[col].astype(str).str.contains(r'[^\d.\-,\s]', regex=True, na=False)
                )
                non_numeric_count = non_numeric_mask.sum()

                if non_numeric_count > 0:
                    # 获取示例值（真正的无效字符，不包括nan和千分位逗号）
                    sample_values = processed_df.loc[non_numeric_mask, col].head(3).tolist()
                    print(f"  ❌ 列'{col}'中检测到{non_numeric_count}个无效值，示例: {sample_values}")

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
            raise ValueError(error_msg)

        # 执行数据清洗并检查NaN占比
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

        # 2. 清洗性别列（与系统内部完全一致）
        print("  清洗性别列...")
        if '性别' in processed_df.columns:
            processed_df['性别'] = processed_df['性别'].map(self.GENDER_MAP)

        # 3. 清洗立案状态列（与系统内部完全一致）
        print("  清洗立案状态列...")
        if '立案状态' in processed_df.columns:
            processed_df['立案状态'] = processed_df['立案状态'].apply(self._clean_and_encode_case_status)

        # 4. 清洗平台规模列（与系统内部完全一致）
        print("  清洗平台规模列...")
        processed_df = self._clean_platform_scale(processed_df)

        # 5. 计算汇总金额（与系统内部完全一致）
        print("  计算汇总金额...")
        if all(col in processed_df.columns for col in ['借款金额', '最低还款额', '委案金额', '诉讼总额']):
            processed_df['汇总金额'] = (
                processed_df['借款金额']
                .fillna(processed_df['最低还款额'])
                .fillna(processed_df['委案金额'])
                .fillna(processed_df['诉讼总额'])
            )

        # 6. 转换分类列类型（与系统内部完全一致）
        print("  转换分类列类型...")
        categorical_cols = ['性别', '平台规模_数字']
        for col in categorical_cols:
            if col in processed_df.columns:
                processed_df[col] = processed_df[col].astype('category')

        # 7. 选择与系统内部完全一致的特征列
        print("  选择特征列...")
        try:
            X_class = processed_df[ALL_FEATURES].copy()
            print(f"  ✅ 数据预处理完成 | 特征数: {len(X_class.columns)} | 特征列表: {list(X_class.columns)}")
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
            print(f"  ❌ 特征选择失败，缺少字段：{missing_cols_str}")
            raise ValueError(f"缺少字段：{missing_cols_str}") from e

        return X_class

def load_input_data(file_path):
    """加载输入数据（支持CSV和Excel格式）"""
    print(f"📥 加载输入数据: {file_path}")

    # 根据文件扩展名选择加载方法
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    elif file_path.endswith('.xlsx') or file_path.endswith('.xls'):
        df = pd.read_excel(file_path)
    else:
        raise ValueError(f"不支持的文件格式: {file_path}，仅支持CSV和Excel格式")

    print(f"   ✅ 数据加载完成 | 数据形状: {df.shape} | 列名: {list(df.columns)}")
    return df

def save_processed_data(df_processed, output_path):
    """保存清洗后的数据集"""
    print(f"\n💾 保存清洗后的数据集: {output_path}")

    # 保存为CSV格式
    df_processed.to_csv(output_path, index=False)

    print(f"   ✅ 清洗后的数据集已保存至: {output_path}")
    return output_path

def load_system_model():
    """使用系统内部的ModelLoader加载模型"""
    print(f"\n📦 使用系统内部ModelLoader加载模型")

    # 使用系统内部的单例模式加载模型
    model_loader = ModelLoader()
    class_model, reg_model = model_loader.load_all_models()

    print(f"   ✅ 系统模型加载完成")
    print(f"   分类模型类型: {type(class_model)}")
    print(f"   回归模型类型: {type(reg_model)}")
    print(f"   是否为堆叠模型: {model_loader.is_stacking_model}")
    print(f"   实际加载的分类模型路径: {model_loader.class_model_path}")

    # 如果是堆叠模型，打印其内部模型信息
    if hasattr(class_model, 'estimators_'):
        print(f"   堆叠模型包含的基础模型数量: {len(class_model.estimators_)}")
        for i, est in enumerate(class_model.estimators_):
            print(f"   基础模型 {i}: {type(est)}")

    return class_model

def predict_with_system_consistency(model, df_processed):
    """使用系统内部一致的方式进行预测"""
    print(f"\n🚀 开始预测（系统内部一致方式）")
    print(f"   预测数据形状: {df_processed.shape}")

    # 进行预测（与系统内部完全一致的调用方式）
    y_pred_proba = model.predict_proba(df_processed)[:, 1]  # 获取正类概率
    y_pred = model.predict(df_processed)  # 直接获取预测类别（与系统内部一致）

    print(f"   ✅ 预测完成 | 正类预测数: {sum(y_pred)} | 负类预测数: {len(y_pred) - sum(y_pred)}")
    return y_pred, y_pred_proba

def save_predictions(df_original, y_pred, y_pred_proba, output_path):
    """保存预测结果"""
    print(f"\n💾 保存预测结果")

    # 创建结果DataFrame
    df_results = df_original.copy()
    df_results['预测回款类别'] = y_pred
    df_results['预测回款概率'] = y_pred_proba

    # 根据输出路径的扩展名选择保存方法
    if output_path.endswith('.csv'):
        df_results.to_csv(output_path, index=False)
    elif output_path.endswith('.xlsx') or output_path.endswith('.xls'):
        df_results.to_excel(output_path, index=False)
    else:
        # 默认保存为CSV格式
        output_path = output_path + '.csv'
        df_results.to_csv(output_path, index=False)

    print(f"   ✅ 预测结果已保存至: {output_path}")
    return df_results

def generate_report(df_results):
    """生成预测报告"""
    print(f"\n" + "="*80)
    print("📊 模型预测报告（系统内部一致方式）")
    print("="*80)

    # 1. 基本信息
    print(f"\n🔍 基本信息:")
    print(f"   预测样本数: {len(df_results)}")
    print(f"   正类预测数: {sum(df_results['预测回款类别'])}")
    print(f"   负类预测数: {len(df_results) - sum(df_results['预测回款类别'])}")
    print(f"   正类预测比例: {sum(df_results['预测回款类别']) / len(df_results):.2%}")

    # 2. 概率分布
    print(f"\n📈 预测概率分布:")
    print(f"   概率均值: {df_results['预测回款概率'].mean():.4f}")
    print(f"   概率中位数: {df_results['预测回款概率'].median():.4f}")
    print(f"   概率最小值: {df_results['预测回款概率'].min():.4f}")
    print(f"   概率最大值: {df_results['预测回款概率'].max():.4f}")

    print(f"\n" + "="*80)
    print("✅ 预测报告生成完成")

# ====================== 主函数 ======================
def main():
    # 定义默认文件路径（可直接修改这里的路径）
    DEFAULT_INPUT_PATH = './2.xlsx'  # 默认输入文件
    # 注意：不需要指定模型路径，因为使用系统内部的ModelLoader

    # 解析命令行参数
    parser = argparse.ArgumentParser(description='使用系统内部一致方式的XGBoost模型进行预测')
    parser.add_argument('--input', '-i', default=DEFAULT_INPUT_PATH, help='输入数据文件路径（CSV或Excel格式）')
    parser.add_argument('--output', '-o', help='预测结果输出文件路径（可选，默认在当前目录生成）')
    parser.add_argument('--save-processed', '-sp', help='清洗后数据集的保存路径（可选，默认不保存）')

    args = parser.parse_args()

    # 设置默认输出路径
    if args.output is None:
        # 生成默认输出文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        input_filename = os.path.splitext(os.path.basename(args.input))[0]
        args.output = f"{input_filename}_system_consistent_predictions_{timestamp}.csv"

    try:
        # 1. 加载输入数据
        df_input = load_input_data(args.input)

        # 2. 使用系统内部一致的数据处理器进行预处理
        processor = SystemConsistentDataProcessor()
        df_processed = processor.preprocess_data(df_input)

        # 3. 保存清洗后的数据集
        if args.save_processed:
            processed_output_path = args.save_processed
        else:
            # 自动生成清洗后数据的文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            input_filename = os.path.splitext(os.path.basename(args.input))[0]
            processed_output_path = f"{input_filename}_system_processed_{timestamp}.csv"

        save_processed_data(df_processed, processed_output_path)

        # 4. 使用系统内部的ModelLoader加载模型
        model = load_system_model()

        # 5. 使用系统内部一致的方式进行预测
        y_pred, y_pred_proba = predict_with_system_consistency(model, df_processed)

        # 6. 保存预测结果
        df_results = save_predictions(df_input, y_pred, y_pred_proba, args.output)

        # 7. 生成预测报告
        generate_report(df_results)

        print(f"\n🎉 预测任务完成！（系统内部一致方式）")

    except Exception as e:
        print(f"\n❌ 预测过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
