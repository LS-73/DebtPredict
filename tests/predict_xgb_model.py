import pandas as pd
import numpy as np
import joblib
import os
import argparse
from datetime import datetime

# ====================== 全局配置 ======================
# 特征配置（与训练时保持一致）
CATEGORICAL_COLS = ['性别', '平台规模_数字']
BASE_NUMERIC_COLS = ['年龄']
OVERDUE_COLS = ['逾期天数']
AMOUNT_COLS = ['诉讼总额', 'APP待还金额', '最低还款额', '借款金额', '委案金额', '利息']

# 所有特征列表
ALL_FEATURES = BASE_NUMERIC_COLS + OVERDUE_COLS+ CATEGORICAL_COLS + AMOUNT_COLS 

# ====================== 工具函数 ======================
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

def preprocess_input_data(df):
    """预处理输入数据（与训练时保持一致）"""
    print(f"\n🔧 开始预处理数据")
    df_processed = df.copy()
    
    # 1. 检查并确保所有必要的特征都存在
    missing_features = [feature for feature in ALL_FEATURES if feature not in df_processed.columns]
    if missing_features:
        print(f"   ⚠️  警告: 缺少必要特征: {missing_features}")
        print(f"   ⚠️  将使用可用特征进行预测")
        # 仅保留可用的特征
        available_features = [feature for feature in ALL_FEATURES if feature in df_processed.columns]
    else:
        available_features = ALL_FEATURES
    
    # 2. 选择可用的特征
    df_processed = df_processed[available_features].copy()
    
    # 3. 特殊处理性别列
    if '性别' in df_processed.columns:
        print(f"   🔄 处理性别列: 男→1，女→0")
        # 转换性别值
        gender_mapping = {'男': 1, '女': 0}
        df_processed['性别'] = df_processed['性别'].map(gender_mapping)
        
        # 不处理缺失值，保持NaN
        if df_processed['性别'].isnull().any():
            print(f"   ⚠️  警告: 性别列中存在无法识别的值，未进行填充")
    
    # 5. 数据类型转换（只转换非缺失值）
    for col in CATEGORICAL_COLS:
        if col in df_processed.columns:
            mask = df_processed[col].notna()
            if mask.sum() > 0:
                df_processed.loc[mask, col] = df_processed.loc[mask, col].astype(int)
    
    print(f"   ✅ 数据预处理完成 | 处理后特征数: {len(df_processed.columns)} | 特征列表: {list(df_processed.columns)}")
    return df_processed

def save_processed_data(df_processed, output_path):
    """保存清洗后的数据集"""
    print(f"\n💾 保存清洗后的数据集: {output_path}")

    # 保存为CSV格式
    df_processed.to_csv(output_path, index=False)

    print(f"   ✅ 清洗后的数据集已保存至: {output_path}")
    return output_path

def load_model(model_path):
    """加载保存的模型"""
    print(f"\n📦 加载模型: {model_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")

    model = joblib.load(model_path)
    print(f"   ✅ 模型加载完成")
    print(f"   模型类型: {type(model)}")

    # 检查模型属性
    if hasattr(model, 'feature_importances_'):
        print(f"   特征重要性形状: {model.feature_importances_.shape}")
    if hasattr(model, 'classes_'):
        print(f"   模型类别: {model.classes_}")

    return model


def predict(model, df_processed):
    """使用模型进行预测"""
    print(f"\n🚀 开始预测")
    print(f"   预测数据形状: {df_processed.shape}")

    # 进行预测
    y_pred_proba = model.predict_proba(df_processed)[:, 1]  # 获取正类概率
    y_pred = model.predict(df_processed) # 转换为二分类结果y_pred = (y_pred_proba > 0.5).astype(int)

    print(f"   ✅ 预测完成 | 正类预测数: {sum(y_pred)} | 负类预测数: {len(y_pred) - sum(y_pred)}")
    return y_pred, y_pred_proba

def save_predictions(df_original, y_pred, y_pred_proba, output_path):
    """保存预测结果"""
    print(f"\n💾 保存预测结果")

    # 创建结果DataFrame
    df_results = df_original.copy()
    df_results['预测标签'] = y_pred
    df_results['预测概率'] = y_pred_proba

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
    print("📊 模型预测报告")
    print("="*80)

    # 1. 基本信息
    print(f"\n🔍 基本信息:")
    print(f"   预测样本数: {len(df_results)}")
    print(f"   正类预测数: {sum(df_results['预测标签'])}")
    print(f"   负类预测数: {len(df_results) - sum(df_results['预测标签'])}")
    print(f"   正类预测比例: {sum(df_results['预测标签']) / len(df_results):.2%}")

    # 2. 概率分布
    print(f"\n📈 预测概率分布:")
    print(f"   概率均值: {df_results['预测概率'].mean():.4f}")
    print(f"   概率中位数: {df_results['预测概率'].median():.4f}")
    print(f"   概率最小值: {df_results['预测概率'].min():.4f}")
    print(f"   概率最大值: {df_results['预测概率'].max():.4f}")

    print(f"\n" + "="*80)
    print("✅ 预测报告生成完成")

# ====================== 主函数 ======================
def main():
    # 定义默认文件路径（可直接修改这里的路径）
    DEFAULT_INPUT_PATH = './2.xlsx'  # 默认输入文件
    DEFAULT_MODEL_PATH = '../resources/models/xgb_classifier_20260113_221042.pkl'# 默认模型路径或文件
    # 默认输出文件路径
    DEFAULT_OUTPUT_PATH = './2_predictions.csv'

    # 解析命令行参数
    parser = argparse.ArgumentParser(description='使用训练好的XGBoost模型进行预测')
    parser.add_argument('--input', '-i', default=DEFAULT_INPUT_PATH, help='输入数据文件路径（CSV或Excel格式）')
    parser.add_argument('--model', '-m', default=DEFAULT_MODEL_PATH, help='训练好的模型文件路径（.pkl格式）')
    parser.add_argument('--output', '-o', default=DEFAULT_OUTPUT_PATH, help='预测结果输出文件路径（可选，默认在当前目录生成）')
    parser.add_argument('--save-processed', '-sp', help='清洗后数据集的保存路径（可选，默认不保存）')

    args = parser.parse_args()

    # 设置默认输出路径
    if args.output is None:
        # 生成默认输出文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        input_filename = os.path.splitext(os.path.basename(args.input))[0]
        args.output = f"{input_filename}_predictions_{timestamp}.csv"

    try:
        # 1. 加载输入数据
        df_input = load_input_data(args.input)

        # 2. 预处理输入数据
        df_processed = preprocess_input_data(df_input)

        # 3. 保存清洗后的数据集
        if args.save_processed:
            processed_output_path = args.save_processed
        else:
            # 自动生成清洗后数据的文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            input_filename = os.path.splitext(os.path.basename(args.input))[0]
            processed_output_path = f"{input_filename}_processed_{timestamp}.csv"

        save_processed_data(df_processed, processed_output_path)

        # 4. 加载模型
        model = load_model(args.model)

        # 5. 进行预测
        y_pred, y_pred_proba = predict(model, df_processed)

        # 6. 保存预测结果
        df_results = save_predictions(df_input, y_pred, y_pred_proba, args.output)

        # 7. 生成预测报告
        generate_report(df_results)

        print(f"\n🎉 预测任务完成！")

    except Exception as e:
        print(f"\n❌ 预测过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
