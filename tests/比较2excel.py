import pandas as pd
import numpy as np

# 重新运行上面的模拟函数
def simulate_system_script():
    from core.model_loader import ModelLoader
    import sys
    sys.path.append('.')  # 添加当前目录到路径
    from 系统流程验证 import SystemConsistentDataProcessor

    # 加载模型
    model_loader = ModelLoader()
    class_model, reg_model = model_loader.load_all_models()

    # 读取原始数据
    df_input = pd.read_excel('./2.xlsx')

    # 使用系统脚本的预处理器
    processor = SystemConsistentDataProcessor()
    df_processed = processor.preprocess_data(df_input)

    return df_processed

def simulate_independent_script():
    from predict_xgb_model import preprocess_input_data

    # 读取原始数据
    df_input = pd.read_excel('./2.xlsx')

    # 使用独立脚本的预处理器
    df_processed = preprocess_input_data(df_input)

    return df_processed

# 获取两个处理后的DataFrame
df_sys = simulate_system_script()
df_ind = simulate_independent_script()

print("系统脚本处理后数据的dtypes:")
print(df_sys.dtypes)
print("\n独立脚本处理后数据的dtypes:")
print(df_ind.dtypes)

print("\n系统脚本处理后数据的前5行:")
print(df_sys.head())
print("\n独立脚本处理后数据的前5行:")
print(df_ind.head())

# 检查数值差异
print("\n数值差异检查:")
for col in df_sys.columns:
    if df_sys[col].dtype in ['float64', 'int64', 'int32']:
        diff = np.abs(df_sys[col] - df_ind[col]).sum()
        print(f"{col}: 差异总和 = {diff}")

# 检查分类列的差异
for col in df_sys.columns:
    if df_sys[col].dtype.name == 'category':
        print(f"\n{col} 列在系统脚本中是category类型")
        print(f"系统脚本中该列的类别: {df_sys[col].cat.categories.tolist()}")
        print(f"独立脚本中该列的类型: {df_ind[col].dtype}")
        if df_ind[col].dtype != 'category':
            print(f"独立脚本中该列的唯一值: {df_ind[col].unique().tolist()}")


