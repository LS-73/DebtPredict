import logging
import pandas as pd
import sys
import os
# 再套一层dirname → /Users/ls/Projects/DebtPredict（项目根目录）
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)
from core.data_processor import DataProcessor  # 封装了所有预处理逻辑
from core.model_loader import ModelLoader      # 封装了模型加载逻辑
from core.predictor import Predictor            # 封装了分类/回归预测逻辑
from core.result_formatter import ResultFormatter  # 封装了结果格式化逻辑
from core.ensemble_models import StackingEnsemble  # 解决模型反序列化问题
from core.constants import PROB_THRESHOLD, COMMON_FEATURES  # 仅引用常量，不写硬编码规则

# 日志配置（对齐flow_manager格式）
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("test_model1")

def test_model1(feature_table_path: str, encoding: str = 'utf-8') -> dict:
    """
    纯模块调用实现完整流程（无硬编码预处理/预测逻辑，仅调用模块方法）
    流程：数据加载(模块) → 预处理(模块) → 模型加载(模块) → 预测(模块) → 格式化(模块)
    
    Args:
        feature_table_path: 要素表路径
        encoding: 文件编码
        
    Returns:
        与flow_manager输出结构一致的结果字典
    """
    try:
        # ===================== 1. 调用DataProcessor加载数据（模块逻辑） =====================
        logger.info(f"📥 调用DataProcessor加载数据: {feature_table_path}")
        data_processor = DataProcessor()
        raw_df = data_processor.load_data(file_path=feature_table_path, encoding=encoding)  # 调用模块加载方法
        logger.info(f"✅ 数据加载完成 | 行数: {len(raw_df)}")

        # ===================== 2. 调用DataProcessor预处理（模块逻辑） =====================
        logger.info("🔧 调用DataProcessor执行完整预处理...")
        processed_df = data_processor.preprocess_data(  # 调用模块预处理方法（内部已封装所有清洗逻辑）
            df=raw_df,
            include_targets=False  # 与flow_manager一致的参数
        )
        logger.info(f"✅ 预处理完成 | 特征列数: {len(processed_df.columns)}")

        # ===================== 3. 调用ModelLoader加载模型（模块逻辑） =====================
        logger.info("📂 调用ModelLoader加载分类/回归模型...")
        model_loader = ModelLoader()
        class_model, reg_model = model_loader.load_all_models()  # 调用模块加载方法
        logger.info("✅ 模型加载完成")

        # ===================== 4. 调用Predictor执行预测（模块逻辑） =====================
        logger.info("🔍 调用Predictor执行分类+回归预测...")
        predictor = Predictor(class_model=class_model, reg_model=reg_model)
        # 调用模块预测方法（内部封装分类预测、概率筛选、回归预测逻辑）
        prediction_result = predictor.batch_predict(
            data=processed_df,
            prob_threshold=PROB_THRESHOLD  # 仅传入常量，逻辑在模块内
        )
        logger.info(f"✅ 预测完成 | 还款样本数: {(prediction_result['预测回款类别']==1).sum()}")

        # ===================== 5. 拼接原始数据+预测结果（仅对齐结构，无业务逻辑） =====================
        combined_df = pd.concat([
            raw_df.reset_index(drop=True),
            prediction_result.reset_index(drop=True)
        ], axis=1)

        # ===================== 6. 调用ResultFormatter格式化（模块逻辑） =====================
        logger.info("📊 调用ResultFormatter格式化结果...")
        formatter = ResultFormatter()
        # 仅调用案件明细格式化方法
        case_details = formatter.format_case_details(combined_df)
        logger.info("✅ 结果格式化完成")

        # ===================== 7. 组装最终结果 =====================
        final_result = {
            "案件明细": case_details
        }

        logger.info("🎉 test_model1全流程（纯模块调用）执行完成！")
        logger.info(f"📈 最终统计 | 总样本数: {len(case_details)}")

        return final_result

    except Exception as e:
        logger.error(f"test_model1执行失败: {e}", exc_info=True)
        raise

# ===================== 测试入口 =====================
if __name__ == "__main__":
    # 替换为实际测试文件路径
    TEST_PATH = "./tests/哈啰20240923&70.csv"
    try:
        # 执行纯模块调用的完整流程
        result = test_model1(TEST_PATH, encoding='utf-8')
        
        # 打印核心结果
        print("===== 案件明细前3行 =====")
        print(result['案件明细'][['预测回款类别', '预测回款概率', '预测回款金额']].head(3))
        
        # 可选：保存结果到文件
        result['案件明细'].to_excel("./tests/哈啰20240923&70_result1.xlsx", index=False)
        logger.info("📄 结果已保存至 ./tests/哈啰20240923&70_result1.xlsx")

    except Exception as e:
        logger.error(f"测试执行失败: {e}")