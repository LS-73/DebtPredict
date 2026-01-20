# 测试全流程（对齐原单例全流程测试1.py的调用方式）
import sys
import os

# 关键：将项目根目录（DebtPredict）加入Python的模块搜索路径
# __file__ 是当前脚本（test_model.py）的路径
# os.path.abspath(__file__) → /Users/ls/Projects/DebtPredict/core/test_model.py
# os.path.dirname(...) → /Users/ls/Projects/DebtPredict/core
# 再套一层dirname → /Users/ls/Projects/DebtPredict（项目根目录）
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

# 现在可以正常导入core包了
# 关键：先导入 StackingEnsemble 类，解决模型加载时的类路径问题
from core.ensemble_models import StackingEnsemble
from core.flow_manager import FlowManager

if __name__ == "__main__":
    flow_manager = FlowManager()
    # 替换为原流程的要素表路径
    result_df = flow_manager.run_full_pipeline("./tests/哈啰20240923&70.csv")
    # 输出结果（对齐原流程的输出方式）
    result_df.to_excel("./tests/哈啰20240923&70_result.xlsx", index=False)
