import tkinter as tk
from tkinter import ttk, Frame, Button, Label
import sys
import pandas as pd
from gui.ui_utils import FileHandler, ExcelExporter, MessageDialog
from gui.ui_components import CaseDetailsTable, BatchSummaryCard
from core.flow_manager import FlowManager
from core.result_formatter import ResultFormatter


class DebtCollectionMainGUI:
    """催收预测主界面（Tkinter版）"""
    def __init__(self, root):
        self.root = root
        self.root.title("案件预测")
        self.root.geometry("1000x600")  # 初始窗口大小
        self.root.minsize(800, 500)     # 最小尺寸
        
        # 初始化核心业务模块
        self.flow_manager = FlowManager()
        self.result_formatter = ResultFormatter()
        
        # 缓存预测结果
        self.prediction_result_df = pd.DataFrame()
        self.batch_summary = {}
        
        # 初始化UI
        self._init_ui()

    def _init_ui(self):
        """初始化界面布局"""
        # 顶部按钮栏
        top_frame = Frame(self.root)
        top_frame.pack(fill=tk.X, padx=10, pady=10)
        
        # 上传按钮
        self.upload_btn = Button(
            top_frame,
            text="上传要素表",
            command=self._on_upload_click,
            padx=20, pady=5, font=("Arial", 12)
        )
        self.upload_btn.pack(side=tk.LEFT, padx=5)
        
        # 导出按钮（初始禁用）
        self.export_btn = Button(
            top_frame,
            text="导出结果",
            command=self._on_export_click,
            padx=20, pady=5, font=("Arial", 12),
            state=tk.DISABLED
        )
        self.export_btn.pack(side=tk.LEFT, padx=5)
        
        # 状态栏
        self.status_var = tk.StringVar(value="就绪 - 请上传要素表文件")
        self.status_bar = Label(
            self.root,
            textvariable=self.status_var,
            bd=1, relief=tk.SUNKEN, anchor=tk.W
        )
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        
        # 中间内容区（汇总卡片 + 表格）
        content_frame = Frame(self.root)
        content_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # 汇总卡片（上）
        self.summary_card = BatchSummaryCard(content_frame)
        self.summary_card.pack(fill=tk.X, padx=5, pady=5)
        
        # 表格（下）
        self.details_table = CaseDetailsTable(content_frame)
        self.details_table.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    def _on_upload_click(self):
        """上传按钮点击事件"""
        # 1. 选择并校验文件
        file_path = FileHandler.select_csv_file(self.root)
        if not FileHandler.validate_file(file_path):
            return
        self.status_var.set(f"正在处理文件：{file_path}")
        self.root.update()  # 刷新UI
        
        try:
            # 2. 调用flow_manager执行全流程
            self.prediction_result_df = self.flow_manager.run_full_pipeline(
                feature_table_path=file_path,
                encoding="utf-8"
            )
            
            # 检查是否有数据质量警告
            if hasattr(self.prediction_result_df, 'attrs') and 'data_quality_warning' in self.prediction_result_df.attrs:
                warning_msg = self.prediction_result_df.attrs['data_quality_warning']
                MessageDialog.warning("数据质量提醒", warning_msg + "\n程序将继续处理，但建议检查数据质量。", parent=self.root)
            
            # 3. 格式化结果
            case_details = self.result_formatter.format_case_details(self.prediction_result_df)
            self.batch_summary = self.result_formatter.generate_batch_summary(case_details)
            
            # 4. 更新UI
            self.details_table.load_data(self.prediction_result_df)
            self.summary_card.update_summary(self.batch_summary)
            
            # 5. 启用导出按钮，更新状态
            self.export_btn.config(state=tk.NORMAL)
            self.status_var.set(f"处理完成 - 共{len(self.prediction_result_df)}条案件")
            MessageDialog.info("处理成功", f"已完成{len(self.prediction_result_df)}条案件的预测！", parent=self.root)

        except Exception as e:
            # 异常处理 - 优化错误信息表达
            self.status_var.set("处理失败")
            
            # 将技术错误信息转换为更友好的用户提示
            error_msg = str(e)
            friendly_msg = error_msg
            import re
            
            # 处理数值列包含无效数据错误（优先级最高）
            if "数值列包含无效数据" in error_msg:
                # 提取列名和示例值
                column_pattern = r"列['\"]([^'\"]+)['\"]包含\d+个无效值[（(]如[：:]([^)）]+)[)）]"
                matches = re.findall(column_pattern, error_msg)
                
                if matches:
                    if len(matches) == 1:
                        # 只有一列有问题，简化显示
                        col, samples = matches[0]
                        friendly_msg = f"'{col}'列包含无效字符（{samples}）\n\n数值列只能包含数字，请修正后重试。"
                    else:
                        # 多列有问题
                        details = []
                        for col, samples in matches:
                            details.append(f"  • {col}列：{samples}")
                        details_str = "\n".join(details)
                        friendly_msg = f"以下数值列包含无效字符：\n{details_str}\n\n数值列只能包含数字，请修正后重试。"
                else:
                    # 如果正则匹配失败，至少提供一个友好的通用提示
                    friendly_msg = "数值列包含无效字符\n\n请检查数值列中是否包含汉字或特殊符号，确保只包含数字后重试。"
            
            # 处理特征缺失错误
            elif "not in index" in error_msg or "缺失" in error_msg or "缺少字段" in error_msg:
                # 专门匹配Python KeyError格式: "['字段1', '字段2'] not in index"
                keyerror_pattern = r"\['([^']+(?:', '[^']+)*)'\]"
                match = re.search(keyerror_pattern, error_msg)
                
                if match:
                    # 提取字段列表并格式化
                    fields_str = match.group(1)
                    missing_fields = [field.strip() for field in fields_str.split("', '")]
                    missing_cols = "、".join(missing_fields)
                    friendly_msg = f"要素表缺少必要列：{missing_cols}\n\n请检查文件是否包含所需的列后重试。"
                else:
                    # 匹配"缺少字段：xxx"格式
                    simple_pattern = r"缺少字段[:：]\s*([^\n]+)"
                    match = re.search(simple_pattern, error_msg)
                    if match:
                        missing_cols = match.group(1).strip()
                        friendly_msg = f"要素表缺少必要列：{missing_cols}\n\n请检查文件是否包含所需的列后重试。"
                    else:
                        # 尝试匹配其他格式
                        all_matches = re.findall(r"['\"]([^'\"]+)['\"]", error_msg)
                        if all_matches:
                            missing_cols = "、".join(all_matches)
                            friendly_msg = f"要素表缺少必要列：{missing_cols}\n\n请检查文件是否包含所需的列后重试。"
                        else:
                            friendly_msg = "要素表缺少必要列\n\n请检查文件是否包含所需的列后重试。"
            
            # 处理内存错误
            elif "内存不足" in error_msg.lower() or "memory" in error_msg.lower():
                friendly_msg = "文件过大，内存不足\n\n请尝试分割文件后分批处理。"
            
            # 处理文件格式错误
            elif "文件格式" in error_msg or "不支持的文件格式" in error_msg:
                friendly_msg = "文件格式错误\n\n请确保上传的是有效的CSV或Excel文件。"
            
            # 处理类型转换错误
            elif "can only concatenate str" in error_msg or "类型错误" in error_msg:
                friendly_msg = "数据类型错误\n\n某些数值列包含文本数据，无法进行计算。\n请确保数值列只包含数字。"
            
            # 显示优化后的错误提示
            MessageDialog.error("处理出错", friendly_msg, parent=self.root)
            # 清空缓存
            self.prediction_result_df = pd.DataFrame()
            self.batch_summary = {}
            self.export_btn.config(state=tk.DISABLED)

    def _on_export_click(self):
        """导出按钮点击事件"""
        if self.prediction_result_df.empty:
            MessageDialog.warning("无数据", "暂无预测结果可导出！", parent=self.root)
            return
        ExcelExporter.export_dataframe(self.prediction_result_df, parent=self.root)

# 程序入口
def run_gui():
    """启动GUI程序"""
    root = tk.Tk()
    app = DebtCollectionMainGUI(root)
    root.mainloop()

if __name__ == "__main__":
    run_gui()