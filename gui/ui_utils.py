import os
import tkinter as tk
from tkinter import filedialog, messagebox
import pandas as pd

class FileHandler:
    """文件选择/路径处理工具（Tkinter版）"""
    @staticmethod
    def select_csv_file(parent=None) -> str:
        """选择CSV/Excel文件，返回文件路径"""
        file_path = filedialog.askopenfilename(
            parent=parent,
            title="选择要素表文件",
            initialdir=os.path.expanduser("~"),
            filetypes=[
                ("数据文件", "*.csv *.xlsx *.xls"),
                ("CSV文件", "*.csv"),
                ("Excel文件", "*.xlsx *.xls"),
                ("所有文件", "*.*")
            ]
        )
        return file_path if file_path else ""

    @staticmethod
    def validate_file(file_path: str) -> bool:
        """校验文件是否存在且格式合法"""
        if not file_path:
            return False
        if not os.path.exists(file_path):
            MessageDialog.error("文件不存在", f"未找到文件：{file_path}")
            return False
        # 校验文件格式
        suffix = os.path.splitext(file_path)[-1].lower()
        if suffix not in [".csv", ".xlsx", ".xls"]:
            MessageDialog.error("格式错误", "仅支持CSV/Excel文件（.csv/.xlsx/.xls）")
            return False
        return True

class ExcelExporter:
    """Excel导出工具（Tkinter版）"""
    @staticmethod
    def export_dataframe(df: pd.DataFrame, parent=None) -> bool:
        """导出DataFrame到Excel，返回是否成功"""
        save_path = filedialog.asksaveasfilename(
            parent=parent,
            title="导出结果到Excel",
            initialdir=os.path.expanduser("~"),
            initialfile="案件预测结果.xlsx",
            filetypes=[("Excel文件", "*.xlsx"), ("所有文件", "*.*")]
        )
        if not save_path:
            return False
        # 补充.xlsx后缀（用户可能未输入）
        if not save_path.endswith(".xlsx"):
            save_path += ".xlsx"
        try:
            with pd.ExcelWriter(save_path, engine="openpyxl") as writer:
                df.to_excel(writer, sheet_name="案件明细", index=False)
                
                # 获取工作表
                worksheet = writer.sheets["案件明细"]
                
                # 查找预测回款类别列的索引
                if "预测回款类别" in df.columns:
                    class_col_idx = df.columns.get_loc("预测回款类别") + 1  # openpyxl使用1-based索引
                    
                    # 创建黄色背景样式
                    from openpyxl.styles import PatternFill
                    yellow_fill = PatternFill(start_color="FFFFFF00", end_color="FFFFFF00", fill_type="solid")
                    
                    # 为预测回款类别为1的行添加黄色背景
                    for row_idx in range(2, len(df) + 2):  # 从第2行开始（第1行是表头）
                        cell_value = worksheet.cell(row=row_idx, column=class_col_idx).value
                        if cell_value == 1:
                            # 为整行设置黄色背景
                            for col_idx in range(1, len(df.columns) + 1):
                                worksheet.cell(row=row_idx, column=col_idx).fill = yellow_fill
            
            MessageDialog.info("导出成功", f"结果已保存到：{save_path}")
            return True
        except Exception as e:
            MessageDialog.error("导出失败", f"Excel导出出错：{str(e)}")
            return False

class MessageDialog:
    """弹窗提示工具（Tkinter版）"""
    @staticmethod
    def info(title: str, content: str, parent=None):
        """信息提示弹窗"""
        messagebox.showinfo(title, content, parent=parent)

    @staticmethod
    def error(title: str, content: str, parent=None):
        """错误提示弹窗"""
        messagebox.showerror(title, content, parent=parent)

    @staticmethod
    def warning(title: str, content: str, parent=None):
        """警告提示弹窗"""
        messagebox.showwarning(title, content, parent=parent)