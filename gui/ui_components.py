import tkinter as tk
from tkinter import ttk, Frame, Label, LabelFrame, font
import pandas as pd

class CaseDetailsTable(Frame):
    """案件明细表格组件（Tkinter Treeview版）"""
    def __init__(self, parent):
        super().__init__(parent)
        self._init_ui()

    def _init_ui(self):
        """初始化表格布局"""
        # 滚动条
        self.scroll_y = ttk.Scrollbar(self, orient=tk.VERTICAL)
        self.scroll_x = ttk.Scrollbar(self, orient=tk.HORIZONTAL)
        
        # Treeview表格（模拟DataFrame展示）
        self.tree = ttk.Treeview(
            self,
            yscrollcommand=self.scroll_y.set,
            xscrollcommand=self.scroll_x.set,
            show="headings"  # 隐藏首列空白行
        )
        self.scroll_y.config(command=self.tree.yview)
        self.scroll_x.config(command=self.tree.xview)
        
        # 正确的布局 - 使用grid或pack的组合
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)
        
        # 将Treeview和滚动条放在同一网格中
        self.tree.grid(row=0, column=0, sticky="nsew")
        self.scroll_y.grid(row=0, column=1, sticky="ns")
        self.scroll_x.grid(row=1, column=0, sticky="ew")

    def load_data(self, df: pd.DataFrame):
        """加载DataFrame到表格"""
        # 清空原有数据
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.tree["columns"] = []
        
        if df.empty:
            return
        
        # 设置列名
        self.tree["columns"] = df.columns.tolist()
        
        # 为所有列设置统一的固定宽度（100像素）
        for col in df.columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=100, minwidth=100)
        
        # 插入行数据并为预测回款类别为1的行添加黄色背景
        for _, row in df.iterrows():
            values = []
            for col in df.columns:
                val = row[col]
                # 格式化数值
                if isinstance(val, (int, float)):
                    if "金额" in col:
                        val = f"{val:.2f}"
                    elif "概率" in col:
                        val = f"{val:.4f}"
                values.append(str(val))
            
            # 插入行并获取行ID
            item_id = self.tree.insert("", tk.END, values=values)
            
            # 为预测回款类别为1的行设置黄色背景
            if "预测回款类别" in df.columns and row["预测回款类别"] == 1:
                self.tree.item(item_id, tags=("highlight",))
        
        # 定义黄色背景标签样式
        self.tree.tag_configure("highlight", background="#FFFF00")

class BatchSummaryCard(Frame):
    """批次汇总卡片组件（Tkinter版）"""
    def __init__(self, parent):
        super().__init__(parent)
        self._init_ui()

    def _init_ui(self):
        """初始化汇总卡片布局"""
        # 标题
        title_label = Label(self, text="批次汇总", font=("Arial", 14, "bold"))
        title_label.pack(side=tk.TOP, anchor=tk.W, padx=10, pady=5)
        
        # 汇总内容（网格布局）
        self.summary_frame = LabelFrame(self, text="统计信息")
        self.summary_frame.pack(fill=tk.X, padx=10, pady=5, expand=True)
        
        # 初始化汇总标签
        self.labels = {
            "总案件数": Label(self.summary_frame, text="总案件数：--"),
            "预期回款案件数": Label(self.summary_frame, text="预期回款案件数：--"),
            "预测回款总额": Label(self.summary_frame, text="预测回款总额：--"),
            "预计回款率": Label(self.summary_frame, text="预计回款率：--"),
            "综合质量评分": Label(self.summary_frame, text="综合质量评分：--"),
            "评级": Label(self.summary_frame, text="评级：--")
        }
        
        # 网格布局（2列）
        for idx, (key, label) in enumerate(self.labels.items()):
            label.grid(row=idx//2, column=idx%2, padx=10, pady=5, sticky=tk.W)

    def update_summary(self, summary_data: dict):
        """更新汇总数据"""
        self.labels["总案件数"].config(text=f"总案件数：{summary_data.get('total_cases', '--')}")
        self.labels["预期回款案件数"].config(text=f"预期回款案件数：{summary_data.get('valid_cases', '--')}")
        
        # 安全格式化预测回款总额
        total_amount = summary_data.get('total_forecast_amount', '--')
        if isinstance(total_amount, (int, float)):
            total_amount_text = f"{total_amount:.2f}"
        else:
            total_amount_text = total_amount
        self.labels["预测回款总额"].config(text=f"预测回款总额：{total_amount_text}")
        
        # 安全格式化预计回款率
        r1 = summary_data.get('r1', 0)
        r2_str = summary_data.get('r2', '异常')
        
        # 将r2从字符串转为数值进行比较，如果是"异常"则设为0
        try:
            r2 = float(r2_str) if r2_str != "异常" else 0
        except ValueError:
            r2 = 0
        
        # 优化回款率计算逻辑
        if r1 > 0.08 and r2 > 0.08:
            # 当二者均大于0.08时，取最小的
            max_rate = min(r1, r2)
        elif r1 < 0.05 and r2 < 0.05:
            # 当均小于0.05时，取最大的
            max_rate = max(r1, r2)
        else:
            # 其余情况取平均
            max_rate = (r1 + r2) / 2
        
        if isinstance(max_rate, (int, float)):
            rate_text = f"{max_rate:.2%}"
        else:
            rate_text = max_rate
        self.labels["预计回款率"].config(text=f"预计回款率：{rate_text}")
        
        # 更新综合质量评分
        quality_score = summary_data.get('quality_score', '--')
        if isinstance(quality_score, (int, float)):
            quality_score_text = f"{quality_score:.2f}"
        else:
            quality_score_text = quality_score
        self.labels["综合质量评分"].config(text=f"综合质量评分：{quality_score_text}")
        
        # 更新评级
        quality_label = summary_data.get('quality_label', '--')
        self.labels["评级"].config(text=f"评级：{quality_label}")