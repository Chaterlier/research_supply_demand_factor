# 研报供需因子挖掘

借助 AI 与大模型，从个股研报中提取"供需"因子，并分析其与次日收益率的相关性。

标的示例：**贵州茅台（600519，沪深300成分股）**，区间为近一年（可在 `config.py` 修改）。

---

## 一、目录结构
```
research_supply_demand_factor/
├── config.py                  # 配置：标的/区间/因子参数/LLM开关
├── requirements.txt           # 依赖
├── run_all.py                 # 主函数入口
├── src/
│   ├── download_reports.py    # 步骤2：下载个股研报（akshare 东财）
│   ├── download_quotes.py     # 步骤4：下载行情（akshare 日线）
│   ├── factor_mining.py       # 步骤3：供需因子打分（词典法 / 大模型法）
│   ├── correlation_analysis.py# 步骤5：相关性分析 + 绘图
│   └── make_report.py         # 交付物2：自动生成分析报告
├── prompts/
│   ├── supply_demand_prompt.md# LLM 供需打分 system prompt
│   └── prompt_log.md          # 交付物3：关键 AI 交互记录
├── data/                      # 生成：原始/打分/因子/合并数据 CSV
├── output/                    # 生成：4 张图 + result_summary.json
└── report/                    # 生成：analysis_report.md（交付物2）
```

## 二、环境准备
```bash
pip install -r requirements.txt
```

## 三、运行
```bash
# 自动模式（推荐）：检测到 DEEPSEEK_API_KEY 环境变量则用大模型，否则用词典法
python run_all.py

# 配置 API Key（Windows PowerShell，持久化到用户环境变量）：
#     setx DEEPSEEK_API_KEY "sk-xxx"
#   或仅当前会话临时设置：
#     $env:DEEPSEEK_API_KEY="sk-xxx"
# 也可选配（均有默认值）：
#     $env:LLM_BASE_URL="https://api.deepseek.com"; $env:LLM_MODEL="deepseek-chat"

python run_all.py --llm      # 强制使用大模型打分
python run_all.py --no-llm   # 强制使用词典法（即使已配置 API Key）

# 额外下载并解析研报 PDF 全文（信号更丰富，但较慢）
python run_all.py --pdf
```
也可分步运行：
```bash
python -m src.download_reports      # 下载研报
python -m src.download_quotes       # 下载行情
python -m src.factor_mining         # 打分 + 日度因子
python -m src.correlation_analysis  # 相关性分析 + 出图
python -m src.make_report           # 生成报告
```

## 四、对应交付物
| 交付物 | 位置 |
|---|---|
| 1. 代码（下载/文本处理/因子挖掘/相关性分析） | `src/` + `run_all.py` |
| 2. 分析报告（因子走势vs股价图、相关系数、结论） | `report/analysis_report.md` + `output/*.png` |
| 3. Prompt 记录 | `prompts/prompt_log.md` + `prompts/supply_demand_prompt.md` |

## 五、方法概述
1. **下载**：`stock_research_report_em` 取研报标题/评级/机构/日期；`stock_zh_a_hist` 取日线行情。
2. **因子挖掘**：需求侧词（利多）− 供给侧词（利空）= 净供需分，乘研报评级权重；可选大模型语义打分。
3. **日度因子**：研报为离散事件，用指数衰减加权（半衰期 5 个交易日）聚合为每日因子。
4. **相关性**：因子(T) vs 次日收益(T+1) 的 Pearson/Spearman、滚动 IC/IC_IR、分组单调性、多空净值。

