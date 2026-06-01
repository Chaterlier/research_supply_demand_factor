# 研报供需因子挖掘 · 分析报告（模板）

> 运行 `python run_all.py` 后，`src/make_report.py` 会在本目录自动生成
> 填好真实数值与图表引用的 `analysis_report.md`。本文件为结构模板/答辩提纲。

## 一、研究框架
- 需求侧（利多）关键词、供给侧（利空）关键词
- 单篇净供需分 = 需求得分 − 供给得分 ×（评级权重）
- 日度因子 = 过去 N 个交易日研报得分的指数衰减加权

## 二、样本概况
- 交易日总数 / 含研报信号交易日 / 研报总篇数

## 三、因子走势 vs 股价
![因子vs股价](../output/fig1_factor_vs_price.png)

## 四、相关性分析
- Pearson r、p；Spearman r、p（全样本 & 仅含信号样本）
- 滚动 IC 均值、IC_IR
![散点](../output/fig2_scatter.png)

## 五、因子分组的次日平均收益
![分组收益](../output/fig3_group_return.png)

## 六、因子择时 vs 买入持有
![累计净值](../output/fig4_cum_return.png)

## 七、结论
- 因子方向、强弱、显著性，是否具备预测价值

## 八、局限与改进
- 研报滞后、price-in、词典局限、单标的样本量；可扩展全文/多标的/LLM 打分
