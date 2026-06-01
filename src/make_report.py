# -*- coding: utf-8 -*-
"""交付物 2：根据分析结果自动生成 Markdown 分析报告（含图、相关系数、结论）。"""
import sys
import os
import json
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def _conclusion(res: dict) -> str:
    r = res.get("active_pearson_r", res.get("all_pearson_r"))
    p = res.get("active_pearson_p", res.get("all_pearson_p"))
    ic = res.get("rolling_ic_mean")
    if r is None:
        return "样本量不足或因子无波动，暂无法给出稳健结论。建议扩大时间窗口或加入PDF全文。"
    direction = "正" if r > 0 else "负"
    strength = "强" if abs(r) > 0.3 else ("中等" if abs(r) > 0.1 else "弱")
    sig = "显著" if (p is not None and p < 0.05) else "不显著"
    txt = (f"供需因子与次日收益率呈 **{direction}相关**，相关系数 r={r}（{strength}相关，"
           f"统计{sig}，p={p}）。")
    if ic is not None:
        txt += f" 滚动IC均值={ic}，IC_IR={res.get('ic_ir')}。"
    if r > 0 and (p is not None and p < 0.05):
        txt += " 表明研报供需信号偏多时，次日上涨概率更高，因子具有一定预测价值。"
    elif p is not None and p >= 0.05:
        txt += " 但统计上不显著，预测能力有限，可能受研报滞后性、信息已被price-in 等因素影响。"
    return txt


def make_report(res: dict = None) -> str:
    if res is None:
        with open(config.F_RESULT_JSON, "r", encoding="utf-8") as f:
            res = json.load(f)

    figs = res.get("figs", {})

    def rel(p):  # 报告里用相对路径引用图片
        return os.path.relpath(p, config.REPORT_DIR).replace("\\", "/") if p else ""

    group_lines = "\n".join(
        f"| {k} | {v}% |" for k, v in res.get("group_return", {}).items()
    ) or "| - | 样本不足 |"

    md = f"""# 研报供需因子挖掘 · 分析报告

> 标的：**{config.STOCK_NAME}（{config.STOCK_CODE}）** ｜ 区间：{config.START_DATE}~{config.END_DATE}
> 数据源：东方财富（akshare）｜ 打分方式：{'大模型' if config.USE_LLM else '词典+规则法'}

## 一、研究框架
从个股研报中提取"供需"信号并量化为因子：
- **需求侧（利多）**：销量/动销/批价上行/提价/需求旺盛/库存去化/供不应求 等
- **供给侧（利空）**：扩产/产能投放/供给过剩/库存积压/降价/需求走弱 等
- 单篇净供需分 = 需求得分 − 供给得分，再乘以研报评级强度权重
- 日度因子 = 过去 {config.FACTOR_WINDOW} 个交易日研报得分的指数衰减加权（半衰期 {config.FACTOR_HALFLIFE} 日）

## 二、样本概况
- 交易日总数：{res.get('n_total_days')}
- 含研报信号的交易日：{res.get('n_active_days')}

## 三、因子走势 vs 股价
![因子vs股价]({rel(figs.get('factor_vs_price'))})

## 四、相关性分析
| 指标 | 全样本 | 仅含研报信号样本 |
|---|---|---|
| 样本数 | {res.get('all_n')} | {res.get('active_n')} |
| Pearson r | {res.get('all_pearson_r')} | {res.get('active_pearson_r')} |
| Pearson p | {res.get('all_pearson_p')} | {res.get('active_pearson_p')} |
| Spearman r | {res.get('all_spearman_r')} | {res.get('active_spearman_r')} |
| Spearman p | {res.get('all_spearman_p')} | {res.get('active_spearman_p')} |

滚动IC均值：{res.get('rolling_ic_mean')} ｜ IC_IR：{res.get('ic_ir')}

![散点]({rel(figs.get('scatter'))})

## 五、因子分组的次日平均收益
| 分组 | 次日平均收益 |
|---|---|
{group_lines}

![分组收益]({rel(figs.get('group'))})

## 六、因子择时策略 vs 买入持有
![累计净值]({rel(figs.get('cum_return'))})

## 七、结论
{_conclusion(res)}

## 八、局限与改进
- 东财研报接口默认仅含标题/评级，文本信息有限；可用 `--pdf` 解析全文提升信号质量。
- 研报发布存在滞后，且利好可能已被市场提前定价；可尝试预测 T+2~T+5 或事件窗口收益。
- 词典法依赖人工词表，建议用大模型（`--llm`）做更细粒度的供需语义打分并对比。
- 单只标的样本有限，可扩展到行业内多只标的做横截面 IC 检验。
"""
    out_path = os.path.join(config.REPORT_DIR, "analysis_report.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"[报告] 已生成 -> {out_path}")
    return out_path


if __name__ == "__main__":
    make_report()
