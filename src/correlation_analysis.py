# -*- coding: utf-8 -*-
"""
步骤 5：相关性分析 —— 供需因子 vs 次日收益率。

产出：
  1) 因子走势 vs 股价图（双轴时间序列）           output/fig1_factor_vs_price.png
  2) 因子 vs 次日收益率散点 + 回归线               output/fig2_scatter.png
  3) 因子分组的次日平均收益（单调性检验）           output/fig3_group_return.png
  4) 多空组合累计净值曲线                          output/fig4_cum_return.png
指标：Pearson / Spearman 相关系数及 p 值、IC、IC_IR、分组单调性。
结果汇总写入 output/result_summary.json，供报告引用。
"""
import sys
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 中文显示
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def merge_data(factor_daily: pd.DataFrame, quotes: pd.DataFrame) -> pd.DataFrame:
    f = factor_daily.copy()
    q = quotes.copy()
    f["date"] = pd.to_datetime(f["date"])
    q["date"] = pd.to_datetime(q["date"])
    m = pd.merge(f, q[["date", "close", "ret", "fwd_ret"]], on="date", how="inner")
    m = m.sort_values("date").reset_index(drop=True)
    m.to_csv(config.F_MERGED, index=False, encoding="utf-8-sig")
    return m


def compute_stats(m: pd.DataFrame) -> dict:
    """相关性 / IC 指标。仅在有研报信号（factor 非全 0）的样本上更稳健，
    但默认对全样本计算，另给出仅活跃样本的结果。"""
    d = m.dropna(subset=["factor", "fwd_ret"]).copy()

    def corr_block(df, tag):
        if len(df) < 5 or df["factor"].std() == 0:
            return {f"{tag}_n": len(df)}
        pear_r, pear_p = stats.pearsonr(df["factor"], df["fwd_ret"])
        spear_r, spear_p = stats.spearmanr(df["factor"], df["fwd_ret"])
        return {
            f"{tag}_n": len(df),
            f"{tag}_pearson_r": round(float(pear_r), 4),
            f"{tag}_pearson_p": round(float(pear_p), 4),
            f"{tag}_spearman_r": round(float(spear_r), 4),
            f"{tag}_spearman_p": round(float(spear_p), 4),
        }

    res = {}
    res.update(corr_block(d, "all"))
    # 仅在窗口内有研报的活跃样本
    active = d[d["n_active"] > 0]
    res.update(corr_block(active, "active"))

    # 滚动 IC（20日 Spearman）-> IC 均值 / IR
    if len(d) >= 25 and d["factor"].std() > 0:
        roll = []
        win = 20
        for i in range(win, len(d) + 1):
            seg = d.iloc[i - win:i]
            if seg["factor"].std() > 0:
                ic, _ = stats.spearmanr(seg["factor"], seg["fwd_ret"])
                roll.append(ic)
        roll = np.array([x for x in roll if not np.isnan(x)])
        if len(roll):
            res["rolling_ic_mean"] = round(float(roll.mean()), 4)
            res["rolling_ic_std"] = round(float(roll.std()), 4)
            res["ic_ir"] = round(float(roll.mean() / roll.std()), 4) if roll.std() else None
    return res


def group_analysis(m: pd.DataFrame, n_groups: int = config.N_GROUPS) -> pd.DataFrame:
    d = m.dropna(subset=["factor", "fwd_ret"]).copy()
    d = d[d["factor"] != 0]  # 仅对有信号的日子分组更有意义
    if len(d) < n_groups * 2 or d["factor"].std() == 0:
        return pd.DataFrame()
    try:
        d["grp"] = pd.qcut(d["factor"].rank(method="first"), n_groups,
                           labels=[f"G{i+1}" for i in range(n_groups)])
    except ValueError:
        return pd.DataFrame()
    g = d.groupby("grp", observed=True)["fwd_ret"].agg(["mean", "count"])
    return g


def _plot_factor_vs_price(m: pd.DataFrame, path: str):
    fig, ax1 = plt.subplots(figsize=(12, 5))
    ax1.plot(m["date"], m["close"], color="#d62728", label="收盘价")
    ax1.set_ylabel("收盘价", color="#d62728")
    ax1.tick_params(axis="y", labelcolor="#d62728")
    ax2 = ax1.twinx()
    ax2.plot(m["date"], m["factor"], color="#1f77b4", alpha=0.8, label="供需因子")
    ax2.axhline(0, color="gray", lw=0.6, ls="--")
    ax2.set_ylabel("供需因子（衰减加权）", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")
    plt.title(f"{config.STOCK_NAME}({config.STOCK_CODE}) 供需因子走势 vs 股价")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_scatter(m: pd.DataFrame, path: str):
    d = m.dropna(subset=["factor", "fwd_ret"])
    d = d[d["factor"] != 0]
    if len(d) < 3:
        return
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(d["factor"], d["fwd_ret"] * 100, alpha=0.5, s=20)
    if d["factor"].std() > 0:
        b, a = np.polyfit(d["factor"], d["fwd_ret"] * 100, 1)
        xs = np.linspace(d["factor"].min(), d["factor"].max(), 50)
        ax.plot(xs, b * xs + a, color="red", lw=1.5, label=f"拟合: y={b:.3f}x+{a:.3f}")
        ax.legend()
    ax.axhline(0, color="gray", lw=0.6, ls="--")
    ax.axvline(0, color="gray", lw=0.6, ls="--")
    ax.set_xlabel("供需因子")
    ax.set_ylabel("次日收益率 (%)")
    ax.set_title("供需因子 vs 次日收益率")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_group(g: pd.DataFrame, path: str):
    if g.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(g.index.astype(str), g["mean"] * 100, color="#2ca02c", alpha=0.8)
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xlabel("供需因子分组（G1 最低 -> G5 最高）")
    ax.set_ylabel("次日平均收益率 (%)")
    ax.set_title("因子分组的次日平均收益（单调性）")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_cum_return(m: pd.DataFrame, path: str):
    """根据因子符号做多空：factor>0 做多次日，factor<0 做空次日，画累计净值。"""
    d = m.dropna(subset=["factor", "fwd_ret"]).copy()
    d["pos"] = np.sign(d["factor"])
    d["strat_ret"] = d["pos"] * d["fwd_ret"]
    d["cum_strat"] = (1 + d["strat_ret"].fillna(0)).cumprod()
    d["cum_bh"] = (1 + d["fwd_ret"].fillna(0)).cumprod()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(d["date"], d["cum_strat"], label="供需因子择时（多空）", color="#1f77b4")
    ax.plot(d["date"], d["cum_bh"], label="买入持有", color="#d62728", alpha=0.7)
    ax.set_ylabel("累计净值")
    ax.set_title("供需因子择时策略 vs 买入持有")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(factor_daily: pd.DataFrame = None, quotes: pd.DataFrame = None) -> dict:
    if factor_daily is None:
        factor_daily = pd.read_csv(config.F_FACTOR_DAILY)
    if quotes is None:
        quotes = pd.read_csv(config.F_QUOTES, parse_dates=["date"])

    m = merge_data(factor_daily, quotes)
    res = compute_stats(m)
    g = group_analysis(m)

    # 画图
    f1 = os.path.join(config.OUTPUT_DIR, "fig1_factor_vs_price.png")
    f2 = os.path.join(config.OUTPUT_DIR, "fig2_scatter.png")
    f3 = os.path.join(config.OUTPUT_DIR, "fig3_group_return.png")
    f4 = os.path.join(config.OUTPUT_DIR, "fig4_cum_return.png")
    _plot_factor_vs_price(m, f1)
    _plot_scatter(m, f2)
    _plot_group(g, f3)
    _plot_cum_return(m, f4)

    res["group_return"] = (g["mean"] * 100).round(4).to_dict() if not g.empty else {}
    res["n_total_days"] = int(len(m))
    res["n_active_days"] = int((m["n_active"] > 0).sum())
    res["figs"] = {"factor_vs_price": f1, "scatter": f2, "group": f3, "cum_return": f4}

    with open(config.F_RESULT_JSON, "w", encoding="utf-8") as fp:
        json.dump(res, fp, ensure_ascii=False, indent=2)
    print(f"[相关性] 结果已保存 -> {config.F_RESULT_JSON}")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return res


if __name__ == "__main__":
    run()
