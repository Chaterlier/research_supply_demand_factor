# -*- coding: utf-8 -*-
"""
步骤 3：AI 挖掘"供需"因子，把研报文本转化为数值打分。

分析框架（供需视角）
--------------------------------
把每篇研报对标的基本面的描述拆成两个相反方向：
  · 需求侧（demand，利多）：销量/动销/批价上行/提价/需求旺盛/订单饱满/库存去化/供不应求 ...
  · 供给侧（supply，利空或中性偏空）：扩产/产能投放/新增供给/库存积压/降价/去库存压力 ...
单篇研报净供需分:
  raw_score = demand_score - supply_score
再用"研报评级"作为强度权重（买入/强烈推荐权重高，减持为负向）:
  report_score = raw_score * rating_weight

两种打分路径
--------------------------------
1) 词典 + 规则法 score_text_lexicon()：离线、零成本、可复现（默认）。
2) 大模型法 score_text_llm()：调用 OpenAI 协议接口，让 LLM 直接输出
   demand/supply/net 三个分值（见 prompts/supply_demand_prompt.md）。

日度因子聚合 build_daily_factor()
--------------------------------
研报是离散事件，股票每个交易日都需要一个因子值。做法：
  当日因子 = 过去 FACTOR_WINDOW 个交易日内所有研报得分的指数衰减加权和，
  半衰期 FACTOR_HALFLIFE（情绪随时间衰减）。
"""
import sys
import os
import re
import math
import json
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ============================================================
# 供需词典（权重越大表示信号越强）
# ============================================================
DEMAND_LEXICON = {
    # 量价/动销
    "供不应求": 3, "需求旺盛": 3, "需求强劲": 3, "需求超预期": 3,
    "动销良好": 2, "动销加速": 2, "动销向好": 2, "动销改善": 2,
    "批价上行": 3, "批价回升": 3, "批价上涨": 3, "价格上涨": 2,
    "提价": 3, "涨价": 2, "量价齐升": 3,
    "销量增长": 2, "销量提升": 2, "放量": 2, "订单饱满": 2, "订单充足": 2,
    "供给紧张": 2, "去库存": 2, "库存去化": 2, "库存下降": 2, "低库存": 2,
    "需求回暖": 2, "需求复苏": 2, "景气上行": 2, "高景气": 2,
    "产能利用率提升": 2, "满产": 2, "供需改善": 3, "供需向好": 3, "紧平衡": 2,
    "渠道补库": 2, "回款良好": 1, "预收款增长": 1,
}

SUPPLY_LEXICON = {
    # 供给放量/价格下行/库存积压（多为利空）
    "扩产": 2, "产能扩张": 2, "新增产能": 2, "产能投放": 2, "产能过剩": 3,
    "供给增加": 2, "供给放量": 2, "供给过剩": 3, "供给冲击": 2,
    "库存积压": 3, "库存高企": 3, "高库存": 2, "累库": 2, "库存上升": 2,
    "降价": 2, "价格下跌": 2, "批价下行": 3, "批价回落": 3, "降价促销": 2,
    "需求疲软": 3, "需求走弱": 3, "需求下滑": 3, "需求不及预期": 3,
    "动销放缓": 2, "动销疲软": 2, "动销不及预期": 2,
    "景气下行": 2, "去化压力": 2, "供需恶化": 3, "供过于求": 3,
    "终端遇冷": 2, "渠道库存高": 2,
}

# 评级 -> 强度权重（情绪方向 × 强度）
RATING_WEIGHT = {
    "买入": 1.3, "强烈推荐": 1.4, "强推": 1.4, "推荐": 1.2,
    "增持": 1.1, "审慎增持": 1.05, "谨慎增持": 1.05, "优于大市": 1.1,
    "持有": 1.0, "中性": 1.0, "观望": 1.0, "": 1.0,
    "减持": 0.7, "卖出": 0.6, "弱于大市": 0.8,
}


def rating_weight(rating: str) -> float:
    rating = (rating or "").strip()
    for k, w in RATING_WEIGHT.items():
        if k and k in rating:
            return w
    return 1.0


# ============================================================
# 路径 1：词典 + 规则打分
# ============================================================
def _count_hits(text: str, lexicon: dict) -> float:
    score = 0.0
    for word, w in lexicon.items():
        n = text.count(word)
        if n:
            score += w * n
    return score


def score_text_lexicon(text: str) -> dict:
    """返回 demand/supply/net 三个分值（未乘评级权重）。"""
    text = text or ""
    # 简单否定处理：把"需求不旺/没有提价"等出现"不/未/无"紧邻关键词的情况减弱
    demand = _count_hits(text, DEMAND_LEXICON)
    supply = _count_hits(text, SUPPLY_LEXICON)

    # 否定词修正：关键词前 2 字内出现否定词，则该方向打折
    neg = len(re.findall(r"(不|未|无|没有|难以)", text))
    if neg:
        demand *= max(0.5, 1 - 0.1 * neg)

    return {"demand": demand, "supply": supply, "net": demand - supply}


# ============================================================
# 路径 2：大模型打分（可选）
# ============================================================
def score_text_llm(text: str) -> dict:
    """用 LLM 输出 demand/supply/net（-5~5）。失败时回退词典法。"""
    if not config.LLM_API_KEY:
        return score_text_lexicon(text)
    try:
        from openai import OpenAI
        client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)
        prompt_path = os.path.join(config.BASE_DIR, "prompts", "supply_demand_prompt.md")
        with open(prompt_path, "r", encoding="utf-8") as f:
            system_prompt = f.read()
        resp = client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"研报内容：\n{text[:3000]}"},
            ],
            temperature=0.0,
        )
        content = resp.choices[0].message.content
        m = re.search(r"\{.*\}", content, re.S)
        data = json.loads(m.group(0))
        return {
            "demand": float(data.get("demand", 0)),
            "supply": float(data.get("supply", 0)),
            "net": float(data.get("net", data.get("demand", 0) - data.get("supply", 0))),
        }
    except Exception as e:  # noqa
        print(f"[因子] LLM 打分失败，回退词典法：{e}")
        return score_text_lexicon(text)


# ============================================================
# 主流程：对每篇研报打分
# ============================================================
def score_reports(df: pd.DataFrame, use_llm: bool = None) -> pd.DataFrame:
    if use_llm is None:
        use_llm = config.USE_LLM
    if use_llm and not config.LLM_API_KEY:
        print("[因子] 已请求 LLM 打分，但未检测到 API Key"
              "（请配置 DEEPSEEK_API_KEY 环境变量），本次回退词典法。")
        use_llm = False
    scorer = score_text_llm if use_llm else score_text_lexicon
    print(f"[因子] 打分方式：{'LLM(' + config.LLM_MODEL + ')' if use_llm else '词典法'}，共 {len(df)} 篇")

    rows = []
    for _, r in df.iterrows():
        s = scorer(r.get("text", "") or r.get("title", ""))
        w = rating_weight(r.get("rating", ""))
        rows.append({
            "demand": s["demand"],
            "supply": s["supply"],
            "net": s["net"],
            "rating_w": w,
            "report_score": s["net"] * w,
        })
    scored = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    scored.to_csv(config.F_REPORTS_SCORED, index=False, encoding="utf-8-sig")
    print(f"[因子] 单篇打分已保存 -> {config.F_REPORTS_SCORED}")
    return scored


# ============================================================
# 日度因子：指数衰减加权聚合到交易日
# ============================================================
def build_daily_factor(scored: pd.DataFrame, trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """
    trading_days：行情交易日序列（用于对齐）。
    当日因子 = sum_i report_score_i * 0.5**(Δ交易日 / halflife)，Δ在窗口内。
    同时输出当日新发研报得分(raw)与研报数量。
    """
    scored = scored.copy()
    scored["date"] = pd.to_datetime(scored["date"])
    trading_days = pd.DatetimeIndex(sorted(pd.to_datetime(trading_days)))

    # 把每篇研报对齐到"发布日当天或之后最近的交易日"
    def to_trade_day(d):
        idx = trading_days.searchsorted(d, side="left")
        return trading_days[idx] if idx < len(trading_days) else pd.NaT
    scored["trade_day"] = scored["date"].apply(to_trade_day)
    scored = scored.dropna(subset=["trade_day"])

    # 当日原始得分（当天新发研报得分之和）与研报数
    daily_raw = scored.groupby("trade_day").agg(
        score_raw=("report_score", "sum"),
        n_report=("report_score", "size"),
        demand_raw=("demand", "sum"),
        supply_raw=("supply", "sum"),
    )

    pos = {d: i for i, d in enumerate(trading_days)}
    halflife = config.FACTOR_HALFLIFE
    window = config.FACTOR_WINDOW

    factor_vals, n_active = [], []
    for d in trading_days:
        di = pos[d]
        acc, cnt = 0.0, 0
        # 取窗口内的研报交易日
        sub = daily_raw.loc[(daily_raw.index <= d)]
        sub = sub[sub.index >= trading_days[max(0, di - window)]]
        for td, row in sub.iterrows():
            delta = di - pos[td]
            decay = 0.5 ** (delta / halflife)
            acc += row["score_raw"] * decay
            cnt += row["n_report"]
        factor_vals.append(acc)
        n_active.append(cnt)

    out = pd.DataFrame({
        "date": trading_days,
        "factor": factor_vals,         # 指数衰减加权后的供需因子
        "n_active": n_active,          # 窗口内研报数
    }).set_index("date")
    out = out.join(daily_raw[["score_raw", "n_report", "demand_raw", "supply_raw"]], how="left")
    out[["score_raw", "n_report", "demand_raw", "supply_raw"]] = \
        out[["score_raw", "n_report", "demand_raw", "supply_raw"]].fillna(0)
    out = out.reset_index()

    out.to_csv(config.F_FACTOR_DAILY, index=False, encoding="utf-8-sig")
    print(f"[因子] 日度因子已保存 -> {config.F_FACTOR_DAILY}（{len(out)} 个交易日）")
    return out


if __name__ == "__main__":
    # 单测：用已下载的研报与行情构建日度因子
    reports = pd.read_csv(config.F_REPORTS_RAW)
    quotes = pd.read_csv(config.F_QUOTES, parse_dates=["date"])
    scored = score_reports(reports)
    build_daily_factor(scored, quotes["date"])
