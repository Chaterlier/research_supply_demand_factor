# -*- coding: utf-8 -*-
"""
步骤 2：下载近一年个股研报（数据源：东方财富，经由 akshare）。

主要接口：akshare.stock_research_report_em(symbol=股票代码)
返回字段通常包含：报告名称、东财评级、机构、行业、日期、报告PDF链接 等。
本模块负责：拉取 -> 按时间区间过滤 -> 规范列名 -> 落盘 CSV。

注意：东财研报接口一般只返回报告标题/评级等元信息，不含全文。
      标题中常含"提价/动销/批价/需求旺盛/扩产"等供需关键词，足以做因子挖掘 Demo；
      若需全文，请见 parse_pdf() 的可选增强。
"""
import sys
import os
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# 统一列名映射（不同 akshare 版本列名可能略有差异）
_COL_MAP = {
    "报告名称": "title",
    "东财评级": "rating",
    "机构": "org",
    "行业": "industry",
    "日期": "date",
    "报告PDF链接": "pdf_url",
    "报告日期": "date",
    "评级": "rating",
}


def fetch_reports(symbol: str = config.STOCK_CODE) -> pd.DataFrame:
    """调用 akshare 拉取个股研报列表。"""
    import akshare as ak
    print(f"[研报] 调用 akshare.stock_research_report_em(symbol={symbol}) ...")
    df = ak.stock_research_report_em(symbol=symbol)
    print(f"[研报] 原始返回 {len(df)} 条，列：{list(df.columns)}")
    return df


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """规范列名、解析日期、去重。"""
    df = df.rename(columns={k: v for k, v in _COL_MAP.items() if k in df.columns})

    # 容错：确保关键列存在
    for col in ("title", "rating", "org", "date"):
        if col not in df.columns:
            df[col] = ""
    if "pdf_url" not in df.columns:
        df["pdf_url"] = ""

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["title"] = df["title"].fillna("").astype(str)
    df["rating"] = df["rating"].fillna("").astype(str)
    df["org"] = df["org"].fillna("").astype(str)

    # 去重：同一天同机构同标题视为重复
    df = df.drop_duplicates(subset=["date", "org", "title"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def filter_by_date(df: pd.DataFrame,
                   start: str = config.START_DATE,
                   end: str = config.END_DATE) -> pd.DataFrame:
    s = pd.to_datetime(start)
    e = pd.to_datetime(end)
    out = df[(df["date"] >= s) & (df["date"] <= e)].copy()
    print(f"[研报] 区间 {start}~{end} 内共 {len(out)} 条研报")
    return out


def parse_pdf(pdf_url: str, max_chars: int = 4000) -> str:
    """可选增强：下载并解析研报 PDF 全文（前 max_chars 字）。失败返回空串。"""
    try:
        import requests
        import pdfplumber
        import io
        r = requests.get(pdf_url, timeout=30,
                         headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        text = []
        with pdfplumber.open(io.BytesIO(r.content)) as pdf:
            for page in pdf.pages:
                text.append(page.extract_text() or "")
                if sum(len(t) for t in text) > max_chars:
                    break
        return "".join(text)[:max_chars]
    except Exception as e:  # noqa
        print(f"[研报] PDF 解析失败 {pdf_url}: {e}")
        return ""


def run(with_pdf: bool = False) -> pd.DataFrame:
    raw = fetch_reports(config.STOCK_CODE)
    df = normalize(raw)
    df = filter_by_date(df)

    if with_pdf:
        from tqdm import tqdm
        print("[研报] 下载并解析 PDF 全文（可能较慢）...")
        df["fulltext"] = [parse_pdf(u) if u else "" for u in tqdm(df["pdf_url"])]
    else:
        df["fulltext"] = ""

    # 用于因子挖掘的文本：标题（+评级），如有全文则拼接
    df["text"] = (df["title"] + " " + df["fulltext"]).str.strip()

    df.to_csv(config.F_REPORTS_RAW, index=False, encoding="utf-8-sig")
    print(f"[研报] 已保存 -> {config.F_REPORTS_RAW}（{len(df)} 条）")
    return df


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--pdf", action="store_true", help="同时下载解析PDF全文")
    args = p.parse_args()
    run(with_pdf=args.pdf)
