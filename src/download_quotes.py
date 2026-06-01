# -*- coding: utf-8 -*-
"""
步骤 4：下载个股行情（数据源：东财，经由 akshare）。

接口：akshare.stock_zh_a_hist(symbol, period="daily", start_date, end_date, adjust)
返回：日期/开盘/收盘/最高/最低/成交量/成交额/涨跌幅 等。
计算：当日收益率 ret、次日收益率 fwd_ret（= 次日收盘较当日收盘）。
"""
import sys
import os
import time
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


_COL_MAP = {
    "日期": "date", "开盘": "open", "收盘": "close", "最高": "high",
    "最低": "low", "成交量": "volume", "成交额": "amount",
    "涨跌幅": "pct_chg", "换手率": "turnover",
}

# 公开接口偶发连接中断/限流，每个数据源各做有限次重试
_MAX_RETRIES = 3
_RETRY_BACKOFF = 2  # 秒，按 backoff * 次数 递增等待


def _market_prefix(symbol: str) -> str:
    """给 6 位代码加交易所前缀：6/9 -> sh，0/3 -> sz，4/8 -> bj。"""
    s = str(symbol).strip()
    if s.startswith(("6", "9")):
        return "sh" + s
    if s.startswith(("4", "8")):
        return "bj" + s
    return "sz" + s


def _src_eastmoney(symbol, ak):
    return ak.stock_zh_a_hist(
        symbol=symbol, period="daily",
        start_date=config.START_DATE, end_date=config.END_DATE,
        adjust=config.ADJUST,
    )


def _src_tencent(symbol, ak):
    return ak.stock_zh_a_hist_tx(
        symbol=_market_prefix(symbol),
        start_date=config.START_DATE, end_date=config.END_DATE,
        adjust=config.ADJUST,
    )


def _src_sina(symbol, ak):
    return ak.stock_zh_a_daily(
        symbol=_market_prefix(symbol),
        start_date=config.START_DATE, end_date=config.END_DATE,
        adjust=config.ADJUST,
    )


# 数据源回退顺序：东财 -> 腾讯 -> 新浪（命中不同服务器，规避单一接口被限流/拦截）
_SOURCES = [
    ("东财 stock_zh_a_hist", _src_eastmoney),
    ("腾讯 stock_zh_a_hist_tx", _src_tencent),
    ("新浪 stock_zh_a_daily", _src_sina),
]


def fetch_quotes(symbol: str = config.STOCK_CODE) -> pd.DataFrame:
    import akshare as ak
    print(f"[行情] 拉取 symbol={symbol} | {config.START_DATE}~{config.END_DATE} "
          f"| adjust={config.ADJUST}")
    last_err = None
    for src_name, src_fn in _SOURCES:
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                print(f"[行情] 数据源[{src_name}] 第 {attempt}/{_MAX_RETRIES} 次 ...")
                df = src_fn(symbol, ak)
                if df is None or df.empty:
                    raise ValueError("接口返回空数据")
                print(f"[行情] 成功（{src_name}）：{len(df)} 个交易日，列：{list(df.columns)}")
                return df
            except Exception as e:  # noqa: BLE001 网络抖动/限流/空数据均重试
                last_err = e
                print(f"[行情] {src_name} 失败：{e}")
                if attempt < _MAX_RETRIES:
                    time.sleep(_RETRY_BACKOFF * attempt)
        print(f"[行情] 数据源[{src_name}] 已重试 {_MAX_RETRIES} 次仍失败，切换下一个源。")
    raise RuntimeError(
        f"全部数据源均下载失败（symbol={symbol}）：{last_err}。"
        "请检查网络/代理后重试。"
    ) from last_err


def run() -> pd.DataFrame:
    df = fetch_quotes(config.STOCK_CODE)
    df = df.rename(columns={k: v for k, v in _COL_MAP.items() if k in df.columns})
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # 当日收益率与次日收益率（核心：因子预测的是"次日"收益）
    df["ret"] = df["close"].pct_change()
    df["fwd_ret"] = df["close"].pct_change().shift(-1)  # t -> t+1 收益对齐到 t

    df.to_csv(config.F_QUOTES, index=False, encoding="utf-8-sig")
    print(f"[行情] 已保存 -> {config.F_QUOTES}（{len(df)} 行）")
    return df


if __name__ == "__main__":
    run()
