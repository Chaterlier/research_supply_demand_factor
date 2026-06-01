# -*- coding: utf-8 -*-
"""
一键跑通全流程：下载研报 -> 下载行情 -> 因子打分 -> 日度因子 -> 相关性分析 -> 生成报告。

用法：
  python run_all.py                 # 自动：检测到 DEEPSEEK_API_KEY 则用大模型，否则词典法
  python run_all.py --llm           # 强制使用大模型打分（需配置 DEEPSEEK_API_KEY 环境变量）
  python run_all.py --no-llm        # 强制使用词典法（即使配置了 API Key）
  python run_all.py --pdf           # 额外下载并解析研报 PDF 全文（较慢）
"""
import sys
import os
import argparse
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import config
from src import download_reports, download_quotes, factor_mining, correlation_analysis
from src.make_report import make_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", dest="use_llm", action="store_true", default=None,
                    help="强制使用大模型打分")
    ap.add_argument("--no-llm", dest="use_llm", action="store_false",
                    help="强制使用词典法打分")
    ap.add_argument("--pdf", action="store_true", help="下载解析PDF全文")
    args = ap.parse_args()

    # 未显式指定时回退到 config.USE_LLM（其会根据是否存在 API Key 自动判断）
    use_llm = config.USE_LLM if args.use_llm is None else args.use_llm

    print("=" * 60)
    print(f"研报供需因子挖掘 | {config.STOCK_NAME}({config.STOCK_CODE}) "
          f"| {config.START_DATE}~{config.END_DATE}")
    print(f"打分方式：{'大模型(' + config.LLM_MODEL + ')' if use_llm else '词典法'}")
    print("=" * 60)

    # 1+2 下载研报
    reports = download_reports.run(with_pdf=args.pdf)
    # 4 下载行情
    quotes = download_quotes.run()
    # 3 因子打分
    scored = factor_mining.score_reports(reports, use_llm=use_llm)
    factor_daily = factor_mining.build_daily_factor(scored, quotes["date"])
    # 5 相关性分析
    res = correlation_analysis.run(factor_daily, quotes)
    # 交付物 2：自动生成分析报告
    make_report(res)

    print("\n全流程完成。请查看：")
    print(f"  - 数据：{config.DATA_DIR}")
    print(f"  - 图表：{config.OUTPUT_DIR}")
    print(f"  - 报告：{os.path.join(config.REPORT_DIR, 'analysis_report.md')}")


if __name__ == "__main__":
    main()
