# -*- coding: utf-8 -*-
"""全局配置：标的、时间区间、路径、LLM 开关。"""
import os
from datetime import datetime, timedelta

# ============== 标的与时间区间 ==============
STOCK_CODE = "600519"      # 贵州茅台（沪深300成分股）
STOCK_NAME = "贵州茅台"

# 近一年区间（含端点），格式 YYYYMMDD
END_DATE = datetime.now().strftime("%Y%m%d")
START_DATE = (datetime.now() - timedelta(days=365)).strftime("%Y%m%d")

# 行情前向复权
ADJUST = "qfq"

# ============== 因子聚合参数 ==============
# 研报情绪的"半衰期"（交易日）：把过去若干天的研报得分按指数衰减加权到当日因子
FACTOR_HALFLIFE = 5
# 衰减窗口（交易日），超过该窗口的研报不再计入
FACTOR_WINDOW = 20
# 分组回测的分组数
N_GROUPS = 5

# ============== 大模型打分（可选）==============
# 兼容 OpenAI 协议的服务，例如 DeepSeek / 通义 / OpenAI。
# API Key 读取优先级：DEEPSEEK_API_KEY > LLM_API_KEY > OPENAI_API_KEY
LLM_API_KEY = (
    os.getenv("DEEPSEEK_API_KEY")
    or os.getenv("LLM_API_KEY")
    or os.getenv("OPENAI_API_KEY")
    or ""
).strip()
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat").strip()

# 是否使用 LLM 打分：可用 USE_LLM 环境变量强制开/关；
# 未显式设置时，检测到 API Key 即自动启用，否则回退词典法。
_use_llm_env = os.getenv("USE_LLM")
if _use_llm_env is not None:
    USE_LLM = _use_llm_env.strip().lower() in ("1", "true", "yes", "on")
else:
    USE_LLM = bool(LLM_API_KEY)

# ============== 路径 ==============
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
REPORT_DIR = os.path.join(BASE_DIR, "report")

for _d in (DATA_DIR, OUTPUT_DIR, REPORT_DIR):
    os.makedirs(_d, exist_ok=True)

# 文件名
F_REPORTS_RAW = os.path.join(DATA_DIR, "reports_raw.csv")
F_REPORTS_SCORED = os.path.join(DATA_DIR, "reports_scored.csv")
F_QUOTES = os.path.join(DATA_DIR, "quotes.csv")
F_FACTOR_DAILY = os.path.join(DATA_DIR, "factor_daily.csv")
F_MERGED = os.path.join(DATA_DIR, "merged.csv")
F_RESULT_JSON = os.path.join(OUTPUT_DIR, "result_summary.json")
