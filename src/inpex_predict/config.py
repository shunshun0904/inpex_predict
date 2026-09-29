"""Constants and per-frequency defaults."""

from __future__ import annotations

from dataclasses import dataclass

INPEX_CODE = "1605"

# FRED series ids (daily, New York dated).
#   DCOILBRENTEU: Crude Oil Prices, Brent - Europe (USD/bbl, EIA)
#   DCOILWTICO:   Crude Oil Prices, WTI - Cushing, Oklahoma (USD/bbl, EIA)
#   DEXJPUS:      Japanese Yen to U.S. Dollar Spot Exchange Rate (JPY per USD, noon buying rate in NY)
FRED_SERIES = {
    "brent": "DCOILBRENTEU",
    "wti": "DCOILWTICO",
    "usdjpy": "DEXJPUS",
}

# Column names used throughout the package.
PRICE = "price"
LOG_PRICE = "log_price"
OIL = "oil"
USDJPY = "usdjpy"
BPS = "bps"
FWD_EPS = "fwd_eps"

# Anchors: the fundamental that the valuation multiple is measured against.
#   none -> log price itself is explained by oil / FX
#   bps  -> log(price / BPS)  = log PBR is explained by oil / FX
#   eps  -> log(price / forecast EPS) = log forward PER is explained by oil / FX
ANCHORS = ("none", "bps", "eps")
ANCHOR_LABELS_JA = {
    "none": "原油・ドル円のみ",
    "bps": "BPS基準（PBRモデル）",
    "eps": "予想EPS基準（PERモデル）",
}


@dataclass(frozen=True)
class FreqDefaults:
    refit_every: int  # re-estimate parameters every N periods in the backtest
    min_train: int  # first estimation window length (periods)
    horizons: tuple[int, ...]  # forecast horizons (periods)
    label_ja: str
    unit_ja: str


FREQ_DEFAULTS = {
    "D": FreqDefaults(refit_every=63, min_train=500, horizons=(1, 5, 20, 60), label_ja="日次", unit_ja="営業日"),
    "W": FreqDefaults(refit_every=13, min_train=104, horizons=(1, 4, 13), label_ja="週次", unit_ja="週"),
    "M": FreqDefaults(refit_every=3, min_train=36, horizons=(1, 3, 6), label_ja="月次", unit_ja="か月"),
}
