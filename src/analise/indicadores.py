"""Cálculo de indicadores técnicos (RSI, MACD, EMAs) sobre OHLC.

Usa pandas-ta como camada de cálculo. Se a lib falhar (ex.: incompatibilidade
com numpy 2.x), cai num fallback puro em pandas — assim a Fase 1 nunca
fica refém de detalhes de empacotamento.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .ret_rev import calcular_ret_rev

try:
    import pandas_ta as ta  # type: ignore
    _TEM_PANDAS_TA = True
except Exception:  # pragma: no cover - depende do ambiente
    _TEM_PANDAS_TA = False


# ──────────────────────────────────────────────────────────────────
# Fallbacks puros em pandas — usados se pandas-ta não importar
# ──────────────────────────────────────────────────────────────────
def _ema(serie: pd.Series, periodo: int) -> pd.Series:
    return serie.ewm(span=periodo, adjust=False).mean()


def _rsi(close: pd.Series, periodo: int) -> pd.Series:
    delta = close.diff()
    ganho = delta.clip(lower=0.0)
    perda = (-delta).clip(lower=0.0)
    media_ganho = ganho.ewm(alpha=1 / periodo, adjust=False).mean()
    media_perda = perda.ewm(alpha=1 / periodo, adjust=False).mean()
    rs = media_ganho / media_perda.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd(
    close: pd.Series,
    rapida: int = 12,
    lenta: int = 26,
    sinal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    macd = _ema(close, rapida) - _ema(close, lenta)
    sig = _ema(macd, sinal)
    hist = macd - sig
    return macd, sig, hist


def _bollinger(close: pd.Series, periodo: int = 20, k: float = 2.0):
    sma = close.rolling(periodo).mean()
    std = close.rolling(periodo).std()
    return sma + k * std, sma, sma - k * std


def _stochastic(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k_periodo: int = 14,
    d_periodo: int = 3,
):
    ll = low.rolling(k_periodo).min()
    hh = high.rolling(k_periodo).max()
    rng = (hh - ll).replace(0, np.nan)
    k = (100.0 * (close - ll) / rng).astype(float)
    d = k.rolling(d_periodo).mean()
    return k, d


def _atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    periodo: int = 14,
) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / periodo, adjust=False).mean()


def calcular_indicadores(
    df: pd.DataFrame,
    rsi_periodo: int = 14,
    ema_curta: int = 9,
    ema_longa: int = 21,
    ret_rev_length: int = 5,
    ret_rev_ext_top: float = 8.0,
    ret_rev_ext_bot: float = -8.0,
) -> pd.DataFrame:
    """Anexa colunas de indicadores ao DataFrame OHLCV.

    Colunas adicionadas:
      - rsi
      - macd, macd_signal, macd_hist
      - ema_{curta}, ema_{longa}

    Se houver candles insuficientes, devolve o DataFrame original sem
    erro — a UI lida com colunas ausentes.
    """
    minimo = max(rsi_periodo, ema_longa, 26) + 5
    if df.empty or len(df) < minimo:
        return df

    df = df.copy()
    close = df["close"]

    if _TEM_PANDAS_TA:
        df["rsi"] = ta.rsi(close, length=rsi_periodo)
        macd_df = ta.macd(close)
        if macd_df is not None and not macd_df.empty:
            df["macd"] = macd_df.iloc[:, 0]
            df["macd_signal"] = macd_df.iloc[:, 2]
            df["macd_hist"] = macd_df.iloc[:, 1]
        df[f"ema_{ema_curta}"] = ta.ema(close, length=ema_curta)
        df[f"ema_{ema_longa}"] = ta.ema(close, length=ema_longa)
    else:
        df["rsi"] = _rsi(close, rsi_periodo)
        macd, sig, hist = _macd(close)
        df["macd"] = macd
        df["macd_signal"] = sig
        df["macd_hist"] = hist
        df[f"ema_{ema_curta}"] = _ema(close, ema_curta)
        df[f"ema_{ema_longa}"] = _ema(close, ema_longa)

    df = calcular_ret_rev(
        df,
        length=ret_rev_length,
        ext_top=ret_rev_ext_top,
        ext_bot=ret_rev_ext_bot,
    )

    # Bollinger Bands (20, 2)
    bb_up, bb_mid, bb_dn = _bollinger(close, 20, 2.0)
    df["bb_up"] = bb_up
    df["bb_mid"] = bb_mid
    df["bb_dn"] = bb_dn

    # Stochastic %K %D
    if "high" in df.columns and "low" in df.columns:
        k, d = _stochastic(df["high"], df["low"], close)
        df["stoch_k"] = k
        df["stoch_d"] = d

        # ATR
        df["atr"] = _atr(df["high"], df["low"], close)

    return df
