"""Indicador RET E REV (Retração e Reversão) — porta do script QSL/Quotex.

Normaliza cada candle em torno de uma média móvel da meia-faixa e
divide por um range adaptativo, gerando candles "normalizados" cuja
amplitude indica o quanto o preço se afastou da média recente. Quando
o high normalizado ultrapassa `ext_top` o indicador sinaliza PUT
(retração esperada); quando o low cai abaixo de `ext_bot`, CALL.

Compatível com a árvore atual: anexa colunas ao DataFrame e devolve.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def calcular_ret_rev(
    df: pd.DataFrame,
    length: int = 5,
    ext_top: float = 8.0,
    ext_bot: float = -8.0,
) -> pd.DataFrame:
    """Anexa colunas do indicador RET E REV ao DataFrame OHLC.

    Colunas adicionadas:
      - rr_open, rr_high, rr_low, rr_close   (candles normalizados)
      - rr_call (bool)  — low normalizado <= ext_bot
      - rr_put  (bool)  — high normalizado >= ext_top
      - rr_ext_top, rr_ext_bot               (limiares, para o gráfico)

    Mínimo de candles necessário: ~length*2 + 5 (para a SMA + shift(2)).
    Se não houver candles suficientes, devolve o DataFrame intacto.
    """
    if df.empty or len(df) < max(length * 2 + 5, 12):
        return df

    df = df.copy()
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    # Replica a lógica do script Quotex com length<=7 (varp=1):
    #   cdelta = |close - close[-1]|
    #   var0   = (cdelta > (high-low) ou high==low) ? cdelta : (high-low)
    #   lrange = sma(var0, 5)[shifted by 2]
    cdelta = (close - close.shift(1)).abs()
    range_hl = high - low
    var0 = pd.Series(
        np.where((cdelta > range_hl) | (high == low), cdelta, range_hl),
        index=df.index,
    )
    lrange = var0.rolling(5).mean().shift(2)
    # Evita divisão por zero/NaN
    lrange_safe = lrange.replace(0, np.nan)

    mba = ((high + low) / 2.0).rolling(length).mean()

    df["rr_open"] = (open_ - mba) / lrange_safe
    df["rr_high"] = (high - mba) / lrange_safe
    df["rr_low"] = (low - mba) / lrange_safe
    df["rr_close"] = (close - mba) / lrange_safe

    df["rr_put"] = df["rr_high"] >= ext_top
    df["rr_call"] = df["rr_low"] <= ext_bot
    df["rr_ext_top"] = ext_top
    df["rr_ext_bot"] = ext_bot

    return df
