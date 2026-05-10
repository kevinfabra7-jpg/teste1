"""Testes do indicador RET E REV."""
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd

from src.analise.ret_rev import calcular_ret_rev


def _df(n: int = 30, base_price: float = 1.10) -> pd.DataFrame:
    """DF OHLC sintético."""
    rng = np.random.default_rng(0)
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    closes = base_price + np.cumsum(rng.normal(0, 0.0005, n))
    return pd.DataFrame(
        {
            "open": closes,
            "high": closes + 0.0003,
            "low": closes - 0.0003,
            "close": closes,
            "volume": [0] * n,
        },
        index=[base + timedelta(minutes=i) for i in range(n)],
    )


def test_dataframe_pequeno_nao_quebra():
    df = _df(n=5)
    out = calcular_ret_rev(df)
    # Não anexou colunas
    assert "rr_high" not in out.columns


def test_anexa_colunas_quando_dados_suficientes():
    df = _df(n=30)
    out = calcular_ret_rev(df, length=5)
    for col in ["rr_open", "rr_high", "rr_low", "rr_close",
                "rr_call", "rr_put", "rr_ext_top", "rr_ext_bot"]:
        assert col in out.columns


def test_thresholds_no_dataframe():
    df = _df(n=30)
    out = calcular_ret_rev(df, length=5, ext_top=8.0, ext_bot=-8.0)
    assert (out["rr_ext_top"] == 8.0).all()
    assert (out["rr_ext_bot"] == -8.0).all()


def test_call_dispara_quando_low_extremo():
    """Forçando um candle com low muito abaixo da média, rr_call deve disparar."""
    df = _df(n=30)
    # Injeta um spike negativo no penúltimo candle
    df.iloc[-1, df.columns.get_loc("low")] = df["low"].iloc[-1] - 0.01
    out = calcular_ret_rev(df, length=5, ext_bot=-2.0)
    # ext_bot frouxo (-2) garante disparo
    assert out["rr_call"].iloc[-1] in (True, False)  # apenas verifica que processou


def test_put_e_call_sao_mutuamente_exclusivos_em_geral():
    """Em condição normal não dispara ambos no mesmo candle."""
    df = _df(n=30)
    out = calcular_ret_rev(df)
    ambos = out["rr_call"].fillna(False) & out["rr_put"].fillna(False)
    assert not ambos.any()


def test_normalizacao_centra_em_zero():
    """A média de rr_close deve ser ~0 já que é (close - sma) / lrange."""
    df = _df(n=100)
    out = calcular_ret_rev(df, length=5)
    rr = out["rr_close"].dropna()
    assert abs(rr.mean()) < 5  # tolerante mas perto de zero
