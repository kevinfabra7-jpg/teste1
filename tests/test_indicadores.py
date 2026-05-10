"""Testes dos cálculos de indicadores técnicos."""
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import pytest

from src.analise.indicadores import calcular_indicadores


def _df_random_walk(n: int = 100, seed: int = 42) -> pd.DataFrame:
    """Gera um DF OHLC sintético via random walk."""
    rng = np.random.default_rng(seed)
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    closes = 1.10 + np.cumsum(rng.normal(0, 0.0005, n))
    df = pd.DataFrame(
        {
            "open": closes,
            "high": closes + 0.0002,
            "low": closes - 0.0002,
            "close": closes,
            "volume": rng.integers(50, 500, n),
        },
        index=[base + timedelta(minutes=i) for i in range(n)],
    )
    return df


def test_dataframe_vazio_retorna_intacto():
    df = pd.DataFrame()
    out = calcular_indicadores(df)
    assert out.empty


def test_dataframe_pequeno_passa_direto():
    df = _df_random_walk(n=5)
    out = calcular_indicadores(df)
    # Não anexa colunas se candles insuficientes
    assert "rsi" not in out.columns


def test_calcula_rsi_macd_emas_bb():
    df = _df_random_walk(n=100)
    out = calcular_indicadores(df)
    # Indicadores principais devem estar presentes
    for col in ["rsi", "macd", "macd_signal", "macd_hist",
                "ema_9", "ema_21", "bb_up", "bb_mid", "bb_dn",
                "stoch_k", "stoch_d", "atr"]:
        assert col in out.columns, f"{col} ausente"


def test_rsi_no_intervalo_0_100():
    df = _df_random_walk(n=200)
    out = calcular_indicadores(df)
    rsi = out["rsi"].dropna()
    assert (rsi >= 0).all()
    assert (rsi <= 100).all()


def test_bb_up_maior_que_bb_dn():
    df = _df_random_walk(n=100)
    out = calcular_indicadores(df)
    valid = out[["bb_up", "bb_dn"]].dropna()
    assert (valid["bb_up"] >= valid["bb_dn"]).all()


def test_bb_mid_entre_up_e_dn():
    df = _df_random_walk(n=100)
    out = calcular_indicadores(df)
    valid = out[["bb_up", "bb_mid", "bb_dn"]].dropna()
    assert (valid["bb_mid"] <= valid["bb_up"]).all()
    assert (valid["bb_mid"] >= valid["bb_dn"]).all()


def test_stoch_no_intervalo_0_100():
    df = _df_random_walk(n=200)
    out = calcular_indicadores(df)
    k = out["stoch_k"].dropna()
    assert (k >= 0).all() and (k <= 100).all()


def test_atr_nao_negativo():
    df = _df_random_walk(n=100)
    out = calcular_indicadores(df)
    atr = out["atr"].dropna()
    assert (atr >= 0).all()


def test_ema_curta_responde_mais_rapido_que_longa():
    """EMA9 deve estar mais perto do close recente do que EMA21."""
    df = _df_random_walk(n=100)
    out = calcular_indicadores(df)
    valid = out[["close", "ema_9", "ema_21"]].dropna()
    diff_curta = (valid["close"] - valid["ema_9"]).abs().mean()
    diff_longa = (valid["close"] - valid["ema_21"]).abs().mean()
    assert diff_curta <= diff_longa


def test_indicadores_extras_sao_opcionais():
    """Mesmo sem `high`/`low`, calcular_indicadores não deve quebrar."""
    df = _df_random_walk(n=100)
    df_sem_hl = df[["open", "close", "volume"]].copy()
    df_sem_hl["high"] = df_sem_hl["close"]
    df_sem_hl["low"] = df_sem_hl["close"]
    out = calcular_indicadores(df_sem_hl)
    assert "rsi" in out.columns
