"""Testes do MotorRegras com DataFrames sintéticos."""
from datetime import datetime, timezone, timedelta

import pandas as pd
import pytest

from src.decisao.motor_regras import Direcao, MotorRegras


def _df_ohlc(closes, **extras):
    """Constrói um DF OHLC com índice datetime + colunas de indicadores."""
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    idx = [base + timedelta(minutes=i) for i in range(len(closes))]
    df = pd.DataFrame(
        {
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [0] * len(closes),
        },
        index=idx,
    )
    for k, v in extras.items():
        df[k] = v
    return df


def test_dados_insuficientes_retorna_hold():
    motor = MotorRegras()
    df = _df_ohlc([1.0])
    s = motor.decidir(df)
    assert s.direcao == Direcao.HOLD


def test_rsi_sobrevenda_vota_call():
    motor = MotorRegras(rsi_sobrevenda=30, rsi_sobrecompra=70, threshold=0.4)
    df = _df_ohlc([1.0, 1.0], rsi=[50.0, 25.0])
    s = motor.decidir(df)
    assert s.direcao == Direcao.CALL
    assert any("sobrevenda" in m.lower() for m in s.motivos)


def test_rsi_sobrecompra_vota_put():
    motor = MotorRegras(rsi_sobrevenda=30, rsi_sobrecompra=70, threshold=0.4)
    df = _df_ohlc([1.0, 1.0], rsi=[50.0, 80.0])
    s = motor.decidir(df)
    assert s.direcao == Direcao.PUT


def test_macd_cruza_acima_vota_call():
    motor = MotorRegras(threshold=0.4)
    df = _df_ohlc(
        [1.0, 1.0],
        macd=[-0.1, 0.1],
        macd_signal=[0.0, 0.0],
    )
    s = motor.decidir(df)
    assert s.direcao == Direcao.CALL


def test_macd_cruza_abaixo_vota_put():
    motor = MotorRegras(threshold=0.4)
    df = _df_ohlc(
        [1.0, 1.0],
        macd=[0.1, -0.1],
        macd_signal=[0.0, 0.0],
    )
    s = motor.decidir(df)
    assert s.direcao == Direcao.PUT


def test_ret_rev_call_vota_call():
    motor = MotorRegras(threshold=0.4)
    df = _df_ohlc(
        [1.0, 1.0],
        rr_call=[False, True],
        rr_put=[False, False],
        rr_high=[5.0, 5.0],
        rr_low=[-5.0, -10.0],
        rr_ext_top=[8.0, 8.0],
        rr_ext_bot=[-8.0, -8.0],
    )
    s = motor.decidir(df)
    assert s.direcao == Direcao.CALL


def test_ret_rev_put_vota_put():
    motor = MotorRegras(threshold=0.4)
    df = _df_ohlc(
        [1.0, 1.0],
        rr_call=[False, False],
        rr_put=[False, True],
        rr_high=[5.0, 10.0],
        rr_low=[-5.0, -5.0],
        rr_ext_top=[8.0, 8.0],
        rr_ext_bot=[-8.0, -8.0],
    )
    s = motor.decidir(df)
    assert s.direcao == Direcao.PUT


def test_threshold_alto_segura_em_hold():
    """Apenas RSI vota — confiança = 1.0/peso_total = 1.0/1.0 = 100%
    mas se threshold é 1.01 (acima do max), nunca dispara."""
    motor = MotorRegras(threshold=1.01)
    df = _df_ohlc([1.0, 1.0], rsi=[50.0, 25.0])
    s = motor.decidir(df)
    assert s.direcao == Direcao.HOLD


def test_confluencia_dois_indicadores_dispara_threshold_baixo():
    motor = MotorRegras(threshold=0.5)
    df = _df_ohlc(
        [1.0, 1.0],
        rsi=[50.0, 25.0],          # vota CALL
        macd=[-0.1, 0.1],          # cruza acima → CALL
        macd_signal=[0.0, 0.0],
    )
    s = motor.decidir(df)
    assert s.direcao == Direcao.CALL
    assert s.confianca >= 0.5


def test_motivos_explicam_decisao():
    motor = MotorRegras(threshold=0.3)
    df = _df_ohlc([1.0, 1.0], rsi=[50.0, 25.0])
    s = motor.decidir(df)
    assert s.motivos
    assert isinstance(s.motivos[0], str)
