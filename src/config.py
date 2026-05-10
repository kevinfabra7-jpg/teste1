"""Configurações centrais carregadas de variáveis de ambiente.

Toda configuração runtime do app passa por aqui. Use `carregar_config()`
no entry point e injete a instância nas camadas que precisarem.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()  # lê .env se existir no diretório de trabalho


@dataclass(frozen=True)
class Config:
    # Origem dos candles: "simulated" ou "quotex"
    data_source: str

    # Credenciais Quotex (use conta DEMO/PRACTICE)
    quotex_email: str
    quotex_password: str
    quotex_account_type: str

    # Mercado
    ativo_padrao: str
    timeframe_segundos: int
    max_candles: int

    # Indicadores
    rsi_periodo: int
    rsi_sobrecompra: float
    rsi_sobrevenda: float

    # Decisão
    threshold_confianca: float

    # Banca
    banca_inicial: float
    risco_por_operacao: float
    payout: float

    # RET E REV (mean-reversion)
    ret_rev_length: int
    ret_rev_ext_top: float
    ret_rev_ext_bot: float
    ret_rev_peso: float

    # ML (XGBoost)
    ml_enabled: bool
    ml_model_path: str
    ml_peso: float
    ml_prob_min: float
    ml_gate: bool


def carregar_config() -> Config:
    """Lê o ambiente e devolve uma instância imutável de Config."""
    return Config(
        data_source=os.getenv("DATA_SOURCE", "simulated").strip().lower(),
        quotex_email=os.getenv("QUOTEX_EMAIL", "").strip(),
        quotex_password=os.getenv("QUOTEX_PASSWORD", "").strip(),
        quotex_account_type=os.getenv("QUOTEX_ACCOUNT_TYPE", "PRACTICE").strip().upper(),
        ativo_padrao=os.getenv("ATIVO_PADRAO", "EURUSD_otc").strip(),
        timeframe_segundos=int(os.getenv("TIMEFRAME_SEGUNDOS", "60")),
        max_candles=int(os.getenv("MAX_CANDLES", "200")),
        rsi_periodo=int(os.getenv("RSI_PERIODO", "14")),
        rsi_sobrecompra=float(os.getenv("RSI_SOBRECOMPRA", "70")),
        rsi_sobrevenda=float(os.getenv("RSI_SOBREVENDA", "30")),
        threshold_confianca=float(os.getenv("THRESHOLD_CONFIANCA", "0.70")),
        banca_inicial=float(os.getenv("BANCA_INICIAL", "1000.0")),
        risco_por_operacao=float(os.getenv("RISCO_POR_OPERACAO", "0.02")),
        payout=float(os.getenv("PAYOUT", "0.85")),
        ret_rev_length=int(os.getenv("RET_REV_LENGTH", "5")),
        ret_rev_ext_top=float(os.getenv("RET_REV_EXT_TOP", "8")),
        ret_rev_ext_bot=float(os.getenv("RET_REV_EXT_BOT", "-8")),
        ret_rev_peso=float(os.getenv("RET_REV_PESO", "1.2")),
        ml_enabled=os.getenv("ML_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on"),
        ml_model_path=os.getenv("ML_MODEL_PATH", "data/ml_model.joblib").strip(),
        ml_peso=float(os.getenv("ML_PESO", "1.5")),
        ml_prob_min=float(os.getenv("ML_PROB_MIN", "0.60")),
        ml_gate=os.getenv("ML_GATE", "false").strip().lower() in ("1", "true", "yes", "on"),
    )
