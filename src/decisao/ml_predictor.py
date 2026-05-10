"""Preditor ML (XGBoost) — Regra 5 do MotorRegras.

Carrega um modelo treinado (`data/ml_model.joblib`) e produz uma probabilidade
de CALL_win para o último candle. A integração no motor é opcional: se o
arquivo não existir, `MLPredictor.disponivel` fica `False` e o motor pula.

Features usadas (mesma ordem do treino — ver `train_ml.py`):
  rsi, macd, macd_signal, macd_diff,
  ema_9, ema_21, ema_diff, ema_ratio,
  rr_high, rr_low, rr_close, rr_range,
  body, range_hl, body_ratio,
  rsi_dist_50, macd_hist
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import joblib  # type: ignore
    _TEM_JOBLIB = True
except Exception:  # pragma: no cover
    _TEM_JOBLIB = False


FEATURES: List[str] = [
    "rsi",
    "macd",
    "macd_signal",
    "macd_diff",
    "ema_9",
    "ema_21",
    "ema_diff",
    "ema_ratio",
    "rr_high",
    "rr_low",
    "rr_close",
    "rr_range",
    "body",
    "range_hl",
    "body_ratio",
    "rsi_dist_50",
    "macd_hist",
]


def extrair_features(linha: pd.Series) -> Optional[np.ndarray]:
    """Extrai vetor de features de uma linha do DataFrame de indicadores.

    Retorna None se algum dos campos essenciais (rsi/macd/ema) estiver NaN —
    o caller decide se trata como HOLD ou pula.
    """
    def get(col: str) -> Optional[float]:
        v = linha.get(col) if hasattr(linha, "get") else None
        if v is None or pd.isna(v):
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    rsi = get("rsi")
    macd = get("macd")
    macd_signal = get("macd_signal")
    ema_9 = get("ema_9")
    ema_21 = get("ema_21")
    if None in (rsi, macd, macd_signal, ema_9, ema_21):
        return None

    open_v = get("open") or 0.0
    close = get("close") or 0.0
    high = get("high") or 0.0
    low = get("low") or 0.0

    rr_high = get("rr_high") or 0.0
    rr_low = get("rr_low") or 0.0
    rr_close = get("rr_close") or 0.0

    macd_diff = macd - macd_signal
    ema_diff = ema_9 - ema_21
    ema_ratio = (ema_9 / ema_21) if ema_21 else 1.0
    rr_range = rr_high - rr_low
    body = close - open_v
    range_hl = high - low
    body_ratio = (body / range_hl) if range_hl else 0.0
    rsi_dist_50 = rsi - 50.0
    # macd_hist é opcional no logger — calcula a partir de macd-signal se ausente
    macd_hist = get("macd_hist")
    if macd_hist is None:
        macd_hist = macd_diff

    return np.array(
        [
            rsi,
            macd,
            macd_signal,
            macd_diff,
            ema_9,
            ema_21,
            ema_diff,
            ema_ratio,
            rr_high,
            rr_low,
            rr_close,
            rr_range,
            body,
            range_hl,
            body_ratio,
            rsi_dist_50,
            macd_hist,
        ],
        dtype=np.float64,
    )


class MLPredictor:
    """Wrapper sobre o modelo XGBoost serializado."""

    def __init__(self, model_path: Path = Path("data/ml_model.joblib")):
        self.model_path = model_path
        self._model = None
        self._meta: dict = {}
        if _TEM_JOBLIB and model_path.exists():
            try:
                payload = joblib.load(model_path)
                if isinstance(payload, dict) and "model" in payload:
                    self._model = payload["model"]
                    self._meta = payload.get("meta", {})
                else:
                    self._model = payload
            except Exception:
                self._model = None

    @property
    def disponivel(self) -> bool:
        return self._model is not None

    @property
    def meta(self) -> dict:
        return dict(self._meta)

    def prever_call(self, df: pd.DataFrame) -> Optional[Tuple[float, float]]:
        """Devolve (prob_call, prob_put) com base no ÚLTIMO candle do df.

        Retorna None se o modelo não está disponível ou as features estão
        incompletas.
        """
        if not self.disponivel or df.empty:
            return None
        feats = extrair_features(df.iloc[-1])
        if feats is None:
            return None
        x = feats.reshape(1, -1)
        try:
            proba = self._model.predict_proba(x)[0]
        except Exception:
            return None
        # Convenção: classe 1 = CALL_win, classe 0 = PUT_win
        prob_call = float(proba[1]) if len(proba) > 1 else float(proba[0])
        return prob_call, 1.0 - prob_call
