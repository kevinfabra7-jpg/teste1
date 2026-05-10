"""Logger de candles finalizados para auto-tuning de pesos do motor.

Cada candle FECHADO é gravado uma vez em JSONL com:
- timestamp, OHLC do candle
- valores brutos dos indicadores (rsi, macd, macd_signal, ema_*, rr_*)
- sinal do motor (direcao, confiança)
- outcome real medido na vela seguinte (CALL_win se close_n+1 > close_n,
  PUT_win se close_n+1 < close_n, DOJI se igual)

A ideia: o tuner reconstrói cada candle como DataFrame de 2 linhas
(ant, ult), aplica `MotorRegras.decidir()` com pesos diferentes, e
compara contra o outcome para escolher o melhor combo.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from ..decisao.motor_regras import Sinal


_HISTORICO_PATH = Path("data/historico_candles.jsonl")


class HistoricoLogger:
    """Append-only JSONL de candles fechados + sinal + outcome."""

    def __init__(self, caminho: Path = _HISTORICO_PATH):
        self.caminho = caminho
        self.caminho.parent.mkdir(parents=True, exist_ok=True)
        self._ultimo_ts_gravado: Optional[datetime] = None
        # Buffer da vela "anterior" pra calcular outcome quando uma nova vela
        # estabelece o close seguinte.
        self._candle_pendente: Optional[Dict[str, Any]] = None

    def registrar(self, df: pd.DataFrame, sinal: Sinal) -> None:
        """Chamado a cada snapshot. Detecta candles novos (timestamp diferente
        do último gravado) e grava o candle ANTERIOR junto com o outcome
        determinado pelo close do novo.
        """
        if df.empty or len(df) < 2:
            return

        ult = df.iloc[-1]
        ts = ult.name if isinstance(ult.name, datetime) else None
        if ts is None:
            return

        # Esperamos um novo timestamp pra fechar o candle pendente
        if self._candle_pendente is not None:
            ts_pendente_iso = self._candle_pendente["ts"]
            if str(ts) != ts_pendente_iso:
                # O candle anterior agora está fechado — calcula outcome
                close_pendente = self._candle_pendente["close"]
                close_atual = float(ult["close"])
                if close_atual > close_pendente:
                    outcome = "CALL_win"
                elif close_atual < close_pendente:
                    outcome = "PUT_win"
                else:
                    outcome = "DOJI"
                self._candle_pendente["outcome"] = outcome
                self._gravar(self._candle_pendente)
                self._candle_pendente = None

        # Bufferiza o candle atual como pendente (será gravado na próxima vela)
        if self._ultimo_ts_gravado != ts:
            self._candle_pendente = self._snapshot_candle(df, sinal)
            self._ultimo_ts_gravado = ts

    def _snapshot_candle(self, df: pd.DataFrame, sinal: Sinal) -> Dict[str, Any]:
        ult = df.iloc[-1]
        ant = df.iloc[-2]
        ts = ult.name

        def get(row, col):
            v = row.get(col) if hasattr(row, "get") else None
            if v is None or pd.isna(v):
                return None
            try:
                return float(v)
            except (TypeError, ValueError):
                return v

        return {
            "ts": str(ts),
            "open": get(ult, "open"),
            "high": get(ult, "high"),
            "low": get(ult, "low"),
            "close": get(ult, "close"),
            "volume": get(ult, "volume"),
            # Indicadores do candle atual
            "rsi": get(ult, "rsi"),
            "macd": get(ult, "macd"),
            "macd_signal": get(ult, "macd_signal"),
            "macd_hist": get(ult, "macd_hist"),
            "ema_9": get(ult, "ema_9"),
            "ema_21": get(ult, "ema_21"),
            "rr_call": bool(ult.get("rr_call", False)),
            "rr_put": bool(ult.get("rr_put", False)),
            "rr_high": get(ult, "rr_high"),
            "rr_low": get(ult, "rr_low"),
            "rr_ext_top": get(ult, "rr_ext_top"),
            "rr_ext_bot": get(ult, "rr_ext_bot"),
            # Indicadores do candle anterior (necessários p/ regras de cruzamento)
            "ant_macd": get(ant, "macd"),
            "ant_macd_signal": get(ant, "macd_signal"),
            "ant_ema_9": get(ant, "ema_9"),
            "ant_ema_21": get(ant, "ema_21"),
            # Sinal do motor (com pesos atuais)
            "sinal": sinal.direcao.value,
            "confianca": round(float(sinal.confianca), 4),
        }

    def _gravar(self, registro: Dict[str, Any]) -> None:
        with self.caminho.open("a", encoding="utf-8") as f:
            f.write(json.dumps(registro, ensure_ascii=False) + "\n")
