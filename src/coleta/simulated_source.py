"""Fonte simulada de candles via random walk lognormal (geometric Brownian).

Existe para permitir desenvolvimento e testes da pipeline inteira sem
depender de credenciais ou conexão externa. Pré-popula o buffer com um
histórico sintético antes de passar a emitir em tempo real.
"""
from __future__ import annotations

import asyncio
import math
import random
from datetime import datetime, timedelta, timezone
from typing import AsyncIterator

from ..utils.logger import logger
from .candle_buffer import Candle
from .candle_source import CandleSource


class SimulatedSource(CandleSource):
    def __init__(
        self,
        preco_inicial: float = 1.10,
        volatilidade: float = 0.0005,
        candles_iniciais: int = 80,
        ticks_por_candle: int = 30,
    ):
        self._preco = preco_inicial
        self._vol = volatilidade
        self._candles_iniciais = candles_iniciais
        self._ticks = ticks_por_candle

    def _gerar_candle(self, timestamp: datetime) -> Candle:
        """Gera um candle OHLC a partir de N micro-ticks lognormais."""
        open_p = self._preco
        close = open_p
        high = open_p
        low = open_p
        for _ in range(self._ticks):
            delta = random.gauss(0, self._vol)
            close = close * math.exp(delta)
            if close > high:
                high = close
            if close < low:
                low = close
        self._preco = close
        return Candle(
            timestamp=timestamp,
            open=round(open_p, 5),
            high=round(high, 5),
            low=round(low, 5),
            close=round(close, 5),
            volume=random.randint(50, 500),
        )

    async def stream(
        self, ativo: str, timeframe_seg: int
    ) -> AsyncIterator[Candle]:
        logger.info(
            f"[Simulated] iniciando stream para {ativo} em {timeframe_seg}s"
        )

        # 1) pré-popula com histórico sintético, ancorado ao timestamp atual.
        agora = datetime.now(timezone.utc).replace(microsecond=0)
        for i in range(self._candles_iniciais, 0, -1):
            ts = agora - timedelta(seconds=timeframe_seg * i)
            yield self._gerar_candle(ts)

        # 2) a partir daqui, um candle a cada `timeframe_seg` segundos.
        while True:
            await asyncio.sleep(timeframe_seg)
            yield self._gerar_candle(
                datetime.now(timezone.utc).replace(microsecond=0)
            )
