"""Buffer thread-safe de candles recentes em memória.

Modelo simples baseado em deque com lock — produtor (stream) e consumidor
(UI/análise) podem operar em threads diferentes sem corrida de dados.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from threading import Lock
from typing import Deque, List, Optional

import pandas as pd


@dataclass
class Candle:
    """OHLCV padrão com timestamp em UTC."""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0

    @property
    def cor(self) -> str:
        """'verde' se fechou em alta, 'vermelha' caso contrário."""
        return "verde" if self.close >= self.open else "vermelha"


class CandleBuffer:
    """Janela rolante de candles. Mantém os N mais recentes."""

    def __init__(self, max_size: int = 200):
        self._buf: Deque[Candle] = deque(maxlen=max_size)
        self._lock = Lock()

    def adicionar(self, candle: Candle) -> None:
        """Adiciona candle. Se o último tem o mesmo timestamp, atualiza
        in-place — útil para fontes que emitem o candle parcial enquanto
        ele ainda está em formação."""
        with self._lock:
            if self._buf and self._buf[-1].timestamp == candle.timestamp:
                self._buf[-1] = candle
            else:
                self._buf.append(candle)

    def ultimos(self, n: Optional[int] = None) -> List[Candle]:
        with self._lock:
            if n is None or n >= len(self._buf):
                return list(self._buf)
            return list(self._buf)[-n:]

    def como_dataframe(self) -> pd.DataFrame:
        """Snapshot consistente como DataFrame indexado por timestamp."""
        with self._lock:
            if not self._buf:
                return pd.DataFrame(
                    columns=["open", "high", "low", "close", "volume"]
                )
            df = pd.DataFrame([asdict(c) for c in self._buf])
        df = df.set_index("timestamp")
        return df

    def limpar(self) -> None:
        """Esvazia o buffer (usado ao trocar de ativo/timeframe)."""
        with self._lock:
            self._buf.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)
