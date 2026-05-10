"""Interface comum para fontes de candles.

Qualquer implementação (simulada, Quotex, IQ Option, MT5 etc.) deve expor
um async generator `stream()` que emite `Candle` em ordem cronológica.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Tuple

from .candle_buffer import Candle


class CandleSource(ABC):
    @abstractmethod
    def stream(self, ativo: str, timeframe_seg: int) -> AsyncIterator[Candle]:
        """Gera candles em tempo real (async)."""
        raise NotImplementedError

    async def comprar(
        self,
        ativo: str,
        direcao: str,
        valor: float,
        duracao_seg: int,
    ) -> Tuple[bool, Any]:
        """Envia ordem binária real à fonte. Retorna (sucesso, dados).

        Implementação default = simulada (apenas confirma sucesso). Fontes
        reais (Quotex) devem sobrescrever para chamar a API da corretora.
        """
        return True, {"id": "sim", "direcao": direcao, "valor": valor}

    async def aguardar_resultado(
        self,
        order_id: Any,
        duracao_seg: int,
    ) -> Tuple[str, float]:
        """Espera o resultado de uma ordem. Retorna ('win'|'loss', lucro)."""
        return "loss", 0.0

    async def close(self) -> None:
        """Libera recursos (override quando houver conexão a fechar)."""
        return
