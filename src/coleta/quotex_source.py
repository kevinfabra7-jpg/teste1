"""Fonte de candles da Quotex via biblioteca da comunidade `pyquotex`.

A biblioteca `pyquotex` (https://github.com/cleitonleonel/pyquotex) é
NÃO-OFICIAL — use por sua conta e risco. Recomenda-se EXCLUSIVAMENTE
conta DEMO/PRACTICE para fins educacionais. Automação pode violar os
Termos de Uso da corretora.

Esta classe importa a biblioteca de forma preguiçosa para não obrigar
sua instalação quando o app rodar no modo simulado.
"""
from __future__ import annotations

import asyncio
import time
from datetime import datetime
from typing import AsyncIterator

from ..utils.logger import logger
from .candle_buffer import Candle
from .candle_source import CandleSource


class QuotexSource(CandleSource):
    def __init__(
        self,
        email: str,
        password: str,
        account_type: str = "PRACTICE",
    ):
        self._email = email
        self._password = password
        self._account_type = account_type
        self._client = None

    async def _conectar(self):
        """Importa pyquotex de forma preguiçosa e abre a conexão."""
        try:
            from pyquotex.stable_api import Quotex  # type: ignore
        except ImportError as e:  # pragma: no cover - depende do ambiente
            raise RuntimeError(
                "pyquotex não está instalado. Instale com:\n"
                "    pip install pyquotex\n"
                "Repositório: https://github.com/cleitonleonel/pyquotex"
            ) from e

        if not self._email or not self._password:
            raise RuntimeError(
                "Credenciais Quotex não configuradas. "
                "Defina QUOTEX_EMAIL e QUOTEX_PASSWORD no .env."
            )

        client = Quotex(email=self._email, password=self._password)
        try:
            client.set_account_mode(self._account_type)
        except AttributeError:
            client.account_type = self._account_type

        ok, motivo = await client.connect()
        if not ok:
            raise RuntimeError(f"Falha ao conectar Quotex: {motivo}")
        logger.info(f"[Quotex] conectado ({self._account_type})")
        self._client = client
        return client

    async def stream(
        self, ativo: str, timeframe_seg: int
    ) -> AsyncIterator[Candle]:
        client = await self._conectar()
        await client.start_candles_stream(ativo, timeframe_seg)

        # Quotex precisa de uns segundos para popular o histórico inicial
        await asyncio.sleep(2.0)

        ultimo_ts: int = 0
        # Polling: em vez de bater a cada 1s (gera HTTP 429), espaça pra
        # ~1/3 do timeframe, com min 3s e max 30s.
        # 200 candles é suficiente pros indicadores; offset = 200*period.
        intervalo_poll = max(3, min(30, timeframe_seg // 3))
        offset_hist = 200 * timeframe_seg
        try:
            while True:
                velas = await client.get_candles(
                    ativo,
                    time.time(),
                    offset=offset_hist,
                    period=timeframe_seg,
                ) or []

                if not velas:
                    await asyncio.sleep(intervalo_poll)
                    continue

                for v in velas:
                    ts = int(v.get("time") or v.get("timestamp") or 0)
                    if ts == 0:
                        continue
                    # Permite re-emitir o último (candle em formação) para
                    # o buffer atualizá-lo in-place.
                    if ts < ultimo_ts:
                        continue
                    yield Candle(
                        timestamp=datetime.fromtimestamp(ts).astimezone(),
                        open=float(v.get("open", 0.0)),
                        high=float(v.get("high", 0.0)),
                        low=float(v.get("low", 0.0)),
                        close=float(v.get("close", 0.0)),
                        volume=float(v.get("volume", 0.0)),
                    )
                    ultimo_ts = ts

                await asyncio.sleep(intervalo_poll)
        finally:
            try:
                await client.stop_candles_stream(ativo)
            except Exception:
                pass

    async def comprar(
        self,
        ativo: str,
        direcao: str,
        valor: float,
        duracao_seg: int,
    ):
        """Envia ordem binária real para a Quotex.

        direcao: "CALL" ou "PUT" (case-insensitive). pyquotex espera "call"/"put".
        Retorna (sucesso, dados). dados costuma ser um dict com `id`, `requestId`, etc.

        time_mode="TIMER" usa expiração relativa (N segundos a partir da
        entrada), funciona para OTC e não-OTC. "TIME" usa timestamp
        absoluto e gera "open_time" error em alguns casos.
        """
        if self._client is None:
            return False, "não conectado"
        try:
            ok, data = await self._client.buy(
                valor,
                ativo,
                direcao.lower(),
                duracao_seg,
                time_mode="TIMER",
            )
            if not ok:
                logger.error(f"[Quotex.buy] full response: {data!r}")
            return ok, data
        except Exception as e:
            logger.error(f"[Quotex.buy] exception: {e!r}")
            return False, f"erro buy: {e}"

    async def aguardar_resultado(self, order_id, duracao_seg: int):
        """Aguarda resultado de uma ordem. Retorna ('win'|'loss', lucro)."""
        if self._client is None:
            return "loss", 0.0
        try:
            return await self._client.check_win(order_id, duracao_seg)
        except Exception:
            return "loss", 0.0

    async def close(self) -> None:
        if self._client is not None:
            try:
                await self._client.close()
            except Exception:
                pass
