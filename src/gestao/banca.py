"""Gestão de banca: registra operações, calcula PnL, drawdown e win-rate.

Independente da fonte de execução (real ou simulada). Em Fase 1 esta
camada é usada em modo simulação: cada sinal CALL/PUT pode ser ligado
a uma `abrir(...)` e o resultado é determinado pelo preço de fechamento
do candle seguinte via `fechar_ultima(...)`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from ..decisao.motor_regras import Direcao

# Override one-shot do stake da próxima entrada. Drop um valor neste arquivo
# (ex.: `echo 350 > .next_stake`) e a próxima chamada o consome + deleta.
_OVERRIDE_FILE = Path(".next_stake")


@dataclass
class Operacao:
    timestamp: datetime
    direcao: Direcao
    valor: float
    preco_entrada: float
    preco_saida: Optional[float] = None
    resultado: Optional[str] = None  # "WIN" | "LOSS" | None
    pnl: float = 0.0


@dataclass
class Estatisticas:
    total: int
    wins: int
    losses: int
    taxa_acerto: float
    pnl_total: float
    drawdown_max: float
    banca_atual: float


class GestorBanca:
    """Gestão fixa por percentual da banca atual (sem martingale)."""

    def __init__(
        self,
        banca_inicial: float,
        risco_por_operacao: float,
        payout: float,
    ):
        self.banca_inicial = banca_inicial
        self.banca = banca_inicial
        self.risco = risco_por_operacao
        self.payout = payout
        self.operacoes: List[Operacao] = []
        self._pico = banca_inicial
        self._drawdown_max = 0.0

    # ── API pública ──────────────────────────────────────────────
    def valor_proxima_operacao(self) -> float:
        """Stake da próxima entrada = % fixo da banca atual."""
        return round(self.banca * self.risco, 2)

    def consumir_stake_override(self) -> Optional[float]:
        """Lê o arquivo `.next_stake` (one-shot, consume + deleta) ou None.

        Usado SOMENTE no caminho de auto-exec real, para não ser engolido
        por operações simuladas internas.
        """
        if _OVERRIDE_FILE.exists():
            try:
                v = float(_OVERRIDE_FILE.read_text().strip())
                _OVERRIDE_FILE.unlink(missing_ok=True)
                return round(v, 2)
            except (ValueError, OSError):
                _OVERRIDE_FILE.unlink(missing_ok=True)
        return None

    def abrir(self, direcao: Direcao, preco_entrada: float) -> Operacao:
        """Registra uma nova operação como aberta."""
        op = Operacao(
            timestamp=datetime.now(timezone.utc),
            direcao=direcao,
            valor=self.valor_proxima_operacao(),
            preco_entrada=preco_entrada,
        )
        self.operacoes.append(op)
        return op

    def fechar_ultima(self, preco_saida: float) -> Optional[Operacao]:
        """Fecha a última operação ainda aberta usando o preço de saída
        do candle seguinte. Atualiza banca e drawdown máximo."""
        for op in reversed(self.operacoes):
            if op.resultado is None:
                acertou = (
                    (op.direcao == Direcao.CALL and preco_saida > op.preco_entrada)
                    or (op.direcao == Direcao.PUT and preco_saida < op.preco_entrada)
                )
                op.preco_saida = preco_saida
                if acertou:
                    op.resultado = "WIN"
                    op.pnl = op.valor * self.payout
                else:
                    op.resultado = "LOSS"
                    op.pnl = -op.valor
                self.banca += op.pnl
                self._atualizar_drawdown()
                return op
        return None

    def estatisticas(self) -> Estatisticas:
        fechadas = [o for o in self.operacoes if o.resultado is not None]
        wins = sum(1 for o in fechadas if o.resultado == "WIN")
        losses = sum(1 for o in fechadas if o.resultado == "LOSS")
        total = len(fechadas)
        taxa = (wins / total) if total > 0 else 0.0
        pnl = sum(o.pnl for o in fechadas)
        return Estatisticas(
            total=total,
            wins=wins,
            losses=losses,
            taxa_acerto=taxa,
            pnl_total=pnl,
            drawdown_max=self._drawdown_max,
            banca_atual=self.banca,
        )

    # ── interno ──────────────────────────────────────────────────
    def _atualizar_drawdown(self) -> None:
        if self.banca > self._pico:
            self._pico = self.banca
        if self._pico > 0:
            dd = (self._pico - self.banca) / self._pico
            if dd > self._drawdown_max:
                self._drawdown_max = dd
