"""Motor de decisão por regras com threshold de confiança.

Combina sinais de RSI, cruzamento de MACD e cruzamento de EMAs.
Cada regra contribui com um voto ponderado em CALL ou PUT; só emite
sinal se a fração de votos a favor de uma direção alcançar o threshold.

Esta camada é deliberadamente simples e auditável — é o passo 3 da
ordem de desenvolvimento e foi feita para ser substituída/composta
posteriormente por um modelo de ML (XGBoost) sem mudar a interface.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import List, Optional

import pandas as pd

from .ml_predictor import MLPredictor


class Direcao(str, Enum):
    CALL = "CALL"
    PUT = "PUT"
    HOLD = "HOLD"


@dataclass
class Sinal:
    direcao: Direcao
    confianca: float          # 0.0 a 1.0
    motivos: List[str]        # explicação humana das regras que dispararam
    timestamp: datetime


class MotorRegras:
    """Motor de votação ponderada sobre indicadores técnicos."""

    def __init__(
        self,
        rsi_sobrecompra: float = 70.0,
        rsi_sobrevenda: float = 30.0,
        threshold: float = 0.70,
        ema_curta: int = 9,
        ema_longa: int = 21,
        rsi_peso: float = 1.0,
        macd_peso: float = 1.0,
        ema_peso: float = 0.8,
        ret_rev_peso: float = 1.2,
        ml_peso: float = 1.5,
        ml_predictor: Optional[MLPredictor] = None,
        ml_prob_min: float = 0.60,
        ml_gate: bool = False,
    ):
        self.rsi_sobrecompra = rsi_sobrecompra
        self.rsi_sobrevenda = rsi_sobrevenda
        self.threshold = threshold
        self.ema_curta = ema_curta
        self.ema_longa = ema_longa
        self.rsi_peso = rsi_peso
        self.macd_peso = macd_peso
        self.ema_peso = ema_peso
        self.ret_rev_peso = ret_rev_peso
        self.ml_peso = ml_peso
        self.ml_predictor = ml_predictor
        # Probabilidade mínima do ML para emitir voto (abaixo disso é "incerto")
        self.ml_prob_min = ml_prob_min
        # Gate: quando True, exige que o ML concorde com a direção das regras
        # técnicas. Se ML discorda ou está abaixo de ml_prob_min → HOLD.
        self.ml_gate = ml_gate

    def decidir(self, df: pd.DataFrame) -> Sinal:
        """Avalia o último candle do DataFrame e devolve um Sinal."""
        agora = datetime.now(timezone.utc)
        if df.empty or len(df) < 2:
            return Sinal(Direcao.HOLD, 0.0, ["dados insuficientes"], agora)

        ult = df.iloc[-1]
        ant = df.iloc[-2]
        ts = ult.name if isinstance(ult.name, datetime) else agora

        votos_call = 0.0
        votos_put = 0.0
        peso_total = 0.0
        motivos: List[str] = []

        # ── Regra 1: RSI em zona extrema ──
        if "rsi" in df.columns and pd.notna(ult["rsi"]):
            peso = self.rsi_peso
            peso_total += peso
            rsi = float(ult["rsi"])
            if rsi < self.rsi_sobrevenda:
                votos_call += peso
                motivos.append(
                    f"RSI {rsi:.1f} < {self.rsi_sobrevenda:.0f} (sobrevenda → CALL)"
                )
            elif rsi > self.rsi_sobrecompra:
                votos_put += peso
                motivos.append(
                    f"RSI {rsi:.1f} > {self.rsi_sobrecompra:.0f} (sobrecompra → PUT)"
                )

        # ── Regra 2: cruzamento da MACD com sua linha de sinal ──
        if (
            "macd" in df.columns
            and "macd_signal" in df.columns
            and pd.notna(ult["macd"])
            and pd.notna(ant["macd"])
        ):
            peso = self.macd_peso
            peso_total += peso
            cruzou_acima = (
                ant["macd"] <= ant["macd_signal"]
                and ult["macd"] > ult["macd_signal"]
            )
            cruzou_abaixo = (
                ant["macd"] >= ant["macd_signal"]
                and ult["macd"] < ult["macd_signal"]
            )
            if cruzou_acima:
                votos_call += peso
                motivos.append("MACD cruzou ACIMA da linha de sinal (→ CALL)")
            elif cruzou_abaixo:
                votos_put += peso
                motivos.append("MACD cruzou ABAIXO da linha de sinal (→ PUT)")

        # ── Regra 3: cruzamento EMA curta x EMA longa ──
        col_curta = f"ema_{self.ema_curta}"
        col_longa = f"ema_{self.ema_longa}"
        if (
            col_curta in df.columns
            and col_longa in df.columns
            and pd.notna(ult[col_curta])
            and pd.notna(ant[col_curta])
        ):
            peso = self.ema_peso
            peso_total += peso
            if (
                ult[col_curta] > ult[col_longa]
                and ant[col_curta] <= ant[col_longa]
            ):
                votos_call += peso
                motivos.append(
                    f"EMA{self.ema_curta} cruzou ACIMA da EMA{self.ema_longa} (→ CALL)"
                )
            elif (
                ult[col_curta] < ult[col_longa]
                and ant[col_curta] >= ant[col_longa]
            ):
                votos_put += peso
                motivos.append(
                    f"EMA{self.ema_curta} cruzou ABAIXO da EMA{self.ema_longa} (→ PUT)"
                )

        # ── Regra 4: RET E REV (mean-reversion normalizado) ──
        if (
            "rr_call" in df.columns
            and "rr_put" in df.columns
            and pd.notna(ult.get("rr_high"))
            and pd.notna(ult.get("rr_low"))
        ):
            peso = self.ret_rev_peso
            peso_total += peso
            if bool(ult["rr_call"]):
                votos_call += peso
                motivos.append(
                    f"RET-REV low {float(ult['rr_low']):.1f} ≤ "
                    f"{float(ult['rr_ext_bot']):.0f} (sobrevenda extrema → CALL)"
                )
            elif bool(ult["rr_put"]):
                votos_put += peso
                motivos.append(
                    f"RET-REV high {float(ult['rr_high']):.1f} ≥ "
                    f"{float(ult['rr_ext_top']):.0f} (sobrecompra extrema → PUT)"
                )

        # ── Regra 5: ML (XGBoost) ──
        ml_direcao: Optional[Direcao] = None
        ml_convicao: float = 0.0
        if self.ml_predictor is not None and self.ml_predictor.disponivel:
            pred = self.ml_predictor.prever_call(df)
            if pred is not None:
                prob_call, prob_put = pred
                peso = self.ml_peso
                # Modula o peso pela "convicção" do modelo:
                #   prob 0.50 → peso 0.0 (neutro)
                #   prob 0.80 → peso pleno
                # Linear no excedente acima de ml_prob_min.
                ml_convicao = max(prob_call, prob_put)
                ml_direcao = Direcao.CALL if prob_call > prob_put else Direcao.PUT
                if ml_convicao >= self.ml_prob_min:
                    fator = (ml_convicao - self.ml_prob_min) / max(
                        1e-6, 1.0 - self.ml_prob_min
                    )
                    peso_efetivo = peso * fator
                    peso_total += peso_efetivo
                    if prob_call > prob_put:
                        votos_call += peso_efetivo
                        motivos.append(
                            f"ML P(CALL)={prob_call:.0%} (→ CALL)"
                        )
                    else:
                        votos_put += peso_efetivo
                        motivos.append(
                            f"ML P(PUT)={prob_put:.0%} (→ PUT)"
                        )

        # Sem indicadores → HOLD
        if peso_total == 0:
            return Sinal(Direcao.HOLD, 0.0, ["nenhum indicador disponível"], ts)

        confianca_call = votos_call / peso_total
        confianca_put = votos_put / peso_total

        # Direção candidata (a que ultrapassou o threshold)
        candidata: Optional[Direcao] = None
        conf_candidata = 0.0
        if confianca_call >= self.threshold:
            candidata, conf_candidata = Direcao.CALL, confianca_call
        elif confianca_put >= self.threshold:
            candidata, conf_candidata = Direcao.PUT, confianca_put

        # ── ML Gate: exige concordância do ML quando ativo ──
        if candidata is not None and self.ml_gate and self.ml_predictor is not None:
            if not self.ml_predictor.disponivel:
                motivos.append("ML_GATE ON mas modelo indisponível → HOLD")
                return Sinal(Direcao.HOLD, conf_candidata, motivos, ts)
            if ml_direcao is None or ml_convicao < self.ml_prob_min:
                motivos.append(
                    f"ML_GATE: convicção {ml_convicao:.0%} < "
                    f"{self.ml_prob_min:.0%} → HOLD"
                )
                return Sinal(Direcao.HOLD, conf_candidata, motivos, ts)
            if ml_direcao != candidata:
                motivos.append(
                    f"ML_GATE: ML aponta {ml_direcao.value} mas regras "
                    f"apontam {candidata.value} → HOLD"
                )
                return Sinal(Direcao.HOLD, conf_candidata, motivos, ts)

        if candidata is not None:
            return Sinal(candidata, conf_candidata, motivos, ts)

        if not motivos:
            motivos.append("sem confluência suficiente entre indicadores")
        return Sinal(
            Direcao.HOLD,
            max(confianca_call, confianca_put),
            motivos,
            ts,
        )
