"""Smoke test: gera candles sintéticos e roda pipeline completa.

Valida indicadores → MotorRegras (com ML) → Sinal CALL/PUT/HOLD em poucos
segundos, sem precisar do stream Quotex/UI.

Uso:
    python test_signals.py [--n 200] [--ml]
"""
from __future__ import annotations

import argparse
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from src.analise.indicadores import calcular_indicadores
from src.config import carregar_config
from src.decisao.ml_predictor import MLPredictor
from src.decisao.motor_regras import MotorRegras


def gerar_candles_sinteticos(n: int = 200, seed: int = 42) -> pd.DataFrame:
    """Gera candles com seno + ruído + reversões abruptas para forçar
    extremos de RSI/MACD/RET-REV — assim o motor tem oportunidades de
    disparar CALL e PUT, não só HOLD."""
    rng = random.Random(seed)
    base = 1.10000
    preco = base
    candles = []
    inicio = datetime.now(timezone.utc) - timedelta(minutes=n)

    for i in range(n):
        # Tendência seno (período 40 candles) + ruído
        ciclo = math.sin(i * 2 * math.pi / 40) * 0.0008
        ruido = (rng.random() - 0.5) * 0.0003
        # Spikes ocasionais para forçar RET-REV extremo
        if i % 50 == 0 and i > 0:
            ruido += (rng.choice([-1, 1])) * 0.001

        preco = base + ciclo + ruido + (i * 0.000002)  # leve drift
        amplitude = 0.0002 + rng.random() * 0.0003
        open_v = preco - amplitude / 2
        close = preco + amplitude / 2
        if rng.random() < 0.4:
            open_v, close = close, open_v
        high = max(open_v, close) + rng.random() * amplitude * 0.5
        low = min(open_v, close) - rng.random() * amplitude * 0.5

        candles.append({
            "timestamp": inicio + timedelta(minutes=i),
            "open": round(open_v, 5),
            "high": round(high, 5),
            "low": round(low, 5),
            "close": round(close, 5),
            "volume": 0.0,
        })

    df = pd.DataFrame(candles).set_index("timestamp")
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200, help="Nº de candles sintéticos")
    parser.add_argument("--ml", action="store_true", help="Liga ML mesmo se .env=false")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=None,
                        help="Override threshold (default: lê do .env)")
    parser.add_argument("--gate", action="store_true",
                        help="Liga ML_GATE: exige ML concordar para emitir CALL/PUT")
    args = parser.parse_args()

    cfg = carregar_config()
    threshold = args.threshold if args.threshold is not None else cfg.threshold_confianca

    print(f"Gerando {args.n} candles sintéticos (seed={args.seed})...")
    df_raw = gerar_candles_sinteticos(args.n, seed=args.seed)
    print(f"   range close: {df_raw['close'].min():.5f} → {df_raw['close'].max():.5f}")

    print("Calculando indicadores...")
    df_ind = calcular_indicadores(
        df_raw,
        rsi_periodo=cfg.rsi_periodo,
        ret_rev_length=cfg.ret_rev_length,
        ret_rev_ext_top=cfg.ret_rev_ext_top,
        ret_rev_ext_bot=cfg.ret_rev_ext_bot,
    )
    print(f"   colunas: {list(df_ind.columns)}")

    ml_pred = None
    if args.ml or cfg.ml_enabled:
        ml_pred = MLPredictor(Path(cfg.ml_model_path))
        if ml_pred.disponivel:
            print(f"ML carregado (acc_test={ml_pred.meta.get('acc_test', 0):.3f})")
        else:
            print("⚠ ML não carregou — rode `python train_ml.py` primeiro")
            ml_pred = None

    motor = MotorRegras(
        rsi_sobrecompra=cfg.rsi_sobrecompra,
        rsi_sobrevenda=cfg.rsi_sobrevenda,
        threshold=threshold,
        ret_rev_peso=cfg.ret_rev_peso,
        ml_peso=cfg.ml_peso,
        ml_predictor=ml_pred,
        ml_prob_min=cfg.ml_prob_min,
        ml_gate=args.gate,
    )

    print(f"\nRodando motor (threshold={threshold:.0%}, gate={args.gate})...\n")
    print(f"{'#':>4} {'ts':<19} {'close':>8} {'rsi':>5} "
          f"{'sinal':>5} {'conf':>5}  motivos")
    print("-" * 110)

    contagem = {"CALL": 0, "PUT": 0, "HOLD": 0}
    for i in range(30, len(df_ind)):  # warm-up p/ indicadores
        sub = df_ind.iloc[: i + 1]
        sinal = motor.decidir(sub)
        contagem[sinal.direcao.value] += 1
        if sinal.direcao.value != "HOLD" or sinal.confianca > 0.4:
            ult = sub.iloc[-1]
            rsi_str = f"{ult['rsi']:.1f}" if pd.notna(ult.get("rsi")) else "  --"
            ts_str = str(ult.name)[:19]
            motivos = " | ".join(sinal.motivos[:3])
            print(
                f"{i:>4} {ts_str:<19} {ult['close']:>8.5f} {rsi_str:>5} "
                f"{sinal.direcao.value:>5} {sinal.confianca:>5.0%}  {motivos}"
            )

    total = sum(contagem.values())
    print("-" * 110)
    print(f"\nResumo ({total} avaliações):")
    for d, c in contagem.items():
        pct = (c / total * 100) if total else 0
        print(f"  {d:<5} {c:>4} ({pct:.1f}%)")


if __name__ == "__main__":
    main()
