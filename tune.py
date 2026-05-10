"""Auto-tuning de pesos do MotorRegras.

Lê `data/historico_candles.jsonl` (preenchido durante runs do app),
roda grid search sobre [rsi_peso, macd_peso, ema_peso, ret_rev_peso],
e reporta os top combos por win-rate, considerando APENAS sinais com
confiança > THRESHOLD_FILTRO (default 0.70).

Uso:
    python tune.py
    python tune.py --min-conf 0.75 --top 20

Saída: tabela ordenada com (rsi_peso, macd_peso, ema_peso, ret_rev_peso,
total_sinais, wins, losses, win_rate%).
"""
from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

import pandas as pd
import concurrent.futures

from src.decisao.motor_regras import Direcao, MotorRegras


HISTORICO = Path("data/historico_candles.jsonl")


@dataclass
class Resultado:
    rsi_peso: float
    macd_peso: float
    ema_peso: float
    ret_rev_peso: float
    total: int
    wins: int
    losses: int
    win_rate: float


def carregar_historico() -> List[dict]:
    if not HISTORICO.exists():
        raise SystemExit(
            f"Não há histórico em {HISTORICO}. Rode o app primeiro pra "
            f"coletar candles fechados."
        )
    registros = []
    with HISTORICO.open("r", encoding="utf-8") as f:
        for linha in f:
            linha = linha.strip()
            if not linha:
                continue
            try:
                registros.append(json.loads(linha))
            except json.JSONDecodeError:
                continue
    return [r for r in registros if r.get("outcome") in ("CALL_win", "PUT_win")]


def reconstruir_df(reg: dict) -> pd.DataFrame:
    """Constrói um DF de 2 linhas (ant, ult) com os valores salvos."""
    base = {
        "open": [reg["open"]] * 2,
        "high": [reg["high"]] * 2,
        "low": [reg["low"]] * 2,
        "close": [reg["close"]] * 2,
        "volume": [reg.get("volume") or 0] * 2,
        "rsi": [None, reg.get("rsi")],
        "macd": [reg.get("ant_macd"), reg.get("macd")],
        "macd_signal": [reg.get("ant_macd_signal"), reg.get("macd_signal")],
        "ema_9": [reg.get("ant_ema_9"), reg.get("ema_9")],
        "ema_21": [reg.get("ant_ema_21"), reg.get("ema_21")],
        "rr_call": [False, bool(reg.get("rr_call", False))],
        "rr_put": [False, bool(reg.get("rr_put", False))],
        "rr_high": [None, reg.get("rr_high")],
        "rr_low": [None, reg.get("rr_low")],
        "rr_ext_top": [None, reg.get("rr_ext_top")],
        "rr_ext_bot": [None, reg.get("rr_ext_bot")],
    }
    df = pd.DataFrame(base)
    df.index = pd.DatetimeIndex([reg["ts"], reg["ts"]])
    return df


def avaliar(motor: MotorRegras, registros: List[dict], min_conf: float) -> Resultado:
    total = wins = losses = 0
    for reg in registros:
        df = reconstruir_df(reg)
        sinal = motor.decidir(df)
        if sinal.direcao == Direcao.HOLD:
            continue
        if sinal.confianca < min_conf:
            continue
        outcome = reg["outcome"]  # CALL_win | PUT_win
        total += 1
        acertou = (
            (sinal.direcao == Direcao.CALL and outcome == "CALL_win")
            or (sinal.direcao == Direcao.PUT and outcome == "PUT_win")
        )
        if acertou:
            wins += 1
        else:
            losses += 1
    wr = (wins / total) if total > 0 else 0.0
    return Resultado(
        motor.rsi_peso, motor.macd_peso, motor.ema_peso, motor.ret_rev_peso,
        total, wins, losses, wr,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-conf", type=float, default=0.70,
                        help="Filtro: só conta sinais com confiança >= este valor")
    parser.add_argument("--threshold", type=float, default=0.70,
                        help="Threshold do motor (mesmo do .env)")
    parser.add_argument("--min-sinais", type=int, default=10,
                        help="Ignora combos com menos de N sinais (estatística pobre)")
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args()

    print(f"Carregando histórico de {HISTORICO}...")
    registros = carregar_historico()
    print(f"  {len(registros)} candles com outcome (sem DOJI/pendentes).")
    if len(registros) < 30:
        print("[WARN] Poucos candles. Recomendo rodar o app por mais tempo "
              "antes de tunar (min. 30, idealmente 100+).")

    grid = list(itertools.product(
        [0.5, 1.0, 1.5, 2.0],   # rsi
        [0.5, 1.0, 1.5, 2.0],   # macd
        [0.3, 0.6, 1.0, 1.5],   # ema (peso menor por default)
        [0.5, 1.0, 1.5, 2.0],   # ret_rev
    ))
    print(f"Avaliando {len(grid)} combos (filtro confianca >= {args.min_conf:.2f})...")

    resultados: List[Resultado] = []
    # ---- Parallel grid evaluation with progress logging ----
    total_combos = len(grid)
    log_interval = 25  # every 25 combos (~10% of total)
    def _eval_combo(params):
        rsi_p, macd_p, ema_p, rr_p = params
        motor = MotorRegras(
            threshold=args.threshold,
            rsi_peso=rsi_p,
            macd_peso=macd_p,
            ema_peso=ema_p,
            ret_rev_peso=rr_p,
        )
        return avaliar(motor, registros, args.min_conf)
    with concurrent.futures.ProcessPoolExecutor() as executor:
        futures = {executor.submit(_eval_combo, combo): combo for combo in grid}
        for idx, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            resultados.append(future.result())
            if idx % log_interval == 0 or idx == total_combos:
                print(f"[PROGRESS] {idx}/{total_combos} combos avaliados ({(idx/total_combos)*100:5.1f}% concluído)")

    # Filtra combos com poucos sinais; ordena por win-rate desc
    validos = [r for r in resultados if r.total >= args.min_sinais]
    validos.sort(key=lambda r: (r.win_rate, r.total), reverse=True)

    if not validos:
        print(f"Nenhum combo gerou >= {args.min_sinais} sinais. "
              f"Reduza --min-sinais ou colete mais historico.")
        return

    print(f"\nTop {args.top} combos:")
    print(f"{'rsi':>5} {'macd':>5} {'ema':>5} {'rr':>5}  "
          f"{'sinais':>6} {'wins':>5} {'loss':>5} {'win%':>6}")
    print("-" * 60)
    for r in validos[:args.top]:
        print(
            f"{r.rsi_peso:>5.1f} {r.macd_peso:>5.1f} {r.ema_peso:>5.1f} "
            f"{r.ret_rev_peso:>5.1f}  {r.total:>6} {r.wins:>5} {r.losses:>5}"
            f"  {r.win_rate*100:>5.1f}%"
        )

    melhor = validos[0]
    print(f"\n>>> Melhor combo:")
    print(f"  RSI_PESO={melhor.rsi_peso}  MACD_PESO={melhor.macd_peso}  "
          f"EMA_PESO={melhor.ema_peso}  RET_REV_PESO={melhor.ret_rev_peso}")
    print(f"  => {melhor.wins}/{melhor.total} = {melhor.win_rate*100:.1f}%")


if __name__ == "__main__":
    main()
