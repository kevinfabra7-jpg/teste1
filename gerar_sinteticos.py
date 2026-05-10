"""Gera dataset sintético massivo para reforçar o treino do XGBoost.

Quatro regimes de mercado, cada um com features previsíveis diferentes:
  1. trend_up         — drift positivo + ruído (CALL_win majoritário)
  2. trend_down       — drift negativo + ruído (PUT_win majoritário)
  3. mean_reverting   — oscila em torno de média; extremos previsíveis
  4. sideways         — passeio aleatório com ruído (limite teórico ~50%)

Para cada regime, geramos N "sessões" de M candles (default total = 1M).
Em cada sessão calculamos indicadores e o outcome (CALL_win/PUT_win/DOJI)
a partir do close[t+1] vs close[t]. Escreve em
`data/historico_sinteticos.jsonl`, no MESMO formato que o
`historico_logger` produz, para o `train_ml.py` poder fundir os dois.

Uso:
    python gerar_sinteticos.py --total 1000000 --sessao 5000
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import pandas as pd

from src.analise.indicadores import calcular_indicadores

OUTPUT = Path("data/historico_sinteticos.jsonl")

# Pesos relativos (somatório ~= 1)
PESOS_REGIMES = {
    "trend_up": 0.30,
    "trend_down": 0.30,
    "mean_reverting": 0.25,
    "sideways": 0.15,
}


def gerar_sessao(regime: str, n: int, base: float, rng: np.random.Generator) -> pd.DataFrame:
    """Devolve OHLC de uma sessão sintética indexada por timestamp."""
    if regime == "trend_up":
        drift = rng.uniform(0.00002, 0.00010)
        ruido = rng.normal(0, 0.0002, n)
        passos = drift + ruido
    elif regime == "trend_down":
        drift = -rng.uniform(0.00002, 0.00010)
        ruido = rng.normal(0, 0.0002, n)
        passos = drift + ruido
    elif regime == "mean_reverting":
        # processo OU: dx = -theta*x*dt + sigma*dW
        theta = rng.uniform(0.05, 0.15)
        sigma = rng.uniform(0.0003, 0.0008)
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = x[i - 1] - theta * x[i - 1] + rng.normal(0, sigma)
        passos = np.diff(np.concatenate([[0.0], x]))
    else:  # sideways
        passos = rng.normal(0, 0.00025, n)

    closes = base + np.cumsum(passos)
    # Cada candle: open = close anterior; high/low jitter; close já calculado
    opens = np.concatenate([[base], closes[:-1]])
    amplitude = np.abs(rng.normal(0, 0.00015, n)) + 0.00005
    highs = np.maximum(opens, closes) + amplitude * rng.uniform(0.1, 1.0, n)
    lows = np.minimum(opens, closes) - amplitude * rng.uniform(0.1, 1.0, n)

    ts = pd.date_range(
        start="2024-01-01",
        periods=n,
        freq="1min",
        tz="UTC",
    )
    df = pd.DataFrame({
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": np.zeros(n),
    }, index=ts)
    df.index.name = "timestamp"
    return df


def linhas_jsonl_de_sessao(df_ind: pd.DataFrame) -> Iterable[dict]:
    """Para cada candle (exceto o último, que não tem outcome), gera dict
    no formato do historico_logger. Outcome = direção close[t+1] vs close[t].
    """
    n = len(df_ind)
    if n < 2:
        return

    closes = df_ind["close"].values
    arr = df_ind.to_dict("records")
    idx = df_ind.index.tolist()

    for i in range(n - 1):
        # Outcome do candle i é determinado pelo close[i+1]
        c0 = float(closes[i])
        c1 = float(closes[i + 1])
        if c1 > c0:
            outcome = "CALL_win"
        elif c1 < c0:
            outcome = "PUT_win"
        else:
            outcome = "DOJI"

        ult = arr[i]
        ant = arr[i - 1] if i > 0 else arr[i]

        # Skip enquanto indicadores ainda não bateram
        if pd.isna(ult.get("rsi")) or pd.isna(ult.get("macd")):
            continue

        yield {
            "ts": str(idx[i]),
            "open": ult.get("open"),
            "high": ult.get("high"),
            "low": ult.get("low"),
            "close": ult.get("close"),
            "volume": 0.0,
            "rsi": _f(ult.get("rsi")),
            "macd": _f(ult.get("macd")),
            "macd_signal": _f(ult.get("macd_signal")),
            "macd_hist": _f(ult.get("macd_hist")),
            "ema_9": _f(ult.get("ema_9")),
            "ema_21": _f(ult.get("ema_21")),
            "rr_call": bool(ult.get("rr_call", False)),
            "rr_put": bool(ult.get("rr_put", False)),
            "rr_high": _f(ult.get("rr_high")),
            "rr_low": _f(ult.get("rr_low")),
            "rr_ext_top": _f(ult.get("rr_ext_top")),
            "rr_ext_bot": _f(ult.get("rr_ext_bot")),
            "ant_macd": _f(ant.get("macd")),
            "ant_macd_signal": _f(ant.get("macd_signal")),
            "ant_ema_9": _f(ant.get("ema_9")),
            "ant_ema_21": _f(ant.get("ema_21")),
            "sinal": "HOLD",
            "confianca": 0.0,
            "outcome": outcome,
        }


def _f(v):
    if v is None:
        return None
    try:
        f = float(v)
        if math.isnan(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total", type=int, default=1_000_000,
                        help="Total de candles a gerar (default 1M)")
    parser.add_argument("--sessao", type=int, default=5000,
                        help="Tamanho de cada sessão (regime constante)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--append", action="store_true",
                        help="Append em vez de truncar o arquivo de saída")
    args = parser.parse_args()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    modo = "a" if args.append else "w"

    rng = np.random.default_rng(args.seed)
    n_sessoes = max(1, args.total // args.sessao)

    # Distribui sessões pelos regimes conforme PESOS_REGIMES
    regimes = []
    for nome, peso in PESOS_REGIMES.items():
        regimes += [nome] * max(1, round(n_sessoes * peso))
    rng.shuffle(regimes)
    # Trunca/expande p/ bater n_sessoes exato
    while len(regimes) < n_sessoes:
        regimes.append("sideways")
    regimes = regimes[:n_sessoes]

    print(f"[*] Gerando {args.total:,} candles em {n_sessoes} sessões "
          f"({args.sessao} candles cada)")
    cont_regimes = {r: regimes.count(r) for r in set(regimes)}
    for r, c in sorted(cont_regimes.items()):
        print(f"    {r:<16} {c} sessões")

    contagem_outcome = {"CALL_win": 0, "PUT_win": 0, "DOJI": 0}
    candles_gravados = 0
    inicio = time.time()
    base_inicial = 1.10000

    with OUTPUT.open(modo, encoding="utf-8") as fout:
        for s_idx, regime in enumerate(regimes):
            base = base_inicial + rng.uniform(-0.05, 0.05)
            df_raw = gerar_sessao(regime, args.sessao, base=base, rng=rng)
            df_ind = calcular_indicadores(
                df_raw,
                rsi_periodo=14,
                ret_rev_length=5,
                ret_rev_ext_top=8.0,
                ret_rev_ext_bot=-8.0,
            )

            buffer_linhas = []
            for reg in linhas_jsonl_de_sessao(df_ind):
                contagem_outcome[reg["outcome"]] = contagem_outcome.get(
                    reg["outcome"], 0
                ) + 1
                buffer_linhas.append(json.dumps(reg, ensure_ascii=False))
                candles_gravados += 1

            if buffer_linhas:
                fout.write("\n".join(buffer_linhas) + "\n")

            if (s_idx + 1) % 20 == 0 or s_idx + 1 == n_sessoes:
                dt = time.time() - inicio
                rate = candles_gravados / dt if dt > 0 else 0
                pct = (s_idx + 1) / n_sessoes * 100
                print(
                    f"   [{s_idx+1:>5}/{n_sessoes}]  {pct:5.1f}%  "
                    f"{candles_gravados:>10,} candles  "
                    f"{rate:>8,.0f}/s  "
                    f"({dt:.0f}s)"
                )

    dt = time.time() - inicio
    print(f"\n[*] Pronto em {dt:.1f}s. Total no JSONL: {candles_gravados:,}")
    total_validos = contagem_outcome["CALL_win"] + contagem_outcome["PUT_win"]
    if total_validos > 0:
        ratio_call = contagem_outcome["CALL_win"] / total_validos
    else:
        ratio_call = 0.0
    for nome, c in contagem_outcome.items():
        pct = (c / candles_gravados * 100) if candles_gravados else 0
        print(f"    {nome:<10} {c:>10,} ({pct:5.1f}%)")
    print(f"    Balance CALL/PUT: {ratio_call:.1%} CALL_win")
    print(f"\nSaída: {OUTPUT.resolve()}")
    print("Próximo passo: `python train_ml.py --include-sinteticos`")


if __name__ == "__main__":
    main()
