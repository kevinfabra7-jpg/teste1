"""Treino do XGBoost a partir de `data/historico_candles.jsonl`.

Cada linha do JSONL traz indicadores do candle + outcome real da vela
seguinte (CALL_win / PUT_win / DOJI). Treinamos um classificador binário
P(CALL_win) — chamadas com prob alta viram CALL, prob baixa vira PUT.

Uso:
    python train_ml.py
    python train_ml.py --min-candles 50 --test-size 0.2

Saída:
    data/ml_model.joblib   (modelo + metadados)
    Imprime accuracy/log-loss em treino e teste, importância das features.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from src.decisao.ml_predictor import FEATURES


HISTORICO = Path("data/historico_candles.jsonl")
SINTETICOS = Path("data/historico_sinteticos.jsonl")
MODELO = Path("data/ml_model.joblib")


def _features_de_registro(reg: dict) -> Optional[np.ndarray]:
    """Reproduz `extrair_features` mas a partir do dict do JSONL."""
    def get(k: str) -> Optional[float]:
        v = reg.get(k)
        if v is None:
            return None
        try:
            f = float(v)
            if np.isnan(f):
                return None
            return f
        except (TypeError, ValueError):
            return None

    rsi = get("rsi")
    macd = get("macd")
    macd_signal = get("macd_signal")
    ema_9 = get("ema_9")
    ema_21 = get("ema_21")
    if None in (rsi, macd, macd_signal, ema_9, ema_21):
        return None

    open_v = get("open") or 0.0
    close = get("close") or 0.0
    high = get("high") or 0.0
    low = get("low") or 0.0
    rr_high = get("rr_high") or 0.0
    rr_low = get("rr_low") or 0.0
    rr_close = get("rr_close") or 0.0

    macd_diff = macd - macd_signal
    ema_diff = ema_9 - ema_21
    ema_ratio = (ema_9 / ema_21) if ema_21 else 1.0
    rr_range = rr_high - rr_low
    body = close - open_v
    range_hl = high - low
    body_ratio = (body / range_hl) if range_hl else 0.0
    rsi_dist_50 = rsi - 50.0
    macd_hist = get("macd_hist")
    if macd_hist is None:
        macd_hist = macd_diff

    return np.array(
        [
            rsi, macd, macd_signal, macd_diff,
            ema_9, ema_21, ema_diff, ema_ratio,
            rr_high, rr_low, rr_close, rr_range,
            body, range_hl, body_ratio,
            rsi_dist_50, macd_hist,
        ],
        dtype=np.float64,
    )


def _ler_jsonl(caminho: Path) -> Tuple[List[np.ndarray], List[int], int, int]:
    X: List[np.ndarray] = []
    y: List[int] = []
    descartados_features = 0
    descartados_doji = 0
    if not caminho.exists():
        return X, y, descartados_features, descartados_doji

    with caminho.open("r", encoding="utf-8") as f:
        for linha in f:
            linha = linha.strip()
            if not linha:
                continue
            try:
                reg = json.loads(linha)
            except json.JSONDecodeError:
                continue
            outcome = reg.get("outcome")
            if outcome not in ("CALL_win", "PUT_win"):
                descartados_doji += 1
                continue
            feats = _features_de_registro(reg)
            if feats is None:
                descartados_features += 1
                continue
            X.append(feats)
            y.append(1 if outcome == "CALL_win" else 0)
    return X, y, descartados_features, descartados_doji


def carregar_dataset(
    incluir_sinteticos: bool = False,
) -> Tuple[np.ndarray, np.ndarray, int, int, int, int]:
    """Lê histórico real + (opcional) sintético. y=1 se CALL_win, y=0 se PUT_win.
    Retorna: X, y, sem_feats_real, doji_real, n_real, n_sintetico
    """
    X_real, y_real, sem_feats_r, dojis_r = _ler_jsonl(HISTORICO)
    n_real = len(X_real)

    X_sint: List[np.ndarray] = []
    y_sint: List[int] = []
    if incluir_sinteticos:
        X_sint, y_sint, sem_feats_s, dojis_s = _ler_jsonl(SINTETICOS)

    X = X_real + X_sint
    y = y_real + y_sint

    if not X:
        raise SystemExit(
            "Nenhum candle utilizável. Verifique se o app rodou tempo "
            "suficiente para indicadores warm-up."
        )

    return (
        np.vstack(X),
        np.array(y, dtype=np.int32),
        sem_feats_r,
        dojis_r,
        n_real,
        len(X_sint),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-candles", type=int, default=30,
                        help="Mínimo de candles para treinar (default 30)")
    parser.add_argument("--test-size", type=float, default=0.2,
                        help="Fração para validação holdout (default 0.2)")
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-sinteticos", action="store_true",
                        help=f"Inclui {SINTETICOS} no dataset (gerado por gerar_sinteticos.py)")
    args = parser.parse_args()

    print(f"[*] Carregando {HISTORICO}"
          + (f" + {SINTETICOS}" if args.include_sinteticos else "")
          + "...")
    X, y, sem_feats, dojis, n_real, n_sint = carregar_dataset(
        incluir_sinteticos=args.include_sinteticos
    )
    print(f"   Total utilizável: {len(X):,}  "
          f"(real={n_real:,}  sintético={n_sint:,}; "
          f"descartados real: features={sem_feats}, DOJI={dojis})")
    print(f"   Distribuição classes: CALL_win={int(y.sum()):,}  "
          f"PUT_win={int((1 - y).sum()):,}")

    if len(X) < args.min_candles:
        raise SystemExit(
            f"[WARN] Apenas {len(X)} amostras (< {args.min_candles}). "
            f"Continue rodando o app para coletar mais historico."
        )

    # Imports tardios pra erro só importar libs ML quando rodar treino
    from sklearn.metrics import accuracy_score, log_loss, classification_report
    from sklearn.model_selection import train_test_split
    from xgboost import XGBClassifier
    import joblib

    # Holdout temporal: NÃO embaralha — últimos X% são teste (out-of-time)
    n_test = max(1, int(len(X) * args.test_size))
    X_train, X_test = X[:-n_test], X[-n_test:]
    y_train, y_test = y[:-n_test], y[-n_test:]
    print(f"   Split temporal: treino={len(X_train)}  teste={len(X_test)}")

    # Balanceamento via scale_pos_weight
    n_pos = max(1, int(y_train.sum()))
    n_neg = max(1, int((1 - y_train).sum()))
    scale = n_neg / n_pos
    print(f"   scale_pos_weight (neg/pos) = {scale:.2f}")

    modelo = XGBClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale,
        random_state=args.seed,
        n_jobs=-1,
        tree_method="hist",
    )

    print("[*] Treinando XGBoost...")
    modelo.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    # Avaliação
    pred_train = modelo.predict(X_train)
    pred_test = modelo.predict(X_test)
    proba_train = modelo.predict_proba(X_train)
    proba_test = modelo.predict_proba(X_test)

    acc_train = accuracy_score(y_train, pred_train)
    acc_test = accuracy_score(y_test, pred_test)
    try:
        ll_train = log_loss(y_train, proba_train, labels=[0, 1])
        ll_test = log_loss(y_test, proba_test, labels=[0, 1])
    except ValueError:
        ll_train = ll_test = float("nan")

    print()
    print(f"=== Resultados ===")
    print(f"   Treino:  acc={acc_train:.3f}  log-loss={ll_train:.3f}")
    print(f"   Teste :  acc={acc_test:.3f}  log-loss={ll_test:.3f}")
    print()
    print("--- Classification report (teste): ---")
    print(classification_report(
        y_test, pred_test,
        labels=[0, 1],
        target_names=["PUT_win", "CALL_win"],
        zero_division=0,
    ))

    # Importância das features
    importancias = modelo.feature_importances_
    pares = sorted(zip(FEATURES, importancias), key=lambda p: p[1], reverse=True)
    print("--- Top features (gain relativo): ---")
    for nome, imp in pares[:8]:
        print(f"   {nome:<14} {imp:.4f}")

    # Salva modelo + metadados
    MODELO.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": modelo,
        "meta": {
            "treinado_em": datetime.now().isoformat(timespec="seconds"),
            "n_amostras": int(len(X)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "acc_train": float(acc_train),
            "acc_test": float(acc_test),
            "log_loss_test": float(ll_test) if ll_test == ll_test else None,
            "features": FEATURES,
            "params": {
                "n_estimators": args.n_estimators,
                "max_depth": args.max_depth,
                "learning_rate": args.learning_rate,
                "scale_pos_weight": float(scale),
            },
        },
    }
    joblib.dump(payload, MODELO)
    print(f"\n[OK] Modelo salvo em {MODELO}")
    print("   Para usar no app: ML_ENABLED=true no .env (e reinicie).")


if __name__ == "__main__":
    main()
