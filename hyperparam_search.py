"""Random search de hiperparâmetros do XGBoost com walk-forward CV.

Estratégia:
  - Carrega dataset (real + sintético via train_ml.carregar_dataset).
  - Para cada combo amostrado, faz walk-forward em 4 dobras temporais:
        treina nas dobras anteriores, valida na seguinte.
  - Score = média de log-loss nas dobras de validação (mais baixo é melhor).
  - Atualiza `data/ml_model.joblib` SEMPRE que encontrar combo melhor (assim
    podes interromper a qualquer hora e o melhor até agora estará salvo).
  - Append-only de cada combo testado em `data/hyperparam_search.jsonl`.

Uso:
    python hyperparam_search.py --horas 12
    python hyperparam_search.py --max-combos 200 --include-sinteticos
"""
from __future__ import annotations

import argparse
import json
import math
import time
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple
import concurrent.futures

# Optional GPU flag – will be used inside avaliar()

import numpy as np

from src.decisao.ml_predictor import FEATURES
from train_ml import carregar_dataset, MODELO

LOG_PATH = Path("data/hyperparam_search.jsonl")


# Espaço de busca (faixas com escala apropriada)
def amostrar_combo(rng: np.random.Generator) -> Dict[str, float]:
    return {
        "n_estimators": int(rng.choice([200, 400, 600, 800, 1200])),
        "max_depth": int(rng.integers(3, 11)),                   # 3..10
        "learning_rate": float(10 ** rng.uniform(-2.3, -1.0)),    # ~0.005..0.1
        "min_child_weight": int(rng.integers(1, 30)),
        "subsample": float(rng.uniform(0.6, 1.0)),
        "colsample_bytree": float(rng.uniform(0.6, 1.0)),
        "reg_alpha": float(10 ** rng.uniform(-3, 0.5)),           # ~0.001..3
        "reg_lambda": float(10 ** rng.uniform(-3, 0.5)),
    }


def walk_forward_splits(
    n: int, n_folds: int = 4
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Gera (idx_train, idx_val) com janela expandindo: cada dobra adiciona
    um bloco ao treino e usa o próximo como validação."""
    bloco = n // (n_folds + 1)
    splits = []
    for k in range(1, n_folds + 1):
        idx_train = np.arange(0, k * bloco)
        idx_val = np.arange(k * bloco, (k + 1) * bloco)
        if len(idx_val) == 0:
            break
        splits.append((idx_train, idx_val))
    return splits


def avaliar(combo: Dict, X: np.ndarray, y: np.ndarray, splits, seed: int) -> Dict:
    from sklearn.metrics import accuracy_score, log_loss
    from xgboost import XGBClassifier

    log_losses = []
    accs = []
    for idx_tr, idx_val in splits:
        n_pos = max(1, int(y[idx_tr].sum()))
        n_neg = max(1, int((1 - y[idx_tr]).sum()))
        scale = n_neg / n_pos
        device = "cuda" if USE_GPU else "cpu"
        modelo = XGBClassifier(
                n_estimators=combo["n_estimators"],
                max_depth=combo["max_depth"],
                learning_rate=combo["learning_rate"],
                min_child_weight=combo["min_child_weight"],
                subsample=combo["subsample"],
                colsample_bytree=combo["colsample_bytree"],
                reg_alpha=combo["reg_alpha"],
                reg_lambda=combo["reg_lambda"],
                objective="binary:logistic",
                eval_metric="logloss",
                scale_pos_weight=scale,
                random_state=seed,
                n_jobs=-1,
                tree_method="hist",
                device=device,
                verbosity=0,
            )
        modelo.fit(X[idx_tr], y[idx_tr], verbose=False)
        proba = modelo.predict_proba(X[idx_val])
        pred = modelo.predict(X[idx_val])
        try:
            ll = log_loss(y[idx_val], proba, labels=[0, 1])
        except ValueError:
            ll = float("nan")
        log_losses.append(ll)
        accs.append(accuracy_score(y[idx_val], pred))

    return {
        "log_loss_mean": float(np.nanmean(log_losses)),
        "log_loss_std": float(np.nanstd(log_losses)),
        "acc_mean": float(np.mean(accs)),
        "acc_std": float(np.std(accs)),
        "n_folds": len(splits),
    }


def treinar_final_e_salvar(
    melhor_combo: Dict, X: np.ndarray, y: np.ndarray, seed: int, meta_extra: Dict
) -> None:
    """Treina o modelo final em 80% (cronológico) e valida nos 20%, salva."""
    from sklearn.metrics import accuracy_score, log_loss
    from xgboost import XGBClassifier
    import joblib

    n_test = max(1, int(len(X) * 0.2))
    X_train, X_test = X[:-n_test], X[-n_test:]
    y_train, y_test = y[:-n_test], y[-n_test:]

    n_pos = max(1, int(y_train.sum()))
    n_neg = max(1, int((1 - y_train).sum()))
    scale = n_neg / n_pos

    modelo = XGBClassifier(
        n_estimators=melhor_combo["n_estimators"],
        max_depth=melhor_combo["max_depth"],
        learning_rate=melhor_combo["learning_rate"],
        min_child_weight=melhor_combo["min_child_weight"],
        subsample=melhor_combo["subsample"],
        colsample_bytree=melhor_combo["colsample_bytree"],
        reg_alpha=melhor_combo["reg_alpha"],
        reg_lambda=melhor_combo["reg_lambda"],
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale,
        random_state=seed,
        n_jobs=-1,
        tree_method="hist",
        verbosity=0,
    )
    modelo.fit(X_train, y_train, verbose=False)
    pred_test = modelo.predict(X_test)
    proba_test = modelo.predict_proba(X_test)
    acc_test = accuracy_score(y_test, pred_test)
    try:
        ll_test = log_loss(y_test, proba_test, labels=[0, 1])
    except ValueError:
        ll_test = float("nan")

    payload = {
        "model": modelo,
        "meta": {
            "treinado_em": datetime.now().isoformat(timespec="seconds"),
            "n_amostras": int(len(X)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "acc_train": float(accuracy_score(y_train, modelo.predict(X_train))),
            "acc_test": float(acc_test),
            "log_loss_test": float(ll_test) if ll_test == ll_test else None,
            "features": FEATURES,
            "params": melhor_combo,
            "fonte": "hyperparam_search",
            **meta_extra,
        },
    }
    joblib.dump(payload, MODELO)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--horas", type=float, default=12.0,
                        help="Tempo máximo de busca (default 12h)")
    parser.add_argument("--max-combos", type=int, default=10000,
                        help="Cap absoluto de combos testados")
    parser.add_argument("--n-folds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-sinteticos", action="store_true", default=True,
                        help="Inclui data/historico_sinteticos.jsonl (default ON)")
    parser.add_argument("--no-sinteticos", action="store_true",
                        help="Usa apenas histórico real")
    parser.add_argument("--workers", type=int, default=os.cpu_count(),
                        help="Número de processos paralelos (default = número de CPUs)")
    parser.add_argument("--max-candles", type=int, default=None,
                        help="Limita o número total de candles a serem usados (aplica após carregamento)")
    args = parser.parse_args()
    if args.no_sinteticos:
        args.include_sinteticos = False
    # Global flag for GPU usage accessible inside functions
    global USE_GPU
    USE_GPU = args.gpu
    
    print(f"[*] Carregando dataset (sinteticos={args.include_sinteticos})...")
    X, y, sem_feats, dojis, n_real, n_sint = carregar_dataset(
        incluir_sinteticos=args.include_sinteticos
    )
    # Limitar número de candles se solicitado
    if args.max_candles is not None and len(X) > args.max_candles:
        X = X[:args.max_candles]
        y = y[:args.max_candles]
        print(f"[!] Limitado a {args.max_candles:,} candles para a busca.")
    print(f"   {len(X):,} amostras (real={n_real:,}, sintético={n_sint:,})")
    print(f"   CALL_win={int(y.sum()):,}  PUT_win={int((1-y).sum()):,}")

    splits = walk_forward_splits(len(X), n_folds=args.n_folds)
    print(f"   {len(splits)} dobras walk-forward, "
          f"~{len(splits[0][0]):,}→{len(splits[-1][0]):,} treino, "
          f"{len(splits[0][1]):,} val por dobra")

    rng = np.random.default_rng(args.seed)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    inicio = time.time()
    deadline = inicio + args.horas * 3600

    melhor_score = float("inf")
    melhor_combo = None
    n_combos = 0
    print(f"\n[*] Busca iniciada — deadline em {args.horas:.1f}h "
          f"ou {args.max_combos} combos\n")
    print(f"{'#':>4} {'log-loss':>10} {'acc':>6} {'best ll':>10} "
          f"{'lr':>6} {'depth':>5} {'n_est':>5} {'tempo':>7}")
    print("-" * 80)

    # --------------------------------------------------------------
    # Parallel evaluation of combos using a process pool
    # --------------------------------------------------------------
    def _eval_one(combo_idx_combo):
        combo_idx, combo = combo_idx_combo
        t0 = time.time()
        try:
            res = avaliar(combo, X, y, splits, seed=args.seed)
        except Exception as e:
            print(f"   erro em combo {combo_idx}: {e}")
            return None
        dt = time.time() - t0
        score = res["log_loss_mean"]
        eh_melhor = score < melhor_score
        # Save best model if improved
        if eh_melhor:
            # Note: updating shared vars from workers is unsafe; we only record here
            pass
        # Write log entry (single writer from main process later)
        return {
            "combo_idx": combo_idx,
            "combo": combo,
            "metrics": res,
            "tempo_s": dt,
            "score": score,
            "eh_melhor": eh_melhor,
        }

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
        combo_counter = 0
        while time.time() < deadline and n_combos < args.max_combos:
            # Prepare a batch of combos to submit
            batch = []
            for _ in range(min(args.workers * 2, args.max_combos - n_combos)):
                combo_counter += 1
                combo = amostrar_combo(rng)
                batch.append((combo_counter, combo))
            # Submit batch
            future_to_combo = {executor.submit(_eval_one, item): item for item in batch}
            for future in concurrent.futures.as_completed(future_to_combo):
                result = future.result()
                if result is None:
                    continue
                n_combos += 1
                combo_idx = result["combo_idx"]
                combo = result["combo"]
                res = result["metrics"]
                dt = result["tempo_s"]
                score = result["score"]
                eh_melhor = result["eh_melhor"]

                # Update best combo (single‑threaded section)
                if eh_melhor:
                    melhor_score = score
                    melhor_combo = combo
                    try:
                        treinar_final_e_salvar(
                            combo, X, y, seed=args.seed,
                            meta_extra={
                                "search_combo_idx": combo_idx,
                                "log_loss_cv": score,
                                "acc_cv": res["acc_mean"],
                            },
                        )
                    except Exception as e:
                        print(f"   erro salvando modelo: {e}")

                # Append to log file (single writer)
                with LOG_PATH.open("a", encoding="utf-8") as fout:
                    fout.write(json.dumps({
                        "ts": datetime.now().isoformat(timespec="seconds"),
                        "combo_idx": combo_idx,
                        "combo": combo,
                        "metrics": res,
                        "tempo_s": dt,
                        "is_best": eh_melhor,
                    }) + "\n")

                # Console progress line
                marca = "★" if eh_melhor else " "
                print(
                    f"{combo_idx:>4}{marca} {score:>10.4f} {res['acc_mean']:>6.3f} "
                    f"{melhor_score:>10.4f} "
                    f"{combo['learning_rate']:>6.3f} {combo['max_depth']:>5d} "
                    f"{combo['n_estimators']:>5d} {dt:>6.1f}s"
                )

    dt_total = time.time() - inicio
    print()
    print(f"[*] Busca finalizada — {n_combos} combos em {dt_total/60:.1f} min")
    if melhor_combo:
        print(f"\n[*] Melhor combo (log-loss CV = {melhor_score:.4f}):")
        for k, v in melhor_combo.items():
            print(f"    {k:<20} {v}")
        print(f"\n[*] Modelo salvo em {MODELO}")
    else:
        print("[!] Nenhum combo concluído com sucesso.")


if __name__ == "__main__":
    main()
