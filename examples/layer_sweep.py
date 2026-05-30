"""Layer sweep - find which depth carries the hallucination signal.

Captures hidden states ONCE, then evaluates the probe using each layer alone,
printing an accuracy-by-layer table. The wrong layer is usually the biggest
thing holding accuracy down, so run this before tuning anything else.

Example:
    python examples/layer_sweep.py --model Qwen/Qwen2.5-0.5B --csv data/dataset.csv
"""
import argparse
import numpy as np
import pandas as pd

from maris_hd.capture import capture_dataset
from maris_hd.aggregation import build_X
from maris_hd.probe import HallucinationProbe
from maris_hd.splitting import stratified_kfold
from maris_hd.evaluate import evaluate, summarize_folds, majority_baseline


def eval_single_layer(acts, y, layer, pooling, folds, pca):
    X = build_X(acts, layers=[layer], pooling=pooling)
    fold_m = []
    for tr, va in stratified_kfold(y, n_splits=folds, seed=0):
        probe = HallucinationProbe(use_pca=bool(pca),
                                   n_components=pca or 64).fit(X[tr], y[tr])
        fold_m.append(evaluate(y[va], probe.predict(X[va]),
                               probe.predict_proba(X[va])))
    return summarize_folds(fold_m)


def run_sweep(acts, y, pooling="mean", folds=5, pca=0):
    n_layers = acts[0].shape[0]            # index 0 = embeddings, 1..N = blocks
    base = majority_baseline(y, y)["accuracy"]
    print(f"\nSweeping {n_layers} layers (0 = embeddings). "
          f"Baseline acc = {base:.3f}\n")
    print(f"{'layer':>6} {'acc':>8} {'auroc':>8}")
    results = []
    for li in range(n_layers):
        s = eval_single_layer(acts, y, li, pooling, folds, pca)
        results.append((li, s["accuracy_mean"], s["auroc_mean"]))
        print(f"{li:>6} {s['accuracy_mean']:>8.3f} {s['auroc_mean']:>8.3f}")
    best = max(results, key=lambda r: r[1])
    print(f"\nBest single layer: {best[0]}  "
          f"(acc {best[1]:.3f}, auroc {best[2]:.3f})")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--pooling", default="mean", choices=["mean", "last", "max"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--pca", type=int, default=0)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    df = pd.read_csv(args.csv)
    y = df["label"].astype(int).to_numpy()
    print(f"Loaded {len(df)} rows | positive rate {y.mean():.3f} | device {device}")
    print("Capturing hidden states once...")
    acts = capture_dataset(model, tok, df["prompt"].tolist(),
                           df["response"].tolist())

    best = run_sweep(acts, y, args.pooling, args.folds, args.pca)
    print(f"\nTry it:  python examples/quickstart.py --model {args.model} "
          f"--csv {args.csv} --layers {best[0]} --pooling {args.pooling}")


if __name__ == "__main__":
    main()
