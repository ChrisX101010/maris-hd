"""Real-model quickstart - run this on your machine (WSL) where weights live.

Trains the hallucination probe on a CSV of (prompt, response, label) using a
local HuggingFace causal LM, sweeps a couple of layers, and reports honest
k-fold metrics vs the majority baseline.

Example:
    python examples/quickstart.py --model gpt2 --csv data/dataset.csv
    python examples/quickstart.py --model Qwen/Qwen2.5-0.5B --csv data/dataset.csv --layers -1 -4 -8
"""
import argparse
import numpy as np
import pandas as pd

from maris_hd.capture import capture_dataset
from maris_hd.aggregation import build_X
from maris_hd.probe import HallucinationProbe
from maris_hd.splitting import stratified_kfold
from maris_hd.evaluate import evaluate, majority_baseline, summarize_folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--csv", required=True, help="cols: prompt,response,label")
    ap.add_argument("--layers", type=int, nargs="+", default=[-1])
    ap.add_argument("--pooling", default="mean", choices=["mean", "last", "max"])
    ap.add_argument("--geometric", action="store_true")
    ap.add_argument("--pca", type=int, default=0, help="0 disables PCA")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"Using device: {device}")

    df = pd.read_csv(args.csv)
    y = df["label"].astype(int).to_numpy()
    print(f"Loaded {len(df)} rows  |  positive rate {y.mean():.3f}")

    print("Capturing hidden states (this is the slow part)...")
    acts = capture_dataset(model, tok, df["prompt"].tolist(),
                           df["response"].tolist())
    X = build_X(acts, layers=args.layers, pooling=args.pooling,
                geometric=args.geometric)
    print(f"Feature matrix: {X.shape}")

    fold_m = []
    for tr, va in stratified_kfold(y, n_splits=args.folds, seed=0):
        probe = HallucinationProbe(use_pca=bool(args.pca),
                                   n_components=args.pca or 64).fit(X[tr], y[tr])
        fold_m.append(evaluate(y[va], probe.predict(X[va]),
                               probe.predict_proba(X[va])))
    summary = summarize_folds(fold_m)
    base = majority_baseline(y, y)

    print("\n=== Results (k-fold mean +/- std) ===")
    for k in ("accuracy", "f1", "auroc"):
        print(f"  {k:9s} {summary[k+'_mean']:.3f} +/- {summary[k+'_std']:.3f}")
    print(f"  majority baseline accuracy: {base['accuracy']:.3f}")


if __name__ == "__main__":
    main()
