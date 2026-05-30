"""Config search: capture once, then search layers x pooling x pca and report
the best probe config ALONGSIDE the text-only baseline, so the headline number
always comes with its honest margin. Writes results.json for reproducibility.

Example:
    python examples/config_search.py --model Qwen/Qwen2.5-0.5B --csv data/matched.csv
"""
import argparse
import json
import numpy as np
import pandas as pd

from maris_hd.capture import capture_dataset
from maris_hd.aggregation import build_X
from maris_hd.probe import HallucinationProbe
from maris_hd.splitting import stratified_kfold
from maris_hd.evaluate import evaluate, summarize_folds, majority_baseline


def kfold_score(X, y, folds, use_pca, pca_n):
    fm = []
    for tr, va in stratified_kfold(y, n_splits=folds, seed=0):
        p = HallucinationProbe(use_pca=use_pca, n_components=pca_n).fit(X[tr], y[tr])
        fm.append(evaluate(y[va], p.predict(X[va]), p.predict_proba(X[va])))
    return summarize_folds(fm)


def text_baseline(text, y, folds):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    fm = []
    for tr, va in stratified_kfold(y, n_splits=folds, seed=0):
        pipe = Pipeline([("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
                         ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))])
        pipe.fit(text[tr], y[tr])
        fm.append(evaluate(y[va], pipe.predict(text[va]), pipe.predict_proba(text[va])[:, 1]))
    return summarize_folds(fm)["accuracy_mean"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.to("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(args.csv)
    y = df["label"].astype(int).to_numpy()
    print(f"Loaded {len(df)} rows | positive rate {y.mean():.3f}")
    print("Capturing hidden states once...")
    acts = capture_dataset(model, tok, df["prompt"].tolist(), df["response"].tolist())
    n_layers = acts[0].shape[0]

    txt = text_baseline(df["response"].astype(str).to_numpy(), y, args.folds)
    base = majority_baseline(y, y)["accuracy"]

    trials = []
    pooling_opts = ["mean", "last", "max"]
    # single best layer per pooling, then a mid-layer triple, with/without PCA
    layer_sets = [[li] for li in range(n_layers)]
    layer_sets += [[max(0, n_layers // 2 - 1), n_layers // 2, min(n_layers - 1, n_layers // 2 + 1)]]

    for pooling in pooling_opts:
        for layers in layer_sets:
            X = build_X(acts, layers=layers, pooling=pooling)
            for use_pca, pca_n in [(False, 0), (True, 64)]:
                s = kfold_score(X, y, args.folds, use_pca, pca_n)
                trials.append({"layers": layers, "pooling": pooling,
                               "pca": pca_n if use_pca else 0,
                               "accuracy": s["accuracy_mean"],
                               "auroc": s["auroc_mean"]})

    best = max(trials, key=lambda t: t["accuracy"])
    result = {
        "model": args.model, "n_rows": int(len(df)),
        "majority_baseline_acc": base,
        "text_tfidf_baseline_acc": txt,
        "best_config": best,
        "margin_over_text": best["accuracy"] - txt,
        "all_trials": sorted(trials, key=lambda t: -t["accuracy"])[:10],
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nmajority baseline   acc {base:.3f}")
    print(f"TF-IDF text baseline acc {txt:.3f}")
    print(f"BEST probe: layers={best['layers']} pooling={best['pooling']} "
          f"pca={best['pca']}  ->  acc {best['accuracy']:.3f} auroc {best['auroc']:.3f}")
    print(f"HONEST MARGIN over text baseline: {best['accuracy'] - txt:+.3f}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
