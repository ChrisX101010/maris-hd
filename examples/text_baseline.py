"""Text-only baselines: how much 'hallucination' signal is surface text artifact
(words/length) vs the model's hidden states? If TF-IDF on the response alone -
no model - scores near the probe, the probe is partly reading dataset artifacts.
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from maris_hd.splitting import stratified_kfold
from maris_hd.evaluate import evaluate, summarize_folds, majority_baseline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    df = pd.read_csv(args.csv)
    y = df["label"].astype(int).to_numpy()
    text = df["response"].astype(str).to_numpy()
    base = majority_baseline(y, y)["accuracy"]

    fold_m = []
    for tr, va in stratified_kfold(y, n_splits=args.folds, seed=0):
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))])
        pipe.fit(text[tr], y[tr])
        fold_m.append(evaluate(y[va], pipe.predict(text[va]),
                               pipe.predict_proba(text[va])[:, 1]))
    s = summarize_folds(fold_m)

    lengths = np.array([[len(t)] for t in text])
    lm = []
    for tr, va in stratified_kfold(y, n_splits=args.folds, seed=0):
        clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(lengths[tr], y[tr])
        lm.append(evaluate(y[va], clf.predict(lengths[va]),
                           clf.predict_proba(lengths[va])[:, 1]))
    ls = summarize_folds(lm)

    print(f"majority baseline      acc {base:.3f}")
    print(f"length-only            acc {ls['accuracy_mean']:.3f}  auroc {ls['auroc_mean']:.3f}")
    print(f"TF-IDF text-only       acc {s['accuracy_mean']:.3f}  auroc {s['auroc_mean']:.3f}")


if __name__ == "__main__":
    main()
