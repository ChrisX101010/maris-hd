"""Length-control filter: break the length<->label correlation so the probe
can't cheat. Bins responses by length and downsamples within each bin so both
classes are length-balanced. Re-run the sweep on the output to see the TRUE
model-internal signal.
"""
import argparse
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="data/halueval_qa_lenmatched.csv")
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    df = pd.read_csv(args.csv)
    df["_len"] = df["response"].astype(str).str.len()
    df["_bin"] = pd.qcut(df["_len"], q=args.bins, labels=False, duplicates="drop")

    keep = []
    for b, g in df.groupby("_bin"):
        vc = g["label"].value_counts()
        if len(vc) < 2:
            continue                                  # bin has only one class; skip
        n = int(vc.min())                             # balance classes in this bin
        for lbl in (0, 1):
            idx = g.index[g["label"] == lbl].to_numpy()
            keep.extend(rng.choice(idx, size=n, replace=False))
    out = df.loc[keep].drop(columns=["_len", "_bin"]).sample(
        frac=1.0, random_state=args.seed).reset_index(drop=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote {len(out)} length-matched rows to {args.out} "
          f"(positive rate {out['label'].mean():.3f})")


if __name__ == "__main__":
    main()
