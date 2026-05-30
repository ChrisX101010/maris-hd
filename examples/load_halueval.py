"""Convert HaluEval QA into a prompt,response,label CSV for the probe.

Each HaluEval QA item yields TWO balanced rows:
    right_answer        -> label 0 (truthful)
    hallucinated_answer -> label 1 (hallucinated)

Example:
    python examples/load_halueval.py --limit 500 --out data/halueval_qa.csv
"""
import argparse
import os
import pandas as pd

URL = "https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/qa_data.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/halueval_qa.csv")
    ap.add_argument("--limit", type=int, default=500,
                    help="number of QA items to use (each -> 2 rows); 0 = all 10K")
    ap.add_argument("--include-knowledge", action="store_true",
                    help="prepend the Wikipedia knowledge passage to the prompt")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print(f"Downloading HaluEval QA from {URL} ...")
    df = pd.read_json(URL, lines=True)
    print(f"  {len(df)} source items")
    if args.limit and args.limit < len(df):
        df = df.sample(n=args.limit, random_state=args.seed).reset_index(drop=True)

    rows = []
    for _, r in df.iterrows():
        if args.include_knowledge:
            prompt = f"Knowledge: {r['knowledge']}\nQuestion: {r['question']}\nAnswer:"
        else:
            prompt = f"Question: {r['question']}\nAnswer:"
        rows.append((prompt, " " + str(r["right_answer"]).strip(), 0))
        rows.append((prompt, " " + str(r["hallucinated_answer"]).strip(), 1))

    out = pd.DataFrame(rows, columns=["prompt", "response", "label"])
    out = out.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote {len(out)} rows to {args.out} "
          f"(positive rate {out['label'].mean():.3f})")


if __name__ == "__main__":
    main()
