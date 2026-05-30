# maris-hd — model-agnostic hidden-state hallucination probe

Reads a causal LM's internal activations while it answers, turns them into a
fixed-size feature vector, and trains a lightweight classifier to flag whether
the answer is hallucinated. Works on any local HuggingFace causal LM
(GPT-2, Pythia, Qwen2.5-0.5B, TinyLlama, …). Grew out of the activation-capture
methodology in [MARIS-probe](https://github.com/ChrisX101010/MARIS-probe).

## Pipeline

1. **Capture** (`maris_hd/capture.py`) — run `prompt + response` through the
   model with `output_hidden_states=True`, keep hidden states over the
   **response tokens only** (the prompt is masked out).
2. **Aggregate** (`maris_hd/aggregation.py`) — select layer(s), pool over
   response tokens (mean/last/max), optional geometric features.
3. **Probe** (`maris_hd/probe.py`) — `StandardScaler → optional PCA →
   LogisticRegression/MLP`.
4. **Evaluate** (`maris_hd/evaluate.py`) — stratified k-fold, accuracy/F1/AUROC
   vs a majority baseline.
5. **Toggle** (`maris_hd/harness.py`) — on/off harness measuring the probe's
   added latency.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[models]"
PYTHONPATH=. python tests/test_synthetic.py     # verifies all model-free logic
```

## Honest evaluation (read this before trusting any number)

Hidden-state hallucination probes are notoriously easy to fool: many benchmark
datasets have hallucinated answers that differ from correct ones in trivial
surface ways (length, phrasing), so a probe can score high without reading the
model at all. **Always sanity-check against text-only baselines.**

Worked example on HaluEval QA:

```bash
python examples/load_halueval.py --limit 3000 --out data/halueval_qa.csv
python examples/text_baseline.py --csv data/halueval_qa.csv          # length-only ~0.94 (!)
python examples/length_control.py --csv data/halueval_qa.csv --out data/matched.csv
python examples/text_baseline.py --csv data/matched.csv              # length-only ~0.49
python examples/layer_sweep.py  --model Qwen/Qwen2.5-0.5B --csv data/matched.csv --folds 5
```

On raw HaluEval, a classifier using **only the answer's character count** scores
~0.94 — so a probe's headline ~0.97 is mostly artifact. After length-control,
the length cheat drops to chance (~0.49), TF-IDF lands ~0.72, and the
hidden-state probe peaks ~0.85 (auroc ~0.91) at a mid layer. **The honest result
is the probe's margin over the text-only baselines on the length-matched set.**

## Example scripts

| script | purpose |
| --- | --- |
| `examples/load_halueval.py` | download HaluEval QA → balanced `prompt,response,label` CSV |
| `examples/length_control.py` | length-match the classes to kill the length artifact |
| `examples/text_baseline.py` | TF-IDF / length-only baselines (no model) |
| `examples/layer_sweep.py` | accuracy-by-layer table; finds the best depth |
| `examples/config_search.py` | search layers×pooling×pca; reports best config + honest margin over the text baseline; writes `results.json` |
| `examples/quickstart.py` | train + k-fold evaluate at a chosen layer |

## Library use

```python
from maris_hd.detector import HallucinationDetector
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")
model.to("cuda" if torch.cuda.is_available() else "cpu")

det = HallucinationDetector(model, tok, layers=(12,), pooling="mean")
det.fit(prompts, responses, labels)

det.enabled = True
p = det.detect("Question: capital of France?\nAnswer:", " Berlin.")  # ~high
det.enabled = False
p = det.detect(...)   # NaN — pass-through, no probe compute (the on/off toggle)

det.save("probe.joblib")                                  # persist fitted probe + config
det = HallucinationDetector.load("probe.joblib", model, tok)   # reload for live use
```

## Tests & CI

```bash
PYTHONPATH=. python tests/test_synthetic.py    # standalone
PYTHONPATH=. pytest tests/ -q                  # or via pytest
```

All model-free logic (aggregation, probe, splitting, metrics, harness, detector
orchestration, response-token boundary detection, save/load) is covered and runs
without downloading any weights. GitHub Actions runs the suite on every push
(`.github/workflows/ci.yml`).

## Tuning, in priority order

1. **Layer** — run the sweep; mid-to-late usually wins (layer ~12 for Qwen-0.5B).
2. **Pooling** — `mean` is a solid default; compare `last`/`max`.
3. **PCA / regularization** — `--pca 64` helps on higher-dim layers + small data.
4. **Geometric features** — `aggregate(..., geometric=True)`; keep only if it helps.
5. **MLP** — `HallucinationProbe(classifier="mlp")` only if logreg plateaus.

## Publishing

```bash
git init && git add . && git commit -m "maris-hd: hidden-state hallucination probe"
git branch -M main
git remote add origin https://github.com/ChrisX101010/maris-hd.git
git push -u origin main
```

## License

MIT.
