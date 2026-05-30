"""maris_hd - a model-agnostic, hidden-state hallucination probe.

Reads a causal LM's internal activations while it answers, turns them into a
fixed-size feature vector, and trains a lightweight classifier to flag whether
the answer is hallucinated. Works on any local HuggingFace causal LM.

Public API:
    capture_hidden_states  - grab response-token hidden states from a model
    aggregate / build_X    - turn activations into feature vectors
    HallucinationProbe     - the classifier (optional PCA + logreg/MLP)
    stratified_kfold       - leakage-safe split
    evaluate / majority_baseline - honest metrics
    HallucinationDetector  - high-level detect() API with on/off toggle
"""
from .aggregation import aggregate, build_X
from .probe import HallucinationProbe
from .splitting import stratified_kfold, stratified_holdout
from .evaluate import evaluate, majority_baseline, summarize_folds

__all__ = [
    "aggregate", "build_X", "HallucinationProbe",
    "stratified_kfold", "stratified_holdout",
    "evaluate", "majority_baseline", "summarize_folds",
]

__version__ = "0.1.0"
