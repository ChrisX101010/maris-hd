"""Aggregation: turn variable-length activations into one fixed feature vector.

Two main knobs (sweep these):
  * which layer(s)  - mid-to-late layers usually carry the truthfulness signal
  * how to pool     - mean / last-token / max over the response tokens

Optional geometric features (add only if they lift the score):
  * activation norm of the pooled vector
  * variance across response tokens (how "spread" the trajectory is)
"""
from __future__ import annotations
from typing import Sequence, Optional
import numpy as np


def _pool(layer_acts: np.ndarray, how: str) -> np.ndarray:
    """layer_acts: (n_tokens, hidden) -> (hidden,)"""
    if how == "mean":
        return layer_acts.mean(axis=0)
    if how == "last":
        return layer_acts[-1]
    if how == "max":
        return layer_acts.max(axis=0)
    raise ValueError(f"unknown pooling '{how}' (use mean|last|max)")


def aggregate(
    hidden_states: np.ndarray,
    layers: Sequence[int] = (-1,),
    pooling: str = "mean",
    geometric: bool = False,
) -> np.ndarray:
    """Reduce one example's activations to a 1-D feature vector.

    Parameters
    ----------
    hidden_states : (n_layers+1, n_tokens, hidden)
    layers        : which layer indices to use (negative indexing allowed)
    pooling       : 'mean' | 'last' | 'max' over response tokens
    geometric     : append norm + token-variance summary features
    """
    feats = []
    for li in layers:
        layer_acts = hidden_states[li]                 # (n_tokens, hidden)
        pooled = _pool(layer_acts, pooling)            # (hidden,)
        feats.append(pooled)
        if geometric:
            norm = np.linalg.norm(pooled, keepdims=True)
            tok_var = layer_acts.var(axis=0).mean(keepdims=True)
            feats.extend([norm, tok_var])
    return np.concatenate(feats, axis=0)


def build_X(
    activations: Sequence[np.ndarray],
    layers: Sequence[int] = (-1,),
    pooling: str = "mean",
    geometric: bool = False,
) -> np.ndarray:
    """Stack per-example feature vectors into a design matrix (n_samples, n_feat)."""
    rows = [aggregate(a, layers=layers, pooling=pooling, geometric=geometric)
            for a in activations]
    return np.vstack(rows)
