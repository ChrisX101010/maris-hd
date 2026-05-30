"""Splitting strategies. Stratified so the (often imbalanced) label ratio is
preserved across folds - important on small datasets.
"""
from __future__ import annotations
from typing import List, Tuple
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split


def stratified_kfold(y, n_splits: int = 5, seed: int = 0
                     ) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return a list of (train_idx, val_idx) folds."""
    y = np.asarray(y).astype(int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def stratified_holdout(y, test_size: float = 0.2, seed: int = 0
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """Single stratified train/test index split."""
    y = np.asarray(y).astype(int)
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=test_size, stratify=y,
                              random_state=seed)
    return tr, te
