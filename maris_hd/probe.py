"""HallucinationProbe - the lightweight binary classifier.

Design notes:
  * Start with logistic regression. On hidden states it is a strong, honest
    baseline and hard to overfit on small data.
  * StandardScaler first (activation scales vary across layers/models).
  * Optional PCA to compress high-dim features before classifying - helps when
    samples are few relative to hidden_dim. (This is the MARIS-probe PCA step,
    repurposed for supervised detection.)
  * Move to a small MLP only if logreg plateaus.
"""
from __future__ import annotations
from typing import Optional
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier


class HallucinationProbe:
    def __init__(
        self,
        classifier: str = "logreg",
        use_pca: bool = False,
        n_components: int = 64,
        C: float = 1.0,
        hidden_layer_sizes=(128,),
        seed: int = 0,
    ):
        self.classifier = classifier
        self.use_pca = use_pca
        self.n_components = n_components
        self.C = C
        self.hidden_layer_sizes = hidden_layer_sizes
        self.seed = seed
        self._pipe: Optional[Pipeline] = None

    def _build(self, n_features: int) -> Pipeline:
        steps = [("scaler", StandardScaler())]
        if self.use_pca:
            steps.append(("pca", PCA(
                n_components=min(self.n_components, n_features),
                random_state=self.seed)))
        if self.classifier == "logreg":
            clf = LogisticRegression(C=self.C, max_iter=2000,
                                     class_weight="balanced")
        elif self.classifier == "mlp":
            clf = MLPClassifier(hidden_layer_sizes=self.hidden_layer_sizes,
                                max_iter=500, random_state=self.seed)
        else:
            raise ValueError(f"unknown classifier '{self.classifier}'")
        steps.append(("clf", clf))
        return Pipeline(steps)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HallucinationProbe":
        self._pipe = self._build(X.shape[1])
        self._pipe.fit(X, np.asarray(y).astype(int))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._pipe.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probability of class 1 (hallucinated)."""
        return self._pipe.predict_proba(X)[:, 1]

    def save(self, path: str) -> None:
        import joblib
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "HallucinationProbe":
        import joblib
        return joblib.load(path)
