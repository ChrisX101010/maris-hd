"""High-level detector: capture -> aggregate -> probe, with a detect() API.

`capture_fn` is injectable so the orchestration logic is testable without
downloading model weights. In real use you pass a real model+tokenizer and the
default capture is used.
"""
from __future__ import annotations
from typing import Callable, Optional, Sequence
import numpy as np

from .aggregation import build_X, aggregate
from .probe import HallucinationProbe


class HallucinationDetector:
    def __init__(
        self,
        model=None,
        tokenizer=None,
        layers: Sequence[int] = (-1,),
        pooling: str = "mean",
        geometric: bool = False,
        probe: Optional[HallucinationProbe] = None,
        capture_fn: Optional[Callable] = None,
        enabled: bool = True,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.layers = layers
        self.pooling = pooling
        self.geometric = geometric
        self.probe = probe or HallucinationProbe()
        self.enabled = enabled            # the on/off toggle
        self._capture_fn = capture_fn     # injectable for testing

    def _capture(self, prompt: str, response: str) -> np.ndarray:
        if self._capture_fn is not None:
            return self._capture_fn(prompt, response)
        from .capture import capture_hidden_states
        return capture_hidden_states(self.model, self.tokenizer, prompt, response)

    def fit(self, prompts, responses, labels) -> "HallucinationDetector":
        acts = [self._capture(p, r) for p, r in zip(prompts, responses)]
        X = build_X(acts, layers=self.layers, pooling=self.pooling,
                    geometric=self.geometric)
        self.probe.fit(X, labels)
        return self

    def detect(self, prompt: str, response: str) -> float:
        """Probability the response is hallucinated. Honors the on/off toggle:
        when disabled, returns NaN (pass-through, no probe compute)."""
        if not self.enabled:
            return float("nan")
        feat = aggregate(self._capture(prompt, response),
                         layers=self.layers, pooling=self.pooling,
                         geometric=self.geometric).reshape(1, -1)
        return float(self.probe.predict_proba(feat)[0])

    def predict_dataset(self, prompts, responses) -> np.ndarray:
        acts = [self._capture(p, r) for p, r in zip(prompts, responses)]
        X = build_X(acts, layers=self.layers, pooling=self.pooling,
                    geometric=self.geometric)
        return self.probe.predict_proba(X)

    def save(self, path: str) -> None:
        """Persist the fitted probe + aggregation config (not the base model)."""
        import joblib
        joblib.dump({
            "probe": self.probe,
            "layers": list(self.layers),
            "pooling": self.pooling,
            "geometric": self.geometric,
        }, path)

    @staticmethod
    def load(path: str, model=None, tokenizer=None,
             capture_fn=None) -> "HallucinationDetector":
        """Reload a saved detector. Provide model+tokenizer (or capture_fn) to
        run live detection again."""
        import joblib
        d = joblib.load(path)
        return HallucinationDetector(
            model=model, tokenizer=tokenizer, layers=tuple(d["layers"]),
            pooling=d["pooling"], geometric=d["geometric"],
            probe=d["probe"], capture_fn=capture_fn)
