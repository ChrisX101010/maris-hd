"""On/off harness - your original 'unbiased eval' idea, repurposed for the probe.

For a *detector*, the meaningful A/B is not base-vs-wrapper; it's:
    detector ON   -> you get the model's answer PLUS a hallucination flag
    detector OFF  -> pass-through, no probe overhead

This harness runs both and reports the added latency so you can answer the
only question that matters: 'is the probe worth its cost?'
"""
from __future__ import annotations
from typing import Callable, List, Dict, Any
import time


def run_toggle(
    answer_fn: Callable[[str], str],
    detect_fn: Callable[[str, str], float],
    prompts: List[str],
    enabled: bool = True,
) -> Dict[str, Any]:
    """answer_fn(prompt) -> response ; detect_fn(prompt, response) -> p_halluc.

    Returns answers, optional flags, and timing so ON vs OFF is comparable.
    """
    answers, flags = [], []
    t0 = time.perf_counter()
    answer_time = 0.0
    detect_time = 0.0

    for p in prompts:
        ta = time.perf_counter()
        ans = answer_fn(p)
        answer_time += time.perf_counter() - ta
        answers.append(ans)

        if enabled:
            td = time.perf_counter()
            flags.append(float(detect_fn(p, ans)))
            detect_time += time.perf_counter() - td

    total = time.perf_counter() - t0
    return {
        "enabled": enabled,
        "answers": answers,
        "halluc_prob": flags if enabled else None,
        "timing": {
            "total_s": total,
            "answer_s": answer_time,
            "detect_s": detect_time if enabled else 0.0,
            "overhead_pct": (100.0 * detect_time / answer_time)
                            if (enabled and answer_time > 0) else 0.0,
        },
    }
