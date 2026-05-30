"""Synthetic tests - run without downloading any model.

These exercise every model-INDEPENDENT path: aggregation math, the probe,
stratified splitting, metrics, the on/off harness, and the detector's
orchestration (via an injected fake capture function). The real model capture
is validated on your machine where the weights live.

Run:  python -m pytest tests/ -q     (or)     python tests/test_synthetic.py
"""
import numpy as np

from maris_hd.aggregation import aggregate, build_X
from maris_hd.probe import HallucinationProbe
from maris_hd.splitting import stratified_kfold, stratified_holdout
from maris_hd.evaluate import evaluate, majority_baseline, summarize_folds
from maris_hd.harness import run_toggle
from maris_hd.detector import HallucinationDetector

RNG = np.random.default_rng(0)
N_LAYERS, HIDDEN = 6, 32   # tiny stand-in for a real (24, 896) model


def _fake_acts(signal: float, n_tokens=None):
    """Fake (n_layers+1, n_tokens, hidden). `signal` shifts the last layer so
    the two classes are linearly separable - lets us check the probe learns."""
    n_tokens = n_tokens or int(RNG.integers(3, 12))
    acts = RNG.normal(0, 1, size=(N_LAYERS + 1, n_tokens, HIDDEN))
    acts[-1] += signal            # plant the signal in the last layer
    return acts


def test_aggregate_shapes():
    a = _fake_acts(0.0, n_tokens=7)
    assert aggregate(a, layers=(-1,), pooling="mean").shape == (HIDDEN,)
    assert aggregate(a, layers=(-1, -2), pooling="last").shape == (2 * HIDDEN,)
    # geometric adds 2 features (norm + token-var) per layer
    assert aggregate(a, layers=(-1,), pooling="max", geometric=True).shape == (HIDDEN + 2,)
    print("ok  aggregate shapes")


def test_pooling_variants():
    a = _fake_acts(0.0, n_tokens=5)
    for how in ("mean", "last", "max"):
        v = aggregate(a, layers=(-1,), pooling=how)
        assert v.shape == (HIDDEN,) and np.isfinite(v).all()
    print("ok  pooling variants")


def _make_dataset(n=200, sep=1.2):
    y = RNG.integers(0, 2, size=n)
    acts = [_fake_acts(sep if lbl == 1 else 0.0) for lbl in y]
    return acts, y


def test_probe_learns_separable_signal():
    acts, y = _make_dataset(n=240, sep=1.5)
    X = build_X(acts, layers=(-1,), pooling="mean")
    tr, te = stratified_holdout(y, test_size=0.25, seed=1)
    probe = HallucinationProbe(classifier="logreg").fit(X[tr], y[tr])
    m = evaluate(y[te], probe.predict(X[te]), probe.predict_proba(X[te]))
    assert m["accuracy"] > 0.8, m
    assert m["auroc"] > 0.85, m
    print(f"ok  probe learns  acc={m['accuracy']:.3f} auroc={m['auroc']:.3f}")


def test_pca_path_runs():
    acts, y = _make_dataset(n=150, sep=1.5)
    X = build_X(acts, layers=(-1, -2), pooling="mean")
    probe = HallucinationProbe(use_pca=True, n_components=16).fit(X, y)
    assert probe.predict_proba(X).shape == (len(y),)
    print("ok  pca path runs")


def test_kfold_is_stratified_and_covers_all():
    acts, y = _make_dataset(n=120)
    folds = stratified_kfold(y, n_splits=5, seed=0)
    assert len(folds) == 5
    seen = set()
    for tr, va in folds:
        assert set(tr).isdisjoint(set(va))          # no leakage
        seen |= set(va)
        # each fold roughly preserves the class ratio
        assert abs(y[va].mean() - y.mean()) < 0.15
    assert seen == set(range(len(y)))               # every sample validated once
    print("ok  stratified k-fold, no leakage")


def test_majority_baseline():
    y_tr = np.array([0, 0, 0, 1])
    y_ev = np.array([0, 0, 1, 1])
    m = majority_baseline(y_tr, y_ev)
    assert abs(m["accuracy"] - 0.5) < 1e-9
    print("ok  majority baseline")


def test_full_kfold_beats_baseline():
    acts, y = _make_dataset(n=300, sep=1.4)
    X = build_X(acts, layers=(-1,), pooling="mean")
    fold_m = []
    for tr, va in stratified_kfold(y, n_splits=5, seed=2):
        probe = HallucinationProbe().fit(X[tr], y[tr])
        fold_m.append(evaluate(y[va], probe.predict(X[va]),
                               probe.predict_proba(X[va])))
    s = summarize_folds(fold_m)
    base = majority_baseline(y, y)["accuracy"]
    assert s["accuracy_mean"] > base + 0.15, (s, base)
    print(f"ok  k-fold acc={s['accuracy_mean']:.3f}+/-{s['accuracy_std']:.3f} "
          f"(baseline {base:.3f})")


def test_detector_with_injected_capture():
    """End-to-end orchestration without a real model: inject a fake capture."""
    acts, y = _make_dataset(n=160, sep=1.6)
    # map (prompt, response) -> precomputed fake activations
    store = {f"ex{i}": acts[i] for i in range(len(acts))}
    capture_fn = lambda p, r: store[p]
    prompts = [f"ex{i}" for i in range(len(acts))]
    responses = ["" for _ in acts]

    det = HallucinationDetector(layers=(-1,), pooling="mean",
                                capture_fn=capture_fn, enabled=True)
    det.fit(prompts, responses, y)
    p = det.detect(prompts[0], responses[0])
    assert 0.0 <= p <= 1.0
    # toggle OFF -> pass-through, NaN, no probe compute
    det.enabled = False
    assert np.isnan(det.detect(prompts[0], responses[0]))
    print("ok  detector orchestration + on/off toggle")


def test_harness_timing():
    res = run_toggle(answer_fn=lambda p: "ans",
                     detect_fn=lambda p, r: 0.3,
                     prompts=["a", "b", "c"], enabled=True)
    assert res["enabled"] and len(res["answers"]) == 3
    assert res["timing"]["total_s"] >= 0
    off = run_toggle(lambda p: "ans", lambda p, r: 0.3, ["a"], enabled=False)
    assert off["halluc_prob"] is None
    print("ok  on/off harness timing")


def test_response_token_start():
    from maris_hd.capture import response_token_start
    # clean case: response starts right after the shared prefix
    assert response_token_start([1, 2, 3], [1, 2, 3, 4, 5]) == 3
    # boundary merge: full diverges earlier than len(prompt_ids)
    assert response_token_start([1, 2, 9], [1, 2, 7, 8]) == 2
    # added BOS / specials don't matter, common-prefix handles it
    assert response_token_start([0, 1, 2], [0, 1, 2, 3]) == 3
    # empty/degenerate response still leaves >= 1 token
    assert response_token_start([1, 2, 3], [1, 2, 3]) == 2
    print("ok  response-token boundary (common-prefix)")


def test_probe_save_load_roundtrip(tmp_path="/tmp"):
    import os
    acts, y = _make_dataset(n=120, sep=1.5)
    X = build_X(acts, layers=(-1,), pooling="mean")
    probe = HallucinationProbe().fit(X, y)
    p1 = probe.predict_proba(X)
    fp = os.path.join(tmp_path, "probe.joblib")
    probe.save(fp)
    p2 = HallucinationProbe.load(fp).predict_proba(X)
    assert np.allclose(p1, p2)
    print("ok  probe save/load roundtrip")


def test_detector_save_load_roundtrip(tmp_path="/tmp"):
    import os
    acts, y = _make_dataset(n=140, sep=1.6)
    store = {f"ex{i}": acts[i] for i in range(len(acts))}
    capture_fn = lambda p, r: store[p]
    prompts = [f"ex{i}" for i in range(len(acts))]
    responses = ["" for _ in acts]
    det = HallucinationDetector(layers=(-1,), pooling="mean", capture_fn=capture_fn)
    det.fit(prompts, responses, y)
    before = det.detect(prompts[0], responses[0])
    fp = os.path.join(tmp_path, "det.joblib")
    det.save(fp)
    det2 = HallucinationDetector.load(fp, capture_fn=capture_fn)
    after = det2.detect(prompts[0], responses[0])
    assert abs(before - after) < 1e-9
    print("ok  detector save/load roundtrip")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("\nAll synthetic tests passed.")
