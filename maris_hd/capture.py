"""Model-agnostic hidden-state capture.

The single most important detail here is RESPONSE-TOKEN MASKING: whether an
*answer* is hallucinated lives in the activations over the answer tokens, not
the question. So we locate where the response begins and keep only those
positions.

This module needs torch + transformers and a real model, so it is exercised on
your machine (where the weights live), not in unit tests.
"""
from __future__ import annotations
from typing import Optional, Sequence
import numpy as np


def response_token_start(prompt_ids: Sequence[int], full_ids: Sequence[int]) -> int:
    """Index in `full_ids` where the response begins.

    Tokenizers don't always satisfy tokens(prompt+response) ==
    tokens(prompt) + tokens(response) (boundary merges, added specials), so we
    take the longest common prefix of the two id sequences rather than trusting
    len(prompt_ids). Always returns a value that leaves >= 1 response token.
    """
    n = min(len(prompt_ids), len(full_ids))
    i = 0
    while i < n and prompt_ids[i] == full_ids[i]:
        i += 1
    # leave at least one response token; never start past the end
    return min(i, len(full_ids) - 1)


def capture_hidden_states(
    model,
    tokenizer,
    prompt: str,
    response: str,
    device: Optional[str] = None,
    max_length: int = 1024,
) -> np.ndarray:
    """Run `prompt + response` through the model and return the hidden states
    over the RESPONSE tokens only.

    Returns
    -------
    np.ndarray of shape (n_layers + 1, n_response_tokens, hidden_dim)
        Layer 0 is the embedding output; layers 1..N are the transformer
        blocks. The classifier later chooses which layer(s) to use.
    """
    import torch

    if device is None:
        device = next(model.parameters()).device

    # Tokenize prompt alone and the full sequence, then locate the response
    # start via longest-common-prefix (robust to boundary merges / specials).
    prompt_ids = tokenizer(prompt, truncation=True, max_length=max_length)["input_ids"]
    full = tokenizer(prompt + response, return_tensors="pt", truncation=True,
                     max_length=max_length)
    full_ids = full["input_ids"][0].tolist()
    start = response_token_start(prompt_ids, full_ids)

    full = {k: v.to(device) for k, v in full.items()}

    model.eval()
    with torch.no_grad():
        out = model(**full, output_hidden_states=True)

    # out.hidden_states: tuple of (n_layers+1) tensors, each (1, seq_len, hidden)
    hs = torch.stack(out.hidden_states, dim=0).squeeze(1)  # (L+1, seq, hidden)
    resp = hs[:, start:, :]
    return resp.float().cpu().numpy()


def capture_dataset(model, tokenizer, prompts, responses, **kwargs):
    """Capture hidden states for a list of (prompt, response) pairs.

    Returns a list of arrays (one per example); pass it to build_X to get the
    feature matrix. Kept as a list because response lengths differ.
    """
    acts = []
    for p, r in zip(prompts, responses):
        acts.append(capture_hidden_states(model, tokenizer, p, r, **kwargs))
    return acts
