"""Rank classification: score every label by the log-probability the LLM gives
to the label text, instead of asking it to free-generate JSON with a numeric id.

Why: a 0.6B model asked for `{"intent": <id>}` collapses onto one id (the old
runs predicted id 0 for 906/928 questions). Scoring the 14 closed-set label
strings removes id bias, JSON-format failures and invalid outputs entirely.
"""
import copy
from typing import Dict, List, Sequence


def score_candidates(model, prompt_ids: Sequence[int],
                     candidates: Sequence[Sequence[int]],
                     length_normalize: bool = False) -> List[float]:
    """Return log P(candidate | prompt) for each candidate token-id list.

    The prompt is encoded once; each candidate re-uses a copy of its KV cache.
    """
    import torch

    device = next(model.parameters()).device
    ids = torch.tensor([list(prompt_ids)], device=device)
    with torch.inference_mode():
        out = model(input_ids=ids, use_cache=True)
        past = out.past_key_values
        first_lp = out.logits[0, -1].float().log_softmax(-1)

        scores = []
        for cand in candidates:
            cand = list(cand)
            total = first_lp[cand[0]].item()
            if len(cand) > 1:
                cache = copy.deepcopy(past)
                tail = torch.tensor([cand[:-1]], device=device)
                o = model(input_ids=tail, past_key_values=cache, use_cache=True)
                lps = o.logits[0].float().log_softmax(-1)
                for i in range(len(cand) - 1):
                    total += lps[i, cand[i + 1]].item()
            scores.append(total / len(cand) if length_normalize else total)
    return scores


def pick(labels: Sequence[str], scores: Sequence[float]) -> Dict[str, float]:
    return dict(zip(labels, scores))
