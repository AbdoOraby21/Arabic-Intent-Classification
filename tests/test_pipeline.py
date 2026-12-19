"""Pipeline sanity checks. Run: python -m pytest tests -q"""
import json
from pathlib import Path

import pandas as pd
import pytest

from src.intent_classifier import (ExampleRetriever, build_messages, load_labels)
from src.text_utils import normalize

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "dataset" / "splits"


def load(name):
    return pd.read_csv(SPLITS / f"{name}.csv", encoding="utf-8-sig")


def test_labels_are_the_14_arabic_names():
    labels = load_labels()
    assert len(labels) == 14 and "معلوماتي" in labels and "إعراب" in labels


def test_every_split_label_is_valid_and_ids_unique():
    labels, seen = set(load_labels()), set()
    for n in ("train", "validation", "test"):
        d = load(n)
        assert set(d["Intent"]) <= labels
        assert not seen & set(d["QuestionID"])
        seen |= set(d["QuestionID"])
    assert len(seen) == 4640


def test_no_normalised_text_leakage_between_splits():
    g = {n: set(load(n)["QuestionText"].map(normalize)) for n in ("train", "validation", "test")}
    assert not g["train"] & g["validation"]
    assert not g["train"] & g["test"]
    assert not g["validation"] & g["test"]


def test_review_decisions_are_in_the_data():
    d = pd.concat([load(n) for n in ("train", "validation", "test")]).set_index("QuestionID")
    assert d.at[3732, "Intent"] == "ترتيب"
    assert d.at[1005, "Intent"] == "اختيار"


def test_retriever_returns_k_relevant_examples():
    tr = load("train")
    r = ExampleRetriever(tr)
    ex = r.top_k("اعرب الجملة التالية: الولد مجتهد", 5)
    assert len(ex) == 5 and all(e["intent"] for e in ex)
    assert sum(e["intent"] == "إعراب" for e in ex) >= 4


def test_prompt_has_no_numeric_id_example():
    msgs = build_messages("ما عاصمة مصر؟", load_labels(), [{"question": "x", "intent": "معلوماتي"}])
    text = json.dumps(msgs, ensure_ascii=False)
    assert '"intent": 0' not in text and "intent_id" not in text
    assert msgs[-1]["content"].endswith("التصنيف:")


def test_score_candidates_matches_full_sequence_logprob():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from src.scoring import score_candidates

    cfg = transformers.Qwen3Config(vocab_size=50, hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, head_dim=8)
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(cfg).eval()
    prompt = [3, 5, 7, 9, 11, 13]
    cands = [[4], [8, 2], [1, 6, 10]]
    got = score_candidates(model, prompt, cands)
    for cand, g in zip(cands, got):
        ids = torch.tensor([prompt + cand])
        lps = model(ids).logits[0].float().log_softmax(-1)
        want = sum(lps[len(prompt) - 1 + i, t].item() for i, t in enumerate(cand))
        assert abs(g - want) < 1e-3
