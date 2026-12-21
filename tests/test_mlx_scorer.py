"""Exercise the production scorer with small, offline MLX models."""
from __future__ import annotations

import itertools
import json
import math
from types import SimpleNamespace

import pytest

from wakesym.cli import DEMO_CASES
from wakesym.mlx_scorer import LocalMLXWakeScorer, build_prompt_tokens


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return json.loads(messages[-1]["content"])["candidate"]["name"]

    def encode(self, text, **kwargs):
        if text in ("A", "B"):
            return [6 if text == "A" else 1]
        # Make the first position favor the opposite answer from the last.
        return [1, 6] if text == "Micachoice#" else [6, 1]


def test_round_before_threshold_and_preserve_roster_order(monkeypatch):
    scorer = object.__new__(LocalMLXWakeScorer)
    scores = iter([0.4999996, 0.4999994, 0.75])
    monkeypatch.setattr(scorer, "score_candidate", lambda *_: (next(scores), 1.234))
    result = scorer.score_turn(DEMO_CASES[0])
    assert result["scores"] == {"Mica": 0.5, "Tern": 0.499999, "Vole": 0.75}
    assert result["wake"] == ["Mica", "Vole"]
    assert result["per_candidate_ms"] == dict.fromkeys(result["scores"], 1.23)


@pytest.mark.parametrize("kind", ["tied", "linear", "quantized", "custom"])
def test_native_projection_against_full_vocabulary(monkeypatch, kind):
    mx = pytest.importorskip("mlx.core")
    mlx_lm = pytest.importorskip("mlx_lm")
    import mlx.nn as nn

    class CustomHead(nn.Linear):
        def __call__(self, x):
            return -super().__call__(x)

    class Backbone:
        def __call__(self, x):
            return self.embed_tokens(x)

    class Model:
        full_calls = 0

        def __call__(self, x):
            self.full_calls += 1
            hidden = self.model(x)
            if self.args.tie_word_embeddings:
                return self.model.embed_tokens.as_linear(hidden)
            return self.lm_head(hidden)

    model = Model()
    model.model = Backbone()
    model.args = SimpleNamespace(tie_word_embeddings=kind == "tied")
    embedding = nn.Embedding(8, 64)
    embedding.weight = mx.eye(8, 64)
    if kind == "tied":
        embedding.weight = embedding.weight.astype(mx.bfloat16)
        embedding = embedding.to_quantized(group_size=64, bits=8)
    else:
        head = (CustomHead if kind == "custom" else nn.Linear)(64, 8)
        head.weight = mx.eye(8, 64)
        head.bias = mx.arange(8, dtype=mx.float32) / 16
        model.lm_head = head.to_quantized(group_size=64, bits=4) if kind == "quantized" else head
    model.model.embed_tokens = embedding

    def vocabulary_bytes():
        return {key: bytes(value.view(mx.uint8).flatten().tolist())
                for key, value in embedding.parameters().items()}

    before = vocabulary_bytes()
    # Cover both the wrapped Qwen model and a direct language model.
    wrapped = SimpleNamespace(language_model=model) if kind == "tied" else model
    monkeypatch.setattr(mlx_lm, "load", lambda _: (wrapped, Tokenizer()))
    scorer = LocalMLXWakeScorer("fixture")
    if kind == "tied":
        assert scorer._projection[0].dtype == mx.bfloat16
    case = DEMO_CASES[0]
    expected = {}
    for cand in case["candidates"]:
        tokens = build_prompt_tokens(scorer.tokenizer, case, cand)
        logits = model(mx.array([tokens]))[0, -1]
        a, b = logits[6].item(), logits[1].item()
        reference = 1 / (1 + math.exp(b - a))
        calls = model.full_calls
        actual, _ = scorer.score_candidate(case, cand)
        assert model.full_calls == calls + int(kind == "custom")
        assert abs(actual - reference) <= 1e-6
        expected[cand["name"]] = round(actual, 6)

    for k in (2, 3):
        for order in itertools.permutations(case["candidates"][:k]):
            result = scorer.score_turn(dict(case, candidates=list(order)))
            scores = {c["name"]: expected[c["name"]] for c in order}
            assert result["scores"] == scores
            assert result["wake"] == [name for name, p in scores.items() if p >= 0.5]
    assert vocabulary_bytes() == before
