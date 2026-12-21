"""Standalone Apple Silicon 4-bit MLX inference for WakeSym-4B v1.

Loads either a Hugging Face repo ID (e.g. `WellDunDun/wakesym-4b-v1-4bit-mlx`)
or a local MLX directory, builds canonical WakeSym focal-candidate prompts,
and extracts calibrated two-token wake probabilities `P(wake | c_i)` directly
from the final next-token logits over `choice#A` vs `choice#B`.
"""
from __future__ import annotations

import math
import time
from typing import Any

from wakesym.prompt import SYS_SYM, build_sym_user_json

DEFAULT_MLX_MODEL = "WellDunDun/wakesym-4b-v1-4bit-mlx"


def build_prompt_tokens(tokenizer: Any, case: dict[str, Any], cand: dict[str, Any]) -> list[int]:
    """Build exact Qwen3.5 disable-thinking prompt ending at `choice#`."""
    msgs = [
        {"role": "system", "content": SYS_SYM},
        {"role": "user", "content": build_sym_user_json(case, cand)},
    ]
    text = tokenizer.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt = text + "choice#"
    return list(tokenizer.encode(prompt, add_special_tokens=False))


def _decision_rows(mx: Any, lm: Any, ids: list[int]) -> tuple[Any, Any] | None:
    """Read the native A/B rows only for standard, unsharded MLX heads."""
    import mlx.nn as nn

    tied = getattr(getattr(lm, "args", None), "tie_word_embeddings", None)
    head = getattr(lm, "lm_head", None)
    if getattr(lm, "sharding_group", None) is not None:
        return None
    # Custom subclasses may transform logits beyond a plain affine projection.
    if tied is True and head is None:
        embedding = getattr(lm.model, "embed_tokens", None)
        if type(embedding) in (nn.Embedding, nn.QuantizedEmbedding):
            # Native gather dequantizes just these rows at the embedding's precision.
            return embedding(mx.array(ids)), None
    if tied is not False or type(head) not in (nn.Linear, nn.QuantizedLinear):
        return None

    indices = mx.array(ids)
    weight = head.weight[indices]
    if type(head) is nn.QuantizedLinear:
        offsets = head.biases[indices] if getattr(head, "biases", None) is not None else None
        weight = mx.dequantize(
            weight, head.scales[indices], offsets,
            group_size=head.group_size, bits=head.bits, mode=head.mode,
        )
    bias = head.bias[indices] if getattr(head, "bias", None) is not None else None
    return weight, bias


class LocalMLXWakeScorer:
    """Offline Apple Silicon MLX scorer for WakeSym-4B."""

    def __init__(self, model_id: str = DEFAULT_MLX_MODEL) -> None:
        import mlx.core as mx
        from mlx_lm import load

        t0 = time.perf_counter()
        self.model_id = model_id
        self.model, self.tokenizer = load(model_id)
        self.tok_a = self.tokenizer.encode("A", add_special_tokens=False)
        self.tok_b = self.tokenizer.encode("B", add_special_tokens=False)
        if len(self.tok_a) != 1 or len(self.tok_b) != 1:
            raise RuntimeError(f"Expected single-token A/B IDs, got {self.tok_a}, {self.tok_b}")
        self.id_a = self.tok_a[0]
        self.id_b = self.tok_b[0]
        self._mx = mx
        lm = getattr(self.model, "language_model", self.model)
        self._backbone = getattr(lm, "model", None)
        self._projection = None
        if callable(self._backbone):
            self._projection = _decision_rows(mx, lm, [self.id_a, self.id_b])
            if self._projection is not None:
                mx.eval(*self._projection)
        self.load_seconds = time.perf_counter() - t0

    def _choice_logits(self, x: Any) -> tuple[float, float]:
        if self._projection is None:
            logits = self.model(x)[0, -1, :]
            return logits[self.id_a].item(), logits[self.id_b].item()

        rows, bias = self._projection
        hidden = self._backbone(x)
        logits = hidden[0, -1:, :] @ rows.T
        if bias is not None:
            logits = logits + bias
        a, b = logits[0].tolist()
        return a, b

    def score_candidate(self, case: dict[str, Any], cand: dict[str, Any]) -> tuple[float, float]:
        """Return `(p_wake, latency_ms)` for a single focal candidate."""
        mx = self._mx
        toks = build_prompt_tokens(self.tokenizer, case, cand)
        t0 = time.perf_counter()
        x = mx.array([toks])
        la, lb = self._choice_logits(x)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        m = max(la, lb)
        ea, eb = math.exp(la - m), math.exp(lb - m)
        return ea / (ea + eb), dt_ms

    def score_turn(self, case: dict[str, Any], threshold: float = 0.5) -> dict[str, Any]:
        """Score all K candidates in a turn and return calibrated scores + wake list."""
        scores: dict[str, float] = {}
        latencies_ms: dict[str, float] = {}
        t0 = time.perf_counter()
        for cand in case["candidates"]:
            p, dt_ms = self.score_candidate(case, cand)
            scores[cand["name"]] = round(p, 6)
            latencies_ms[cand["name"]] = round(dt_ms, 2)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        wake = [name for name, p in scores.items() if p >= threshold]
        return {
            "id": case.get("id", "inline"),
            "k_candidates": len(case["candidates"]),
            "threshold": threshold,
            "scores": scores,
            "wake": wake,
            "latency_ms": total_ms,
            "per_candidate_ms": latencies_ms,
        }
