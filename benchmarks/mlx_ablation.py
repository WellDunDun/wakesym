"""Development-only MLX ablation. See mlx_ablation.md for inputs and protocol."""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import random
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from wakesym.mlx_scorer import LocalMLXWakeScorer, build_prompt_tokens
from wakesym.prompt import SYS_SYM, verify_permutation_invariance

STAGES = ("baseline", "A", "B")
SEED = 31


def decision_rows(mx, lm, ids):
    """Read two effective rows without changing the embedding or the LM head."""
    ids = mx.array(ids)
    if lm.args.tie_word_embeddings:
        # QuantizedEmbedding gathers and dequantizes with its own scales/biases.
        return lm.model.embed_tokens(ids), None
    head = lm.lm_head
    weight = head.weight[ids]
    if hasattr(head, "scales"):
        offsets = head.biases[ids] if getattr(head, "biases", None) is not None else None
        weight = mx.dequantize(
            weight, head.scales[ids], offsets,
            group_size=head.group_size, bits=head.bits, mode=head.mode,
        )
    bias = head.bias[ids] if getattr(head, "bias", None) is not None else None
    return weight, bias


class StaticPrefix:
    def __init__(self, scorer):
        from mlx_lm.models.cache import make_prompt_cache

        mx = scorer._mx
        header = f"<|im_start|>system\n{SYS_SYM}<|im_end|>\n<|im_start|>user\n"
        self.tokens = list(scorer.tokenizer.encode(header, add_special_tokens=False))
        if not self.tokens or scorer.tokenizer.decode(self.tokens) != header:
            raise ValueError("Static header does not round-trip")
        self.layers = make_prompt_cache(scorer.model)
        scorer.model.language_model.model(mx.array([self.tokens]), cache=self.layers)
        mx.eval([layer.state for layer in self.layers])

    def fork(self, tokens):
        n = len(self.tokens)
        if tokens[:n] != self.tokens or len(tokens) <= n:
            raise ValueError("Expected the exact static header and a nonempty suffix")
        # Includes KV buffers/offsets, convolution history and recurrent states.
        return tokens[n:], copy.deepcopy(self.layers)


class Trial(LocalMLXWakeScorer):
    """One shared checkpoint. Capture unrounded probabilities inside score_turn."""

    stage = "baseline"

    def score_candidate(self, case, cand):
        if self.stage == "baseline":
            p, ms = super().score_candidate(case, cand)
        else:
            mx = self._mx
            tokens = build_prompt_tokens(self.tokenizer, case, cand)
            start = time.perf_counter()
            cache = None
            if self.stage == "B":
                tokens, cache = self.prefix.fork(tokens)
            hidden = self.model.language_model.model(mx.array([tokens]), cache=cache)
            logits = hidden[0, -1:, :] @ self.rows.T
            if self.bias is not None:
                logits = logits + self.bias
            a, b = logits[0].tolist()
            ms = 1000 * (time.perf_counter() - start)
            m = max(a, b)
            ea, eb = math.exp(a - m), math.exp(b - m)
            p = ea / (ea + eb)
        self.raw[cand["name"]] = p
        return p, ms

    def measure(self, case, stage):
        self.stage, self.raw = stage, {}
        mx = self._mx
        mx.synchronize()
        mx.reset_peak_memory()
        start = time.perf_counter()
        result = self.score_turn(case)
        mx.synchronize()
        elapsed = 1000 * (time.perf_counter() - start)
        return dict(turn=elapsed, peak=mx.get_peak_memory(), scores=self.raw,
                    cand=list(result["per_candidate_ms"].values()))


def schedule(cases):
    jobs = []
    for i, case in enumerate(cases):
        roster = case["candidates"]
        if len(roster) not in (2, 3) or len({c["name"] for c in roster}) != len(roster):
            raise ValueError("Expected K=2 or K=3 with distinct names")
        if not verify_permutation_invariance(case)["invariant"]:
            raise ValueError("Prompt changed with roster order")
        for order in itertools.permutations(roster):
            jobs.append((i, dict(case, candidates=list(order))))
    if {len(c["candidates"]) for c in cases} != {2, 3}:
        raise ValueError("Include both K=2 and K=3 turns")
    random.Random(SEED).shuffle(jobs)
    rotations = {k: itertools.cycle(itertools.permutations(STAGES)) for k in (2, 3)}
    for i, case in jobs:
        yield i, case, next(rotations[len(case["candidates"])])


def run(model, cases):
    import mlx.core as mx
    import mlx_lm  # Exclude library imports from load time

    jobs = list(schedule(cases))
    warm = [next(c for c in cases if len(c["candidates"]) == k) for k in (2, 3)]
    mx.synchronize()
    start = time.perf_counter()
    s = Trial(model)
    mx.synchronize()
    meta = dict(load_s=time.perf_counter() - start, device=mx.device_info()["device_name"],
                mlx=version("mlx"), mlx_lm=mlx_lm.__version__, tokens=[s.id_a, s.id_b])
    start = time.perf_counter()
    s.rows, s.bias = decision_rows(mx, s.model.language_model, meta["tokens"])
    mx.eval(s.rows, s.bias)
    mx.synchronize()
    meta["rows_s"] = time.perf_counter() - start
    start = time.perf_counter()
    s.prefix = StaticPrefix(s)
    mx.synchronize()
    meta["prefix_s"] = time.perf_counter() - start
    meta["prefix_tokens"] = len(s.prefix.tokens)
    meta["layers"] = dict(Counter(type(layer).__name__ for layer in s.prefix.layers))
    meta["row_dtype"] = str(s.rows.dtype).split(".")[-1]
    meta["tied_embedding_bits"] = getattr(s.model.language_model.model.embed_tokens, "bits", None)
    meta["lengths"] = [[len(build_prompt_tokens(s.tokenizer, c, a)) for a in c["candidates"]]
                       for c in cases]
    print(meta, flush=True)
    for stage in STAGES:
        for case in warm:
            s.measure(case, stage)
    rows = []
    for j, (i, case, order) in enumerate(jobs):
        results = {stage: s.measure(case, stage) for stage in order}
        rows.append(dict(index=i, k=len(case["candidates"]), results=results))
        print(j + 1, [round(results[t]["turn"]) for t in STAGES], flush=True)
    # Compare every dev candidate to a newly prefilled cache, also sandwiching
    # a completely unrelated turn between two uses of the original prefix.
    original = s.prefix
    isolation = []
    for case in cases:
        other = next(c for c in warm if len(c["candidates"]) != len(case["candidates"]))
        before = s.measure(case, "B")["scores"]
        s.measure(other, "B")
        after = s.measure(case, "B")["scores"]
        s.prefix = StaticPrefix(s)
        fresh = s.measure(case, "B")["scores"]
        s.prefix = original
        isolation.append(dict(before=before, after=after, fresh=fresh))
    with (Path(model) / "model.safetensors").open("rb") as f:
        meta["safetensors_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(meta=meta, rows=rows, isolation=isolation)


def delta(left, right):
    if left.keys() != right.keys() or not all(
        0 <= p <= 1 for scores in (left, right) for p in scores.values()
    ):
        raise ValueError("Missing candidate or invalid probability")
    return max(abs(p - right[name]) for name, p in left.items())


def wakes(scores, threshold):
    return {name for name, p in scores.items() if round(p, 6) >= threshold}


def timings(rows):
    from statistics import median, quantiles

    def percentiles(values):
        return dict(p50=round(median(values), 3),
                    p95=round(quantiles(values, n=100, method="inclusive")[94], 3))

    return dict(
        turn_ms=percentiles([r["turn"] for r in rows]),
        candidate_ms=percentiles([t for r in rows for t in r["cand"]]),
        peak_metal_gib=round(max(r["peak"] for r in rows) / 2**30, 6),
    )


def compare(rows, stage, operating_point):
    first = {}
    ordered = []
    for row in rows:
        scores = row["results"][stage]["scores"]
        reference = row["results"]["baseline"]["scores"]
        original = first.setdefault(row["index"], scores)
        ordered.append((scores, reference, original))
    report = timings([row["results"][stage] for row in rows])
    report["max_abs_delta_p"] = max(delta(s, r) for s, r, _ in ordered)
    report["max_order_delta_p"] = max(delta(s, o) for s, _, o in ordered)
    for key, t in (("default", 0.5), ("local", operating_point)):
        report[key] = dict(
            changed_wake_sets=sum(wakes(s, t) != wakes(r, t) for s, r, _ in ordered),
            order_flips=sum(wakes(s, t) != wakes(o, t) for s, _, o in ordered),
        )
    return report


def summarize(data):
    meta = data["meta"].copy()
    lengths = meta.pop("lengths")
    parity = json.loads((Path(__file__).resolve().parents[1] / "edge/parity_summary.json").read_text())
    checks = data["isolation"]
    isolation = dict(
        turns=len(checks),
        fresh_max_abs_delta_p=max(delta(r["fresh"], r["before"]) for r in checks),
        intervening_max_abs_delta_p=max(delta(r["after"], r["before"]) for r in checks),
    )
    isolation["all_orders_vs_fresh_max_abs_delta_p"] = max(
        delta(r["results"]["B"]["scores"], checks[r["index"]]["fresh"])
        for r in data["rows"]
    )
    report = dict(model=meta, seed=SEED, isolation=isolation, by_k={})
    for k, suite in ((2, "silent_new_task"), (3, "wake_archive_k3_email")):
        threshold = parity[suite]["local_prospective"]["threshold"]
        rows = [row for row in data["rows"] if row["k"] == k]
        sizes = [v for group in lengths if len(group) == k for v in group]
        stages = {stage: compare(rows, stage, threshold) for stage in STAGES}
        for stage in ("A", "B"):
            stats = stages[stage]
            ratio = stats["turn_ms"]["p95"] / stages["baseline"]["turn_ms"]["p95"]
            stats["p95_reduction_pct"] = round(100 * (1 - ratio), 3)
            stats["passes"] = (
                ratio <= 0.9 and stats["max_abs_delta_p"] <= 0.0001
                and stats["max_order_delta_p"] == 0
                and not any(stats["default"].values()) and not any(stats["local"].values())
                and (stage != "B" or all(
                    v == 0 for key, v in isolation.items() if key.endswith("delta_p")
                ))
            )
        report["by_k"][str(k)] = dict(
            development_suite=suite, turns=len(sizes) // k, ordered_turns=len(rows),
            candidates=k * len(rows), input_tokens_range=[min(sizes), max(sizes)],
            local_threshold=threshold, stages=stages,
        )
    report["accepted"] = [stage for stage in ("A", "B") if all(
        group["stages"][stage]["passes"] for group in report["by_k"].values()
    )]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Local fused WakeSym-4B v1 MLX directory")
    parser.add_argument("cases", type=Path, help="Development turns as a JSON array")
    parser.add_argument("output", type=Path, help="Aggregate results only")
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    summary = summarize(run(args.model, cases))
    encoded = json.dumps(cases, sort_keys=True, separators=(",", ":")).encode()
    summary["sample_sha256"] = hashlib.sha256(encoded).hexdigest()
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
