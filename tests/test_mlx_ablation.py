"""Offline regression checks for the MLX timing and parity harness."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from wakesym.cli import DEMO_CASES
from wakesym.mlx_scorer import _decision_rows

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    import mlx_ablation

    return mlx_ablation


def test_all_orders_and_unique_identities(bench):
    case = DEMO_CASES[0]
    pair = dict(case, candidates=case["candidates"][:2])
    jobs = list(bench.schedule([pair, case]))
    assert len(jobs) == 8
    assert len({tuple(c["name"] for c in job["candidates"]) for _, job, _ in jobs}) == 8
    assert len({order for i, _, order in jobs if i == 1}) == 6
    with pytest.raises(ValueError, match="distinct"):
        list(bench.schedule([dict(pair, candidates=pair["candidates"] + pair["candidates"][:1])]))


def test_stage_a_only_alternates_and_checks_strict_parity(bench):
    case = DEMO_CASES[0]
    pair = dict(case, candidates=case["candidates"][:2])
    paths = ("baseline", "A")
    rows = []
    for i, job, order in bench.schedule([pair, case], paths):
        assert order == (paths if sum(r["index"] == i for r in rows) % 2 == 0 else paths[::-1])
        k = len(job["candidates"])
        ref = dict(turn=10, peak=5, cand=[1] * k, scores={"a": 0.2})
        trial = dict(ref, turn=8, scores={"a": 0.2 + i * 2e-6})
        rows.append(dict(index=i, k=k, results={"baseline": ref, "A": trial}))
    data = dict(rows=rows, meta=dict(lengths=[[1, 1], [1, 1, 1]]), isolation=[])
    summary = bench.summarize(data, paths)
    assert summary["by_k"]["2"]["stages"]["A"]["passes"]
    assert not summary["by_k"]["3"]["stages"]["A"]["passes"]
    assert summary["accepted"] == []


def test_parity_uses_raw_scores_but_rounds_before_threshold(bench):
    scores = {"alpha": 0.4999996, "beta": 0.1}
    reordered = {"beta": 0.1, "alpha": 0.4999996}
    assert bench.wakes(scores, 0.5) == {"alpha"}
    assert bench.delta(scores, reordered) == 0
    assert bench.delta(scores, dict(scores, alpha=0.5)) > 0
    with pytest.raises(ValueError):
        bench.delta(scores, {"beta": 0.1})
    with pytest.raises(ValueError):
        bench.delta(scores, dict(scores, alpha=float("nan")))


def test_decision_change_and_order_flip_are_distinct(bench):
    def row(a):
        trial = dict(turn=2, peak=5, cand=[1, 1], scores={"a": a, "b": 0.1})
        reference = dict(trial, scores={"a": 0.6, "b": 0.1})
        return dict(index=0, results={"baseline": reference, "B": trial})

    stable = bench.compare([row(0.49), row(0.49)], "B", 0.55)
    assert stable["default"] == {"changed_wake_sets": 2, "order_flips": 0}
    unstable = bench.compare([row(0.49), row(0.51)], "B", 0.55)
    assert unstable["default"] == {"changed_wake_sets": 1, "order_flips": 1}
    assert unstable["local"] == {"changed_wake_sets": 2, "order_flips": 0}


def test_prefix_mismatch_fails_closed_and_forks_all_state(bench):
    prefix = object.__new__(bench.StaticPrefix)
    prefix.tokens = [1, 2]
    prefix.layers = [
        SimpleNamespace(keys=[1], values=[2], offset=2),
        SimpleNamespace(cache=[[3], [4]], lengths=[2], left_padding=[0]),
    ]
    for invalid in ([1, 3, 4], [1], [1, 2]):
        with pytest.raises(ValueError):
            prefix.fork(invalid)
    suffix, (kv, recurrent) = prefix.fork([1, 2, 5])
    assert suffix == [5]
    kv.keys[0] = kv.values[0] = kv.offset = 42
    recurrent.cache[0][0] = recurrent.cache[1][0] = 42
    recurrent.lengths[0] = recurrent.left_padding[0] = 42
    _, (kv2, recurrent2) = prefix.fork([1, 2, 6])
    assert (kv2.keys, kv2.values, kv2.offset) == ([1], [2], 2)
    assert (recurrent2.cache, recurrent2.lengths, recurrent2.left_padding) == ([[3], [4]], [2], [0])


def test_quantized_tied_rows_leave_vocabulary_intact():
    mx = pytest.importorskip("mlx.core")
    import mlx.nn as nn

    embedding = nn.QuantizedEmbedding(8, 64, group_size=64, bits=8)
    lm = SimpleNamespace(args=SimpleNamespace(tie_word_embeddings=True),
                         model=SimpleNamespace(embed_tokens=embedding))
    before = embedding.weight.tolist()
    rows, bias = _decision_rows(mx, lm, [4, 1])
    assert rows.shape == (2, 64)
    assert rows.tolist() == embedding(mx.array([4, 1])).tolist()
    assert bias is None
    assert embedding.weight.tolist() == before


def test_untied_quantized_head_keeps_output_bias():
    mx = pytest.importorskip("mlx.core")
    import mlx.nn as nn

    head = nn.QuantizedLinear(64, 8, bias=True, group_size=64, bits=4)
    head.bias = mx.arange(8, dtype=mx.float32)
    lm = SimpleNamespace(args=SimpleNamespace(tie_word_embeddings=False), lm_head=head)
    rows, bias = _decision_rows(mx, lm, [6, 2])
    full = mx.dequantize(head.weight, head.scales, head.biases, group_size=64, bits=4)
    assert rows.tolist() == full[mx.array([6, 2])].tolist()
    assert bias.tolist() == [6, 2]


def test_measured_ablation_gates():
    report = json.loads((ROOT / "benchmarks/mlx_ablation.json").read_text())
    assert report["model"]["layers"] == {"ArraysCache": 24, "KVCache": 8}
    assert report["isolation"]["turns"] == 14
    assert report["isolation"]["fresh_max_abs_delta_p"] == 0
    assert report["isolation"]["intervening_max_abs_delta_p"] == 0
    assert report["isolation"]["all_orders_vs_fresh_max_abs_delta_p"] == 0
    for k, count in (("2", 20), ("3", 24)):
        group = report["by_k"][k]
        assert group["ordered_turns"] == count
        assert group["candidates"] == int(k) * count
        stages = group["stages"]
        for name, result in stages.items():
            assert result["max_order_delta_p"] == 0
            assert result["default"]["order_flips"] == result["local"]["order_flips"] == 0
            if name in ("baseline", "A"):
                assert result["max_abs_delta_p"] == 0
                assert result["default"]["changed_wake_sets"] == result["local"]["changed_wake_sets"] == 0
            if name != "baseline":
                ratio = result["turn_ms"]["p95"] / stages["baseline"]["turn_ms"]["p95"]
                assert result["p95_reduction_pct"] == round(100 * (1 - ratio), 3)
                assert result["passes"] == (
                    ratio <= 0.9 and result["max_abs_delta_p"] <= 0.0001
                    and not result["default"]["changed_wake_sets"]
                    and not result["local"]["changed_wake_sets"]
                )
    assert report["accepted"] == [
        stage for stage in ("A", "B")
        if all(group["stages"][stage]["passes"] for group in report["by_k"].values())
    ]


def test_real_mlx_cache_fork_does_not_alias(bench):
    mx = pytest.importorskip("mlx.core")
    from mlx_lm.models.cache import ArraysCache, KVCache

    prefix = object.__new__(bench.StaticPrefix)
    prefix.tokens = [1, 2]
    kv, recurrent = KVCache(), ArraysCache(size=2)
    buf = mx.ones((1, 1, 2, 4))
    kv.update_and_fetch(buf, buf)
    recurrent[0], recurrent[1] = mx.array([1]), mx.array([2])
    prefix.layers = [kv, recurrent]
    _, (branch, state) = prefix.fork([1, 2, 3])
    branch.update_and_fetch(buf, buf)
    branch.keys[0, 0, 0, 0] = 99
    branch.values[0, 0, 0, 0] = 98
    state[0][0] = state[1][0] = 97
    assert kv.offset == 2 and branch.offset == 4
    assert kv.keys[0, 0, 0, 0].item() == kv.values[0, 0, 0, 0].item() == 1
    assert recurrent[0].item() == 1 and recurrent[1].item() == 2
