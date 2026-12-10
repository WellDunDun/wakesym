"""Unit and invariant tests for WakeSym prompt symmetry and frozen scorecards."""
from __future__ import annotations

import json
import pathlib

from wakesym.cli import DEMO_CASES, main
from wakesym.prompt import build_sym_user_payload, verify_permutation_invariance

REPO = pathlib.Path(__file__).resolve().parents[1]


def test_k3_exact_permutation_invariance() -> None:
    for case in DEMO_CASES:
        res = verify_permutation_invariance(case)
        assert res["k_candidates"] == 3
        assert res["permutations_checked"] == 6
        assert res["mismatches"] == 0
        assert res["invariant"] is True


def test_k4_exact_permutation_invariance() -> None:
    case = {
        "id": "k4-test",
        "channel": "Slack",
        "candidates": [
            {"name": "Alpha", "role": "Database migrations and Postgres tuning"},
            {"name": "Beta", "role": "Frontend accessibility and CSS layout"},
            {"name": "Gamma", "role": "CI pipelines and Docker builds"},
            {"name": "Delta", "role": "Customer billing and Stripe webhooks"},
        ],
        "history": [{"speaker": "Alpha", "text": "Index build finished."}],
        "incoming": {"speaker": "Jordan", "text": "Can someone check why Stripe webhook retries failed?"},
    }
    res = verify_permutation_invariance(case)
    assert res["permutations_checked"] == 24
    assert res["mismatches"] == 0
    payload = build_sym_user_payload(case, case["candidates"][3])
    assert payload["history"][0]["kind"] == "agent"
    assert [c["name"] for c in payload["other_candidates"]] == ["Alpha", "Beta", "Gamma"]


def test_cli_verify_symmetry_passes() -> None:
    assert main(["verify-symmetry"]) == 0


def test_frozen_scorecard_has_zero_wakesym_order_flips() -> None:
    sc = json.loads((REPO / "benchmarks/scorecard.json").read_text(encoding="utf-8"))
    for suite in ("wake_archive_silent_roles", "wake_archive_k3_email", "silent_new_task", "wake_challenge"):
        for model in ("wake_sym_v2", "mini_sym_s42", "qwen4b_sym_s31", "qwen4b_sym_s42"):
            oi = sc[suite]["models"][model]["order_invariance"]
            for check in oi.values():
                if isinstance(check, dict) and "flips" in check:
                    assert check["flips"] == 0
                    assert check["max_abs_delta_p"] == 0.0
