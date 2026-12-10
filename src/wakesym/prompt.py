"""Canonical candidate-centric prompt serialization for WakeSym.

Guarantees exact S_K permutation invariance: for any roster of K agents,
reordering `case["candidates"]` produces byte-for-byte identical prompt
strings for every candidate.
"""
from __future__ import annotations

import itertools
import json
from typing import Any

SYS_SYM = (
    "Does this candidate have work to do now, including private work or a reply? "
    "Check the candidate role against other candidates, delivery context, conversation history, "
    "and the incoming message. Stay silent on updates, acknowledgments, human-owned tasks, "
    "or human-to-human replies. A means wake; B means stay silent."
)


def build_sym_user_payload(case: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    """Build the canonical candidate-centric payload for a single focal agent."""
    agents = case["candidates"]
    names = {a["name"] for a in agents}
    other = sorted(
        [{"name": x["name"], "role": x["role"]} for x in agents if x["name"] != cand["name"]],
        key=lambda x: (x["name"], x["role"]),
    )
    history = [
        {
            "speaker": m["speaker"],
            "kind": "agent" if m["speaker"] in names else m.get("kind", "person"),
            "text": m["text"],
        }
        for m in case.get("history", [])
    ]
    return {
        "channel": case["channel"],
        "delivery": case.get("delivery", {}),
        "candidate": {"name": cand["name"], "role": cand["role"]},
        "other_candidates": other,
        "history": history,
        "incoming": {
            "speaker": case["incoming"]["speaker"],
            "kind": case["incoming"].get("kind", "person"),
            "text": case["incoming"]["text"],
        },
    }


def build_sym_user_json(case: dict[str, Any], cand: dict[str, Any]) -> str:
    """Serialize the canonical focal-candidate payload to deterministic JSON."""
    return json.dumps(build_sym_user_payload(case, cand), ensure_ascii=False)


def verify_permutation_invariance(case: dict[str, Any]) -> dict[str, Any]:
    """Verify byte-for-byte prompt invariance across all K! candidate permutations."""
    cands = list(case["candidates"])
    base_prompts = {c["name"]: build_sym_user_json(case, c) for c in cands}
    perms_checked = 0
    mismatches = 0
    for perm in itertools.permutations(cands):
        permuted_case = {**case, "candidates": list(perm)}
        for c in perm:
            if build_sym_user_json(permuted_case, c) != base_prompts[c["name"]]:
                mismatches += 1
        perms_checked += 1
    return {
        "k_candidates": len(cands),
        "permutations_checked": perms_checked,
        "mismatches": mismatches,
        "invariant": mismatches == 0,
    }
