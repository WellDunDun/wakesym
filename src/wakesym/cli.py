"""Command-line interface for WakeSym."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

from wakesym.prompt import verify_permutation_invariance

DEMO_CASES: list[dict[str, Any]] = [
    {
        "id": "ubuntu-users-29c62ee89044fb86",
        "channel": "email",
        "delivery": {"subject": "apt update duplicate target warning"},
        "candidates": [
            {
                "name": "Mica",
                "role": "Handles new unassigned requests for hardware drivers, disks, networking and peripheral troubleshooting.",
            },
            {
                "name": "Tern",
                "role": "Handles new unassigned requests for desktop environments, shell configuration and user applications.",
            },
            {
                "name": "Vole",
                "role": "Handles new unassigned requests for installing, updating and upgrading Ubuntu packages and releases.",
            },
        ],
        "history": [],
        "incoming": {
            "speaker": "Alex",
            "kind": "person",
            "text": (
                "Hi. I'm running apt update and get:\n"
                "W: Target Packages (main/binary-amd64/Packages) is configured multiple times in /etc/apt/sources.list.\n"
                "How do I clean up the duplicate entries safely?"
            ),
        },
    },
    {
        "id": "quiet-thanks-example",
        "channel": "email",
        "delivery": {"subject": "Re: apt update duplicate target warning"},
        "candidates": [
            {
                "name": "Mica",
                "role": "Handles new unassigned requests for hardware drivers, disks, networking and peripheral troubleshooting.",
            },
            {
                "name": "Tern",
                "role": "Handles new unassigned requests for desktop environments, shell configuration and user applications.",
            },
            {
                "name": "Vole",
                "role": "Handles new unassigned requests for installing, updating and upgrading Ubuntu packages and releases.",
            },
        ],
        "history": [
            {"speaker": "Sam", "kind": "person", "text": "Remove the duplicate line in /etc/apt/sources.list.d/ and re-run apt update."}
        ],
        "incoming": {
            "speaker": "Alex",
            "kind": "person",
            "text": "That fixed it cleanly, thanks Sam!",
        },
    },
]


def cmd_verify_symmetry(args: argparse.Namespace) -> int:
    if args.cases:
        cases = json.loads(pathlib.Path(args.cases).read_text(encoding="utf-8"))
        if isinstance(cases, dict):
            cases = [cases]
    else:
        cases = DEMO_CASES

    total_perms = 0
    total_mismatches = 0
    for case in cases:
        res = verify_permutation_invariance(case)
        total_perms += res["permutations_checked"]
        total_mismatches += res["mismatches"]
        print(
            f"[{'PASS' if res['invariant'] else 'FAIL'}] {case.get('id', 'case')}: "
            f"K={res['k_candidates']} ({res['permutations_checked']} permutations, {res['mismatches']} mismatches)"
        )
    if total_mismatches > 0:
        return 1
    print(f"Verified exact byte-for-byte prompt invariance across {total_perms} permutations.")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from wakesym.mlx_scorer import LocalMLXWakeScorer

    scorer = LocalMLXWakeScorer(args.model)
    print(f"Loaded {args.model} in {scorer.load_seconds:.2f}s", file=sys.stderr)
    results = [scorer.score_turn(case, threshold=args.threshold) for case in DEMO_CASES]
    print(json.dumps(results, indent=2))
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    from wakesym.mlx_scorer import LocalMLXWakeScorer

    cases = json.loads(pathlib.Path(args.cases).read_text(encoding="utf-8"))
    if isinstance(cases, dict):
        cases = [cases]
    scorer = LocalMLXWakeScorer(args.model)
    results = [scorer.score_turn(case, threshold=args.threshold) for case in cases]
    payload = json.dumps(results, indent=2) + "\n"
    if args.out:
        pathlib.Path(args.out).write_text(payload, encoding="utf-8")
        print(f"Wrote {len(results)} scored turns to {args.out}")
    else:
        print(payload)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="wakesym",
        description="Candidate-centric order-invariant multi-agent wake routing",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sym = sub.add_parser("verify-symmetry", help="Verify exact K! prompt invariance (zero deps)")
    p_sym.add_argument("--cases", help="Optional path to cases JSON (defaults to built-in K=3 examples)")
    p_sym.set_defaults(func=cmd_verify_symmetry)

    p_demo = sub.add_parser("demo", help="Run built-in K=3 email demo locally on Apple Silicon MLX")
    p_demo.add_argument("--model", default="WellDunDun/wakesym-4b-v1-4bit-mlx")
    p_demo.add_argument("--threshold", type=float, default=0.5312)
    p_demo.set_defaults(func=cmd_demo)

    p_score = sub.add_parser("score", help="Score a cases JSON file locally on Apple Silicon MLX")
    p_score.add_argument("--cases", required=True)
    p_score.add_argument("--out", help="Optional output JSON path")
    p_score.add_argument("--model", default="WellDunDun/wakesym-4b-v1-4bit-mlx")
    p_score.add_argument("--threshold", type=float, default=0.5312)
    p_score.set_defaults(func=cmd_score)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
