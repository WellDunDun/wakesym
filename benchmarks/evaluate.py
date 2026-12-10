"""Provider-independent local evaluator for Bet B multi-agent wake routing.

Reproduces scorecards across all 5 frozen benchmarks (including K=2 and K=3
real archived email/Slack suites), development-calibrated prospective thresholds,
channel breakdowns, 4-way minimal-pair family accuracy, full permutation
invariance audits (rev and rot1), paired bootstrap CIs, and inference economics
from saved prediction files with zero vendor credentials or third-party packages.
"""
import argparse
import json
import math
import random
import re
import statistics
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SANDBOX_RESULTS = REPO / "sandbox/results"
RELEASE = REPO / "release"
SYM_DIR = SANDBOX_RESULTS / "wake_sym_v2"

# Uncached sampling rates ($ / 1M tokens: prefill, sample)
MODEL_RATES = {
    "jev": (0.042, 0.0),
    "base_flat": (0.15, 0.50),
    "base_sym": (0.15, 0.50),
    "wake_binary_v1": (0.15, 0.50),
    "wake_order_aug_v2": (0.15, 0.50),
    "wake_sym_v2": (0.15, 0.50),
    "mini_sym_s42": (0.15, 0.50),
    "qwen4b_base_flat": (0.15, 0.45),
    "qwen4b_base_sym": (0.15, 0.45),
    "qwen4b_order_aug_s31": (0.15, 0.45),
    "qwen4b_sym_s31": (0.15, 0.45),
    "qwen4b_sym_s42": (0.15, 0.45),
    "inkling_small_sym": (0.30, 1.00),
    "qwen397b_sym": (0.50, 1.50),
}

ALL_SUITES = [
    "wake_archive_silent_roles",
    "wake_archive_k3_email",
    "silent_new_task",
    "wake_challenge",
    "wake_confirmation",
]

ALL_MODELS = [
    "base_flat",
    "base_sym",
    "qwen4b_base_flat",
    "qwen4b_base_sym",
    "inkling_small_sym",
    "qwen397b_sym",
    "wake_binary_v1",
    "wake_order_aug_v2",
    "wake_sym_v2",
    "mini_sym_s42",
    "qwen4b_order_aug_s31",
    "qwen4b_sym_s31",
    "qwen4b_sym_s42",
]


def read_json(path: Path):
    return json.loads(path.read_text())


def is_unnamed(case: dict) -> bool:
    msg = case["incoming"]["text"]
    return not any(re.search(r"\b" + re.escape(a["name"]) + r"\b", msg, re.I) for a in case["candidates"])


def shortcut_rule(case: dict) -> list[str]:
    names = {a["name"] for a in case["candidates"]}
    if not case["history"]:
        return []
    prev = case["history"][-1]["speaker"]
    return [prev] if prev in names and "?" in case["incoming"]["text"] else []


def load_benchmark(suite: str, split: str) -> tuple[list[dict], dict, dict]:
    if suite == "wake_archive_silent_roles":
        cases = read_json(SANDBOX_RESULTS / f"wake_archive_silent_roles/{split}/cases.json")
        agree = read_json(SANDBOX_RESULTS / f"wake_archive_silent_roles/evaluation/{split}/agreement.json")["cases"]
        manifest = {r["id"]: r for r in read_json(SANDBOX_RESULTS / "wake_archive_silent_roles/manifest.json")}
        meta = {c["id"]: {"group": manifest[c["id"]]["source"], "channel": c["channel"]} for c in cases}
        return cases, agree, meta

    if suite == "wake_archive_k3_email":
        cases = read_json(SANDBOX_RESULTS / f"wake_archive_k3_email/{split}/cases.json")
        agree = read_json(SANDBOX_RESULTS / f"wake_archive_k3_email/evaluation/{split}/agreement.json")["cases"]
        manifest = {r["id"]: r for r in read_json(SANDBOX_RESULTS / "wake_archive_k3_email/manifest.json")}
        meta = {
            c["id"]: {
                "group": manifest[c["id"]]["source"],
                "channel": c["channel"],
                "is_opener": manifest[c["id"]]["is_opener"],
            }
            for c in cases
        }
        return cases, agree, meta

    if suite == "silent_new_task":
        cases = read_json(RELEASE / f"bet_b_silent_new_task/{split}/cases.json")
        agree = read_json(SANDBOX_RESULTS / f"silent_new_task/{split}/agreement.json")["cases"]
        dkey = {r["id"]: r for r in read_json(RELEASE / "bet_b_silent_new_task/design-key.json")}
        meta = {
            c["id"]: {
                "group": dkey[c["id"]]["family"],
                "variant": dkey[c["id"]]["variant"],
                "channel": c["channel"],
            }
            for c in cases
        }
        return cases, agree, meta

    if suite == "wake_challenge":
        all_cases = read_json(RELEASE / "bet_b_wake_challenge/cases.json")
        splits = read_json(RELEASE / "bet_b_wake_challenge/splits.json")
        target = "development" if split == "development" else "reserved"
        cases = [c for c in all_cases if splits[c["id"]]["split"] == target]
        agree = read_json(RELEASE / "bet_b_wake_challenge/astra-claude-pilot/comparison.json")["cases"]
        meta = {c["id"]: {"group": splits[c["id"]]["family"], "channel": c["channel"]} for c in cases}
        return cases, agree, meta

    if suite == "wake_confirmation":
        cases = read_json(SANDBOX_RESULTS / f"wake_confirmation/{split}/cases.json")
        agree = read_json(SANDBOX_RESULTS / f"wake_confirmation/evaluation/{split}/agreement.json")["cases"]
        manifest = {r["id"]: r for r in read_json(SANDBOX_RESULTS / "wake_confirmation/manifest.json")}
        meta = {c["id"]: {"group": manifest[c["id"]]["source"], "channel": c["channel"]} for c in cases}
        return cases, agree, meta

    raise ValueError(f"Unknown suite: {suite}")


def load_jev_preds(suite: str, split: str, cases: list[dict]):
    if suite == "wake_archive_k3_email":
        return None, []
    preds = {}
    perf = []
    if suite == "wake_archive_silent_roles":
        base = SANDBOX_RESULTS / f"wake_archive_silent_roles/evaluation/{split}"
    elif suite == "silent_new_task":
        base = SANDBOX_RESULTS / f"silent_new_task/{split}"
    elif suite == "wake_confirmation":
        base = SANDBOX_RESULTS / f"wake_confirmation/evaluation/{split}"
    elif suite == "wake_challenge":
        base = SANDBOX_RESULTS / "wake_challenge"
    else:
        return None, []

    for c in cases:
        p = base / f"jev-{c['id']}.json"
        if not p.exists():
            return None, []
        d = read_json(p)
        preds[c["id"]] = set(d["wake"])
        u = d.get("usage") or {}
        perf.append((d.get("ms", 0.0), u.get("inputTokens", 0), u.get("outputTokens", 0)))
    return preds, perf


def load_score_preds(model_tag: str, suite: str, split: str, cases: list[dict], perm_mode: str = ""):
    suffix = f"-{perm_mode}" if perm_mode else ""
    sym_path = SYM_DIR / "preds" / suite / f"{split}{suffix}" / model_tag / "predictions.json"
    if sym_path.exists():
        d = read_json(sym_path)
        scores, perf = {}, []
        for r in d["rows"]:
            scores[r["id"]] = {n: float(p) for n, p, _, _ in r["scores"]}
            perf.append((r["ms"], sum(x[2] for x in r["scores"]), sum(x[3] for x in r["scores"])))
        return scores, perf, d.get("wall_s", 0.0)

    if perm_mode:
        return None, None, 0.0

    # Pre-existing saved predictions for base_flat and wake_binary_v1
    if suite == "wake_archive_silent_roles" and model_tag in ("base_flat", "wake_binary_v1"):
        tag = "mini" if model_tag == "base_flat" else "adapter"
        base = SANDBOX_RESULTS / f"wake_archive_silent_roles/evaluation/{split}"
        scores, perf = {}, []
        for c in cases:
            p = base / f"{tag}-{c['id']}.json"
            if not p.exists():
                return None, None, 0.0
            r = read_json(p)
            scores[c["id"]] = {n: float(v) for n, v, _, _ in r["scores"]}
            perf.append((r["ms"], sum(x[2] for x in r["scores"]), sum(x[3] for x in r["scores"])))
        wall = float((base / f"{tag}-time.txt").read_text()) if (base / f"{tag}-time.txt").exists() else 0.0
        return scores, perf, wall

    if suite == "silent_new_task" and model_tag == "base_flat":
        p = SANDBOX_RESULTS / f"silent_new_task/{split}/base-fresh.json"
        if p.exists():
            d = read_json(p)
            scores = {r["id"]: {n: float(v) for n, v, _, _ in r["scores"]} for r in d["rows"]}
            perf = [(r["ms"], sum(x[2] for x in r["scores"]), sum(x[3] for x in r["scores"])) for r in d["rows"]]
            return scores, perf, d.get("wall", 0.0)

    if suite == "wake_challenge" and model_tag == "base_flat":
        p = SANDBOX_RESULTS / "wake_challenge/base-fresh.json"
        if p.exists():
            d = read_json(p)
            ids = {c["id"] for c in cases}
            rows = [r for r in d["rows"] if r["id"] in ids]
            scores = {r["id"]: {n: float(v) for n, v, _, _ in r["scores"]} for r in rows}
            perf = [(r["ms"], sum(x[2] for x in r["scores"]), sum(x[3] for x in r["scores"])) for r in rows]
            return scores, perf, d.get("wall", 0.0)

    if suite == "wake_confirmation" and model_tag == "base_flat":
        base = SANDBOX_RESULTS / f"wake_confirmation/evaluation/{split}"
        scores, perf = {}, []
        for c in cases:
            p = base / f"mini-{c['id']}.json"
            if not p.exists():
                return None, None, 0.0
            r = read_json(p)
            scores[c["id"]] = {n: float(v) for n, v, _, _ in r["scores"]}
            perf.append((r["ms"], sum(x[2] for x in r["scores"]), sum(x[3] for x in r["scores"])))
        wall = float((base / "mini-time.txt").read_text()) if (base / "mini-time.txt").exists() else 0.0
        return scores, perf, wall

    return None, None, 0.0


def calibrate_threshold(cases: list[dict], agree: dict, scores: dict[str, dict[str, float]], false_budget: int) -> float:
    quiet_max = sorted(
        (max(scores[c["id"]].values()) for c in cases if agree[c["id"]]["reference"] == []),
        reverse=True,
    )
    if false_budget >= len(quiet_max):
        return 0.0
    return math.nextafter(quiet_max[false_budget], math.inf)


def compute_metrics(cases: list[dict], agree: dict, meta: dict, decisions: dict[str, set[str]]) -> dict:
    agg = Counter()
    families = {}
    slot_pos = Counter()
    slot_caught = Counter()
    max_k = max((len(c["candidates"]) for c in cases), default=2)
    for c in cases:
        cid = c["id"]
        ref = agree[cid]["reference"]
        agg["total"] += 1
        if ref is None:
            continue
        g = set(ref)
        w = decisions[cid]
        u = is_unnamed(c)
        pos = bool(g)
        agg.update(
            scorable=1,
            positive=int(pos),
            unpos=int(pos and u),
            caught=int(pos and u and g <= w),
            all_caught=int(pos and g <= w),
            quiet=int(not pos),
            falsewake=int(not pos and bool(w)),
            extras=len(w - g),
            exact=int(g == w),
        )
        families.setdefault(meta[cid]["group"], []).append(g == w)
        if pos and u:
            names = [a["name"] for a in c["candidates"]]
            for n in g:
                sidx = names.index(n)
                slot_pos[sidx] += 1
                if n in w:
                    slot_caught[sidx] += 1

    res = dict(agg)
    for sidx in range(max_k):
        res[f"slot{sidx}_recall"] = f"{slot_caught[sidx]}/{slot_pos[sidx]}" if slot_pos[sidx] else "0/0"
    if any(len(v) == 4 for v in families.values()):
        res["perfect_families"] = sum(len(v) == 4 and all(v) for v in families.values())
        res["complete_families"] = sum(len(v) == 4 for v in families.values())
    return res


def compute_roi(perf: list[tuple[float, int, int]], model_tag: str, wall_s: float = 0.0) -> dict:
    if not perf:
        return {}
    lat, ins, outs = zip(*perf)
    r_in, r_out = MODEL_RATES.get(model_tag, (0.15, 0.50))
    cost = (r_in * sum(ins) + r_out * sum(outs)) / 1e6
    slat = sorted(lat)
    return {
        "n": len(perf),
        "wall_s": round(wall_s, 1),
        "p50_ms": round(statistics.median(lat), 1),
        "p95_ms": round(slat[math.ceil(0.95 * len(slat)) - 1], 1),
        "input_tokens": sum(ins),
        "output_tokens": sum(outs),
        "est_usd": round(cost, 4),
        "usd_per_1k": round(1000 * cost / len(lat), 4),
    }


def paired_bootstrap_ci(
    cases: list[dict],
    agree: dict,
    meta: dict,
    dec_a: dict[str, set[str]],
    dec_b: dict[str, set[str]],
    kind: str = "recall",
    n_boot: int = 5000,
    seed: int = 1781,
) -> list[float] | None:
    subset = []
    for c in cases:
        ref = agree[c["id"]]["reference"]
        if ref is None:
            continue
        if kind == "recall" and ref and is_unnamed(c):
            subset.append(c)
        elif kind == "falsewake" and ref == []:
            subset.append(c)
    if not subset:
        return None
    by_group = {}
    for c in subset:
        g = set(agree[c["id"]]["reference"])
        va = int(g <= dec_a[c["id"]]) if kind == "recall" else int(bool(dec_a[c["id"]]))
        vb = int(g <= dec_b[c["id"]]) if kind == "recall" else int(bool(dec_b[c["id"]]))
        by_group.setdefault(meta[c["id"]]["group"], []).append(va - vb)

    rng = random.Random(seed)
    diffs = []
    n = len(subset)
    groups = list(by_group.values())
    for _ in range(n_boot):
        s = 0
        for vals in groups:
            k = len(vals)
            for _ in range(k):
                s += vals[rng.randrange(k)]
        diffs.append(s / n)
    diffs.sort()
    return [round(diffs[int(0.025 * n_boot)], 4), round(diffs[int(0.975 * n_boot)], 4)]


def evaluate_suite(suite: str, models: list[str]) -> dict:
    test_split = "reserved" if suite == "wake_challenge" else "confirmation"
    dev_cases, dev_agree, dev_meta = load_benchmark(suite, "development")
    test_cases, test_agree, test_meta = load_benchmark(suite, test_split)

    jev_dev, _ = load_jev_preds(suite, "development", dev_cases)
    jev_test, jev_perf = load_jev_preds(suite, test_split, test_cases)
    false_budget = compute_metrics(dev_cases, dev_agree, dev_meta, jev_dev).get("falsewake", 0) if jev_dev else 0
    zero_dec = {c["id"]: set() for c in test_cases}

    out = {
        "suite": suite,
        "test_split": test_split,
        "k_candidates": len(test_cases[0]["candidates"]),
        "dev_false_budget": false_budget,
        "models": {},
    }

    rule_test = {c["id"]: set(shortcut_rule(c)) for c in test_cases}
    out["models"]["prev_agent_qmark"] = {
        "metrics": compute_metrics(test_cases, test_agree, test_meta, rule_test),
        "channels": {
            ch: compute_metrics([c for c in test_cases if c["channel"] == ch], test_agree, test_meta, rule_test)
            for ch in ("email", "Slack")
        },
    }

    if jev_test is not None:
        out["models"]["jev"] = {
            "metrics": compute_metrics(test_cases, test_agree, test_meta, jev_test),
            "channels": {
                ch: compute_metrics([c for c in test_cases if c["channel"] == ch], test_agree, test_meta, jev_test)
                for ch in ("email", "Slack")
            },
            "roi": compute_roi(jev_perf, "jev"),
        }

    ref_baseline = jev_test if jev_test is not None else zero_dec
    ref_fw = out["models"]["jev"]["metrics"].get("falsewake", 0) if jev_test is not None else 0

    for m in models:
        dev_scores, _, _ = load_score_preds(m, suite, "development", dev_cases, perm_mode="")
        test_scores, test_perf, wall_s = load_score_preds(m, suite, test_split, test_cases, perm_mode="")
        if dev_scores is None or test_scores is None:
            continue
        t = calibrate_threshold(dev_cases, dev_agree, dev_scores, false_budget)
        dec = {c["id"]: {n for n, v in test_scores[c["id"]].items() if v >= t} for c in test_cases}
        entry = {
            "threshold": t,
            "metrics": compute_metrics(test_cases, test_agree, test_meta, dec),
            "channels": {
                ch: compute_metrics([c for c in test_cases if c["channel"] == ch], test_agree, test_meta, dec)
                for ch in ("email", "Slack")
            },
            "roi": compute_roi(test_perf, m, wall_s=wall_s),
            "ci95_vs_zero_or_jev": {
                "recall": paired_bootstrap_ci(test_cases, test_agree, test_meta, dec, ref_baseline, "recall"),
                "falsewake": paired_bootstrap_ci(test_cases, test_agree, test_meta, dec, ref_baseline, "falsewake"),
            },
        }
        retro_t = calibrate_threshold(test_cases, test_agree, test_scores, ref_fw)
        retro_dec = {c["id"]: {n for n, v in test_scores[c["id"]].items() if v >= retro_t} for c in test_cases}
        entry["retrospective_0fw"] = {
            "threshold": retro_t,
            "caught": compute_metrics(test_cases, test_agree, test_meta, retro_dec).get("caught", 0),
            "falsewake": compute_metrics(test_cases, test_agree, test_meta, retro_dec).get("falsewake", 0),
        }

        # Check all available permutation audits (rev, rot1)
        perms = {}
        for pm in ("rev", "rot1"):
            p_scores, _, _ = load_score_preds(m, suite, test_split, test_cases, perm_mode=pm)
            if p_scores is None:
                continue
            p_dec = {c["id"]: {n for n, v in p_scores[c["id"]].items() if v >= t} for c in test_cases}
            flips = sum(1 for c in test_cases if dec[c["id"]] != p_dec[c["id"]])
            max_dp = max(abs(test_scores[c["id"]][n] - p_scores[c["id"]][n]) for c in test_cases for n in test_scores[c["id"]])
            perms[pm] = {
                "total_turns": len(test_cases),
                "decision_flips": flips,
                "flip_rate": round(flips / len(test_cases), 4),
                "max_prob_delta": round(max_dp, 6),
                "permuted_metrics": compute_metrics(test_cases, test_agree, test_meta, p_dec),
            }
        if perms:
            entry["order_invariance"] = perms
        out["models"][m] = entry

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Bet B wake-routing scorecards locally.")
    parser.add_argument("--suites", nargs="+", default=ALL_SUITES)
    parser.add_argument("--models", nargs="+", default=ALL_MODELS)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    results = {}
    for s in args.suites:
        results[s] = evaluate_suite(s, args.models)
        k = results[s]["k_candidates"]
        print(f"\n=== {s} ({results[s]['test_split']}, K={k}) ===")
        for name, d in results[s]["models"].items():
            m = d["metrics"]
            slots = " ".join(f"s{i}={m.get(f'slot{i}_recall','0/0')}" for i in range(k))
            ord_parts = []
            for pm, oi in d.get("order_invariance", {}).items():
                ord_parts.append(f"{pm}:{oi['decision_flips']}/{oi['total_turns']}(Δ{oi['max_prob_delta']:.3f})")
            ord_s = (" | " + " ".join(ord_parts)) if ord_parts else ""
            fam_s = f" | fam={m['perfect_families']}/{m['complete_families']}" if "perfect_families" in m else ""
            ret = d.get("retrospective_0fw")
            ret_s = f" | @0fw={ret['caught']}/{m.get('unpos',0)}" if ret else ""
            usd = d.get("roi", {}).get("usd_per_1k")
            usd_s = f" | ${usd:.3f}/1k" if usd is not None else ""
            print(
                f"  {name:20s}: caught={m.get('caught',0):2d}/{m.get('unpos',0):2d} ({slots}) "
                f"fw={m.get('falsewake',0):2d}/{m.get('quiet',0):3d} "
                f"exact={m.get('exact',0):3d}/{m.get('scorable',0):3d}{fam_s}{ret_s}{usd_s}{ord_s}"
            )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved full scorecard to {args.out}")


if __name__ == "__main__":
    main()
