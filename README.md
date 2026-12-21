# WakeSym

**Candidate-centric, order-invariant decision models for multi-agent wake routing** — teaching silent specialist agents in Slack channels and email threads **when to wake up and when to stay quiet**, no matter what order you list them or how many agents join the channel.

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](pyproject.toml)
[![Paper PDF](https://img.shields.io/badge/Paper-Research_Preprint_PDF-b31b1b.svg)](paper/wakesym_arxiv.pdf)
[![Blog Post](https://img.shields.io/badge/Blog-danielpetro.dev-ce3a09.svg)](https://danielpetro.dev/blog/wakesym-order-invariant-wake-routing/)
[![Hugging Face MLX](https://img.shields.io/badge/HuggingFace-WakeSym_4B_MLX-ffcc00.svg)](https://huggingface.co/WellDunDun/wakesym-4b-v1-4bit-mlx)

![WakeSym overview: flat prompts suffer 42/616 order flips and 0/14 K=3 Slot-2 recall even with order augmentation, while candidate-centric WakeSym guarantees 0/616 flips and 0/76 prospective K=3 false wakes](assets/cover.png)

## Why WakeSym?

When multiple silent specialist agents monitor a live Slack channel or email thread (~95% human chatter), standard flat-prompt routers fail in two surprising ways:

1. **Order-permutation augmentation does not fix positional bias.** Reversing two agents on our first fine-tuned flat router kept aggregate recall at `4/10` while flipping **all four caught requests**. Retraining with `2×` order-shuffled rosters still left **`42/616` order flips** on `Inkling-2-Mini` (`max |Δp| = 0.930`) and **`24/616` flips** on `Qwen3.5-4B` (`max |Δp| = 0.979`).
2. **Adding a third agent breaks flat routers completely.** Trained on `K = 2` rosters and tested zero-shot on a new `K = 3` real archived email benchmark (`120` held-out emails from `ubuntu-users` and `libc-help`), **every flat-prompt `Inkling-2-Mini` model collapsed to `0/14` (0%) recall on Slot 2.**

**WakeSym** fixes both structurally by decomposing a `K`-agent turn into `K` symmetric focal-candidate queries: each candidate is placed in a canonical focal slot while its remaining peers are sorted canonically by `(name, role)`, and the model emits a single calibrated decision token (`choice#A` = wake, `choice#B` = stay quiet).

- **Exact `S_K` permutation invariance:** **`0/616` order flips (`max |Δp| = 0.0000`)** bit-for-bit across every architecture and seed.
- **Zero-shot generalization to any roster size `K`:** Recovers balanced recall across all 3 slots on real `K = 3` emails without ever seeing `K = 3` in training, with **`0/76` (0.0%) prospective false wakes** on both `WakeSym-Mini` seeds.
- **Beats 397B–594B zero-shot models at `2.0–3.3×` lower cost:** `WakeSym-Mini` catches `17/32`–`20/32` at exact zero false wakes on `K = 3` emails vs. `12/32` (`594B` `Inkling-2-Small`) and `10/32` (`397B` `Qwen3.5-397B-A17B`) at `$0.286/1k` vs. `$0.572` and `$0.806`.
- **Runs completely offline on Apple Silicon & `llama.cpp`:** Standalone Apache-2.0 `WakeSym-4B v1` runs in **`401.6 ms/cand`** (`3.83–4.78 GiB` Metal VRAM, `94.93%` parity vs. hosted BF16, `$0` API cost).

![Order invariance across 616 permuted turns](assets/fig2_order_invariance.png)

![Out-of-distribution K=3 real email recall by roster slot](assets/fig3_k3_slot_collapse.png)

---

## Quickstart

### 1. Verify exact `K!` prompt symmetry (zero dependencies, runs in <1s)

```bash
uvx --from "git+https://github.com/WellDunDun/wakesym" wakesym verify-symmetry
```

### 2. Run WakeSym-4B v1 completely offline on Apple Silicon (4-bit MLX)

Auto-downloads [`WellDunDun/wakesym-4b-v1-4bit-mlx`](https://huggingface.co/WellDunDun/wakesym-4b-v1-4bit-mlx) (`3.064 GiB`, Apache-2.0) and scores a real `K = 3` `ubuntu-users` email + quiet follow-up with `$0` API cost:

```bash
uvx --from "wakesym[mlx] @ git+https://github.com/WellDunDun/wakesym" \
  wakesym demo --model WellDunDun/wakesym-4b-v1-4bit-mlx
```

Score your own `cases.json` file locally:

```bash
uvx --from "wakesym[mlx] @ git+https://github.com/WellDunDun/wakesym" \
  wakesym score --cases my_cases.json --out predictions.json
```

The [MLX scorer](src/wakesym/mlx_scorer.py) now projects only the final hidden state onto the two A/B rows. Each candidate gets a single full prompt pass. [Development measurements](benchmarks/mlx_ablation.md) explain why prefix caching stays disabled.

### 3. Run via `llama.cpp` or Ollama (`Q4_K_M` GGUF)

```bash
# Serve directly from Hugging Face with llama-server
llama-server -hf WellDunDun/wakesym-4b-v1-GGUF:Q4_K_M --alias wakesym-4b-v1 --port 8080

# Or create an Ollama model using edge/Modelfile
ollama create wakesym-4b-v1 -f edge/Modelfile
```

---

## Open-Weight Models & Checkpoints (Apache-2.0)

| Artifact | Format / Size | Runtime | Link |
|---|---|---|---|
| **WakeSym-4B v1 (PEFT LoRA)** | `123.8 MiB` Rank-16 LoRA (`Qwen3.5-4B`, `lora_alpha=32`, scale 2) | PyTorch / Transformers / PEFT | [`WellDunDun/wakesym-4b-v1`](https://huggingface.co/WellDunDun/wakesym-4b-v1) |
| **WakeSym-4B v1 (4-bit MLX)** | `3.064 GiB` fused 4-bit | Apple Silicon (`mlx-lm`, [original K=2 p50 of 402 ms/candidate](edge/parity_summary.json)) | [`WellDunDun/wakesym-4b-v1-4bit-mlx`](https://huggingface.co/WellDunDun/wakesym-4b-v1-4bit-mlx) |
| **WakeSym-4B v1 (`Q4_K_M` GGUF)** | `2.523 GiB` GGUF + Ollama `Modelfile` | `llama.cpp` / Ollama (`422–603 ms/cand`) | [`WellDunDun/wakesym-4b-v1-GGUF`](https://huggingface.co/WellDunDun/wakesym-4b-v1-GGUF) |
| **Hosted Tinker Checkpoints** | `Inkling-2-Mini` & `Qwen3.5-4B` (2 seeds each) | Tinker sampler API | See URIs below |

```text
WakeSym-Mini (s31): tinker://1c66ed86-8e6c-5522-90ee-61d01cb41392:train:0/sampler_weights/wake-sym-v2
WakeSym-Mini (s42): tinker://f4988661-3ce0-57c3-8b48-e62edeea802e:train:0/sampler_weights/mini-sym-s42
WakeSym-4B (s31):   tinker://4ca63af5-6be5-5be8-8805-f93e59990165:train:0/sampler_weights/qwen4b-sym-s31
WakeSym-4B (s42):   tinker://ab628f5c-8daa-5cbf-b4ae-85016df6b0eb:train:0/sampler_weights/qwen4b-sym-s42
```

---

## Five-Benchmark Scorecard (1,296 Held-Out Turns)

Every operating threshold was frozen prospectively on separate dev splits before touching confirmation data. Full machine-readable results and SHA-256 hashes live in [`benchmarks/scorecard.json`](benchmarks/scorecard.json) and [`benchmarks/results.sha256`](benchmarks/results.sha256).

| Model | Real Silent `K=2` (`n=10`, quiet `209`) | Real Email `K=3` (`n=32`, quiet `76`) | 4-Way Minimal (`n=48`, quiet `48`) | Challenge (`n=15`, quiet `18`) | Real Mixed (`n=74`, quiet `434`) | Order Flips (`n=616`) | Est. Cost / 1k (`K=3`) |
|---|---|---|---|---|---|---|---|
| `prev_agent+?` heuristic | 0/10 (0 fw) | 0/32 (0 fw) | 0/48 (0 fw) | 2/15 (6 fw) | 44/74 (25 fw) | — | $0.000 |
| `Jev` (production baseline) | 0/10 (0 fw) | — | 0/48 (0 fw) | 1/15 (0 fw) | 2/74 (0 fw) | — | $0.056 (`K=2`) |
| `Inkling-2-Small` 594B ZS | 2/10 (7 fw) | 20/32 (2 fw) · **12/32 @0fw** | 39/48 (5 fw) · 13/48 @0fw | 7/15 (0 fw) | 13/74 (0 fw) | — | $0.572 |
| `Qwen3.5-397B-A17B` ZS | 6/10 (0 fw) | 26/32 (3 fw) · **10/32 @0fw** | 33/48 (2 fw) · 14/48 @0fw | 4/15 (0 fw) | 2/74 (1 fw) | — | $0.806 |
| `wake-binary-v1` (flat) | 4/10 (2 fw) | 6/32 (1 fw) · **0/14 Slot-2** | 47/48 (10 fw) | 14/15 (2 fw) | 19/74 (2 fw) | 55/616 (8.9%) | $0.278 |
| `Mini flat+aug` (2× order) | 0/10 (0 fw) | 6/32 (2 fw) · **0/14 Slot-2** | 47/48 (11 fw) | 10/15 (0 fw) | 0/74 (0 fw) | 42/616 (6.8%) | $0.278 |
| **`WakeSym-Mini` (s31)** | **7/10** (2 fw) | **13/32 (0 fw)** · **17/32 @0fw** | **45/48** (4 fw) | **15/15** (2 fw) | **45/74** (10 fw) | **0/616 (0.0%)** | **$0.286** |
| **`WakeSym-Mini` (s42)** | **8/10** (2 fw) · **8/10 @0fw** | **16/32 (0 fw)** · **20/32 @0fw** | **34/48** (4 fw) | **14/15** (0 fw) | **51/74** (15 fw) | **0/616 (0.0%)** | **$0.286** |
| **`WakeSym-4B` (s31)** | 5/10 (3 fw) | **16/32** (4 fw) | **42/48** (2 fw) · **35/48 @0fw** | 10/15 (1 fw) | 6/74 (0 fw) | **0/616 (0.0%)** | **$0.242** |
| **`WakeSym-4B` (s42)** | 6/10 (6 fw) | **16/32** (4 fw) | 32/48 (0 fw) · **36/48 @0fw** | 13/15 (3 fw) | 1/74 (2 fw) | **0/616 (0.0%)** | **$0.242** |

![Cost vs. accuracy Pareto frontier](assets/fig1_pareto_cost.png)

---

## Repository Layout

- [`src/wakesym/`](src/wakesym/) — Canonical permutation-invariant prompt builder (`prompt.py`), local Apple Silicon 4-bit MLX scorer (`mlx_scorer.py`), and `wakesym` CLI (`cli.py`).
- [`benchmarks/`](benchmarks/) — Provider-independent local evaluator (`evaluate.py`), frozen 5-benchmark `scorecard.json`, and `results.sha256`.
- [`edge/`](edge/) — Ollama `Modelfile`, 552-candidate local MLX vs. hosted BF16 `parity_summary.json`, and `edge.sha256` checksums.
- [`audit/human_audit_packet.html`](audit/human_audit_packet.html) — Self-contained 100-case blind offline HTML audit packet.
- [`paper/`](paper/) — Preprint PDF ([`wakesym_arxiv.pdf`](paper/wakesym_arxiv.pdf)), LaTeX source (`main.tex`, `references.bib`), and publication figures (verified with [`arxiv-preflight`](https://github.com/WellDunDun/arxiv-preflight)).
- [`tests/`](tests/) — Automated pytest invariant suite (`pytest`).

## Related Projects

- **[Checkhound](https://github.com/WellDunDun/checkhound)** — Open-weight Apache-2.0 multimodal 3-way prompt-injection & action-hijack guardrails ([blog post](https://danielpetro.dev/blog/checkhound-stopping-prompt-injection-without-breaking-agents/)).
- **[`arxiv-preflight`](https://github.com/WellDunDun/arxiv-preflight)** — Zero-dependency Python CLI for auditing and packaging arXiv LaTeX submissions.

## Citation

```bibtex
@misc{petro_wakesym_2026,
  title  = {WakeSym: Order-Invariant Decision Models for Multi-Agent Wake Routing},
  author = {Daniel Petro},
  year   = {2026},
  url    = {https://github.com/WellDunDun/wakesym}
}
```
