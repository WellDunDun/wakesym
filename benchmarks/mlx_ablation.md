# WakeSym-4B v1 MLX development ablation

The [production scorer](../src/wakesym/mlx_scorer.py) uses Stage A with single-pass prefill. Unsupported output heads retain full-vocabulary inference. Stage B remains experimental because splitting prefill changed decisions.

## Production verification

A [separate run](mlx_stage_a.json) on the same fused checkpoint and M3 Max used a fresh development sample with a different input digest. All 112 raw probabilities matched exactly across 44 ordered turns. No wake sets changed and no orders flipped at either threshold. These are paired measurements on 14 turns, with no prefix cache.

| K | Turn p50, full → A (ms) | Turn p95, full → A (ms) | p95 reduction | Peak Metal, full → A (GiB) |
|---|---:|---:|---:|---:|
| 2 | 842.780 → 704.199 | 1047.692 → 920.306 | 12.159% | 3.755229 → 3.658075 |
| 3 | 3719.751 → 3213.299 | 4665.974 → 4118.879 | 11.725% | 4.243870 → 3.895886 |

## Original three-way ablation

The original run kept the full-vocabulary scorer. A matched all 112 candidate probabilities but missed the 10% K=3 p95 target. B met both latency targets but exceeded the probability tolerance on 42 of 112 comparisons. It changed the local wake set for all six orders of one K=3 turn.

Apple M3 Max, MLX 0.32.5, mlx-lm 0.32.2. Local inference cost $0 in API fees and generated no tokens. The initial standalone scorer loaded in 1.509 s. The interleaved run shared a single 1.425 s load, plus 17.50 ms for the two rows and 115.56 ms for prefix prefill. Load excludes imports and does not imply a cold filesystem cache.

| K | Path | Turn p50 / p95 (ms) | Candidate p50 / p95 (ms) | Peak Metal GiB | p95 reduction | Max absolute Δp | Changed sets at 0.5 / local |
|---|---|---:|---:|---:|---:|---:|---:|
| 2 | baseline | 1232.26 / 2594.32 | 575.04 / 1345.48 | 3.805 | — | 0.00000000 | 0 / 0 |
| 2 | A | 987.42 / 1947.26 | 491.43 / 959.42 | 3.708 | 24.94% | 0.00000000 | 0 / 0 |
| 2 | B | 796.48 / 1842.07 | 377.65 / 697.71 | 3.663 | 29.00% | 0.02660633 | 0 / 0 |
| 3 | baseline | 5073.51 / 8578.52 | 1658.06 / 3020.43 | 4.300 | — | 0.00000000 | 0 / 0 |
| 3 | A | 4397.33 / 7868.38 | 1351.53 / 2765.11 | 3.952 | 8.28% | 0.00000000 | 0 / 0 |
| 3 | B | 4387.61 / 7331.20 | 1317.14 / 2670.55 | 4.179 | 14.54% | 0.05443016 | 0 / 6 |

The baseline projects the full vocabulary. A gathers A/B through the tied 8-bit embedding on this 4-bit checkpoint and projects only the final normalized position in bfloat16. B caches the 70-token system and user header, with a deep copy of 24 recurrent and 8 KV layers per candidate. Both use the same two-logit softmax.

Across 14 turns, B’s maximum absolute Δp was 0.00000000 against fresh prefix state and 0.00000000 after an unrelated request. All three paths had zero order flips. Freshly prefilling the same header reproduced the drift against single-pass scoring. One rounded score moved from 0.531209 to 0.562177, crossing the local threshold of 0.5312094092.

Preliminary checks informed the implementation. Packed two-row quantized multiplication differed on 1 of 32 distinct candidates. Gathering the native embedding rows matched all 32. Shortening the cached header to 64 tokens still shifted probabilities on 3 of the first 10 candidates.

### Original protocol

- Select development turns from silent_new_task (10) and wake_archive_k3_email (4). Take half nearest either 0.5 or the suite’s local threshold by archived MLX candidate probability, breaking ties by ID. Fill the rest at evenly spaced ranks by first-candidate token length among remaining turns. The baseline included an exact 0.5 and a score within 0.000001 of the local threshold for each K. No confirmation cases or answer keys. The [JSON](mlx_ablation.json) records the input and model digests.
- Shuffle all 20 K=2 and 24 K=3 ordered turns with seed 31. Warm one turn per K and path. Cycle through the six path orders separately per K. Synchronize Metal around each full turn including rendering. Candidate times exclude tokenization. Use inclusive linear percentiles. Peak active memory includes the shared checkpoint and resident prefix on all paths.
- Compare raw probabilities by name. Compare wake sets after rounding to six decimals at 0.5 and at the [local thresholds](../edge/parity_summary.json). Require zero changed sets and order flips, maximum absolute Δp ≤ 0.0001, and ≥10% lower p95 at both roster sizes.
- These are small, correlated development samples. Background load and swap activity varied substantially during timing. Treat the latency estimates as specific to this run.

## Reproduction

Run from the repository root with a local fused model and a private JSON array of development turns. Only aggregates are written. The two-path run alternates baseline and production order separately for each K, with no prefix state. Load time includes row preparation. The two-path check tightens the raw probability tolerance to 0.000001. Omit `--stage-a-only` to include the experimental split-prefill path.

```sh
uv run --frozen --extra mlx python benchmarks/mlx_ablation.py --stage-a-only "$MODEL" "$CASES" results.json
```
