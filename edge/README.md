# WakeSym-4B Edge Weights (Apache-2.0 Base: `Qwen/Qwen3.5-4B`)

Standalone edge artifacts for **WakeSym-4B v1**, trained on the zero-leakage 360-case WakeSym corpus (`Qwen/Qwen3.5-4B`, rank-16 LoRA, `train_unembed=False`, seed 31) using the candidate-centric symmetric prompt representation (`0/616` order flips, `max Δp = 0.0000`).

## Exported Artifacts

1. **`wakesym-4b-v1-peft/`** (`123.8 MiB`, 248 LoRA factor pairs)
   - Standard Hugging Face PEFT adapter (`adapter_model.safetensors` + `adapter_config.json`) downloaded from Tinker `external_weights/wakesym-4b-v1-ext` (`sha256: b48522dcaffd1442`).
2. **`wakesym-4b-v1-4bit-mlx/`** (`3.064 GiB`)
   - Standalone fused 4-bit Apple Silicon MLX checkpoint (`mlx_lm` ready; fused onto `mlx-community/Qwen3.5-4B-OptiQ-4bit` in `3.72s`).
   - Verified locally on Apple Silicon across **216 confirmation turns (552 candidate evaluations)**:
     - **94.93%** binary@0.5 parity vs. hosted BF16 Tinker (**95.56%** on real $K=3$ archived emails; **93.75%** on 4-way minimal pairs)
     - **3.05 pp** median probability drift
     - **401.6 ms/candidate** (`805.7 ms/turn`, $K=2$) on `silent_new_task` (**3.6× faster** than hosted Tinker), **3.83–4.78 GiB** peak Metal VRAM, **1.46–1.63s** load time, **$0.00/1k** marginal API cost
     - Real $K=3$ archived email prospective performance: **16/32** caught, **3/76** false wakes, **88/108 (81.5%)** exact
3. **`wakesym-4b-v1-gguf/`**
   - Standalone quantized `wakesym-4b-v1-Q4_K_M.gguf` + Ollama `Modelfile` for `llama.cpp`, `llama-server`, and `ollama create wakesym-4b -f Modelfile`.

## Local Usage (Apple Silicon MLX)

```sh
uvx --from "wakesym[mlx] @ git+https://github.com/WellDunDun/wakesym" \
  wakesym demo --model WellDunDun/wakesym-4b-v1-4bit-mlx
```

## Local Usage (Ollama / llama.cpp)

```sh
llama-server -hf WellDunDun/wakesym-4b-v1-GGUF:Q4_K_M --alias wakesym-4b-v1 --port 8080

# Or create an Ollama model locally after downloading wakesym-4b-v1-Q4_K_M.gguf
ollama create wakesym-4b-v1 -f Modelfile
```
