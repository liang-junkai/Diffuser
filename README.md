# Diff-Infer Lab

**Diffusers-first** toolkit for optimizing **standard diffusion** (Stable Diffusion) inference:
memory (VRAM) reduction and **INT8** quantization — with a simple benchmark harness and optional HTTP demo.

This project is intentionally built **on top of [Hugging Face Diffusers](https://github.com/huggingface/diffusers)**, not a from-scratch CUDA engine. The goal is a clear, reproducible stack that maps to production concerns: schedulers & resolution, activation/VRAM management, and INT quantization.

## Features

| Area | What you get |
|------|----------------|
| **Standard diffusion engine** | `StableDiffusionPipeline`, pluggable schedulers (`euler` / `dpm` / `unipc` / `ddim`), dynamic `height`×`width` |
| **Memory (VRAM) opts** | Diffusers built-ins: attention slicing, VAE slicing/tiling, optional model CPU offload |
| **INT quantization** | `int8_weight_only` (per-channel WOQ on UNet `Linear`) and `int8_dynamic` (`torch.ao`) |
| **Benchmark** | Side-by-side latency & peak VRAM CSV/JSON |
| **Optional serve** | Minimal FastAPI `/generate` endpoint |

## Repository layout

```text
Diffuser/
  configs/default.yaml     # model, steps, memory & quant switches
  diff_infer/
    engine/                # Diffusers pipeline + schedulers
    memory/                # VRAM optimization wrappers
    quant/                 # INT8 methods
    bench/                 # timing / VRAM helpers
  scripts/
    run_infer.py           # single run
    bench_compare.py       # baseline vs memory vs INT8
    serve_api.py           # optional API
  requirements.txt
  README.md
```

## Quick start

```bash
cd Diffuser
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt

# First run downloads SD v1.5 weights from Hugging Face
python scripts/run_infer.py --config configs/default.yaml

# Compare optimizations
python scripts/bench_compare.py --config configs/default.yaml
```

Outputs go to `outputs/` (gitignored).

### Useful flags

```bash
# Memory + INT8 weight-only
python scripts/run_infer.py --quant int8_weight_only --steps 25

# Scheduler / resolution
python scripts/run_infer.py --scheduler unipc --height 512 --width 768

# Optional API (pip install fastapi uvicorn)
python scripts/serve_api.py --port 8000
```

## Configuration

See `configs/default.yaml`:

- **`model_id`**: default `runwayml/stable-diffusion-v1-5` (standard UNet diffusion)
- **`scheduler`**: `dpm` | `euler` | `unipc` | `ddim`
- **`memory.*`**: Diffusers VRAM switches
- **`quant.mode`**: `none` | `int8_weight_only` | `int8_dynamic`

## Design notes (how this maps to inference JD themes)

1. **Inference engine (Diffusers)**  
   Multi-step sampling, guidance, and resolution are exposed as first-class parameters. Schedulers are swapped via Diffusers scheduler configs — the standard way to change sampling trajectories without retraining.

2. **Memory / intermediate-state pressure**  
   Diffusion peaks VRAM on UNet activations and VAE decode. We use Diffusers’ **attention slicing** and **VAE slicing/tiling** (and optional CPU offload) to reduce resident intermediates — the practical Diffusers analogue to “don’t keep full state hot,” related in *spirit* to paged/cached activation management (full PagedAttention is an LLM-serving idea; for diffusion, step/activation caching such as DeepCache/TeaCache is the closer research line).

3. **INT quantization**  
   - **`int8_weight_only`**: pack UNet `Linear` weights to INT8 with per-channel scales; matmul uses dequantized weights (WOQ-style). Good demo of **weight compression**.  
   - **`int8_dynamic`**: PyTorch dynamic quantization on `Linear` (best supported on CPU). Demonstrates an **INT8 compute** path.

4. **Serving**  
   `serve_api.py` shows how an optimized pipeline is wrapped behind HTTP — a stepping stone toward batching / K8s, not a full cluster product.

## Related open source

| Project | Role |
|---------|------|
| [huggingface/diffusers](https://github.com/huggingface/diffusers) | Core dependency |
| [NVIDIA TensorRT Model Optimizer – Diffusers](https://github.com/NVIDIA/TensorRT-Model-Optimizer/blob/main/examples/diffusers/README.md) | Production INT8/FP8 + cache diffusion |
| [TensorRT-LLM VisualGen](https://nvidia.github.io/TensorRT-LLM/models/visual-generation.html) | Industrial diffusion serving + TeaCache |
| [vLLM-Omni TeaCache](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/diffusion/cache_acceleration/teacache/) | Diffusion step caching + serve |
| DeepCache / Cache-DiT papers | Training-free step/block reuse |

## Hardware notes

- **GPU (CUDA)** recommended for FP16 + memory slicing + `int8_weight_only`.
- Without CUDA, the pipeline falls back to CPU (slower; prefer fewer steps).
- First launch downloads model weights; ensure disk space and HF access.

## Disclaimer

Research / portfolio code. INT8 paths are **educational implementations** on Diffusers UNet modules; for production TensorRT / ModelOpt / TRT-LLM VisualGen are recommended.

## License

MIT (code in this repository). Model weights follow their respective Hugging Face licenses (e.g., CreativeML Open RAIL-M for SD 1.5).
