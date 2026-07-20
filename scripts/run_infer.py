#!/usr/bin/env python
"""Run a single optimized Diffusers inference and optionally save the image."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diff_infer.engine.pipeline import build_pipeline, run_inference
from diff_infer.memory.optimize import MemoryConfig, apply_memory_optimizations, peak_vram_mb, reset_vram_stats
from diff_infer.quant.int8 import QuantConfig, apply_quantization


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Diffusers inference with memory + INT quant options")
    p.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    p.add_argument("--prompt", type=str, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--scheduler", type=str, default=None)
    p.add_argument("--quant", type=str, default=None, help="none|int8_dynamic|int8_weight_only")
    p.add_argument("--out", type=str, default=str(ROOT / "outputs" / "sample.png"))
    p.add_argument("--no-save", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_id = cfg["model_id"]
    dtype = cfg.get("dtype", "float16")
    device = cfg.get("device", "cuda")
    scheduler = args.scheduler or cfg.get("scheduler", "dpm")
    prompt = args.prompt or cfg["prompt"]
    negative = cfg.get("negative_prompt", "")
    height = args.height or cfg.get("height", 512)
    width = args.width or cfg.get("width", 512)
    steps = args.steps or cfg.get("num_inference_steps", 30)
    guidance = cfg.get("guidance_scale", 7.5)
    seed = cfg.get("seed", 42)

    mem_cfg = MemoryConfig.from_dict(cfg.get("memory"))
    quant_cfg = QuantConfig.from_dict(cfg.get("quant"))
    if args.quant:
        quant_cfg.mode = args.quant

    print(f"[load] {model_id} dtype={dtype} scheduler={scheduler}")
    pipe = build_pipeline(model_id, dtype=dtype, device=device, scheduler=scheduler)

    mem_applied = apply_memory_optimizations(pipe, mem_cfg)
    print(f"[memory] {mem_applied}")

    quant_info = apply_quantization(pipe, quant_cfg)
    print(f"[quant] {json.dumps(quant_info)}")

    reset_vram_stats()
    image = run_inference(
        pipe,
        prompt=prompt,
        negative_prompt=negative,
        height=height,
        width=width,
        num_inference_steps=steps,
        guidance_scale=guidance,
        seed=seed,
        device=device,
    )

    meta = {
        "model_id": model_id,
        "scheduler": scheduler,
        "height": height,
        "width": width,
        "steps": steps,
        "memory": mem_applied,
        "quant": quant_info,
        "peak_vram_mb": peak_vram_mb(),
    }
    print(f"[done] peak_vram_mb={meta['peak_vram_mb']:.1f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not args.no_save:
        image.save(out)
        print(f"[save] {out}")
    (out.parent / "last_run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
