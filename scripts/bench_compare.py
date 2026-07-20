#!/usr/bin/env python
"""Compare baseline vs memory opts vs INT8 on the same Diffusers SD pipeline."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diff_infer.bench.runner import benchmark_once
from diff_infer.engine.pipeline import build_pipeline
from diff_infer.memory.optimize import MemoryConfig, apply_memory_optimizations
from diff_infer.quant.int8 import QuantConfig, apply_quantization


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark Diffusers memory + INT quantization")
    p.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    p.add_argument("--out-dir", type=str, default=str(ROOT / "outputs" / "bench"))
    p.add_argument("--skip-int8-dynamic", action="store_true")
    return p.parse_args()


def load_fresh_pipe(cfg: dict):
    return build_pipeline(
        cfg["model_id"],
        dtype=cfg.get("dtype", "float16"),
        device=cfg.get("device", "cuda"),
        scheduler=cfg.get("scheduler", "dpm"),
    )


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    prompt = cfg["prompt"]
    negative = cfg.get("negative_prompt", "")
    height = cfg.get("height", 512)
    width = cfg.get("width", 512)
    steps = cfg.get("num_inference_steps", 30)
    guidance = cfg.get("guidance_scale", 7.5)
    seed = cfg.get("seed", 42)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []

    # 1) Baseline: no memory opts, no quant
    print("=== baseline ===")
    pipe = load_fresh_pipe(cfg)
    # Explicitly leave memory opts off
    r = benchmark_once(
        pipe,
        label="baseline_fp16",
        prompt=prompt,
        negative_prompt=negative,
        height=height,
        width=width,
        steps=steps,
        guidance_scale=guidance,
        seed=seed,
        extra={"memory": {}, "quant": "none"},
    )
    results.append(r)
    print(r)

    # 2) Memory optimizations
    print("=== memory optimized ===")
    pipe = load_fresh_pipe(cfg)
    mem_cfg = MemoryConfig(
        attention_slicing=True,
        vae_slicing=True,
        vae_tiling=False,
        cpu_offload=False,
    )
    mem_applied = apply_memory_optimizations(pipe, mem_cfg)
    r = benchmark_once(
        pipe,
        label="memory_slicing",
        prompt=prompt,
        negative_prompt=negative,
        height=height,
        width=width,
        steps=steps,
        guidance_scale=guidance,
        seed=seed,
        extra={"memory": mem_applied, "quant": "none"},
    )
    results.append(r)
    print(r)

    # 3) Memory + INT8 weight-only
    print("=== memory + int8_weight_only ===")
    pipe = load_fresh_pipe(cfg)
    apply_memory_optimizations(pipe, mem_cfg)
    qinfo = apply_quantization(pipe, QuantConfig(mode="int8_weight_only"))
    r = benchmark_once(
        pipe,
        label="memory_int8_weight_only",
        prompt=prompt,
        negative_prompt=negative,
        height=height,
        width=width,
        steps=steps,
        guidance_scale=guidance,
        seed=seed,
        extra={"memory": mem_applied, "quant": qinfo},
    )
    results.append(r)
    print(r)

    # 4) Optional dynamic INT8 (often CPU-oriented)
    if not args.skip_int8_dynamic:
        print("=== int8_dynamic (may be slow on GPU) ===")
        pipe = load_fresh_pipe(cfg)
        apply_memory_optimizations(pipe, mem_cfg)
        qinfo = apply_quantization(pipe, QuantConfig(mode="int8_dynamic"))
        r = benchmark_once(
            pipe,
            label="int8_dynamic",
            prompt=prompt,
            negative_prompt=negative,
            height=height,
            width=width,
            steps=min(steps, 10),
            guidance_scale=guidance,
            seed=seed,
            extra={"memory": mem_applied, "quant": qinfo},
        )
        results.append(r)
        print(r)

    rows = [x.to_dict() for x in results]
    (out_dir / "bench_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with open(out_dir / "bench_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["label", "latency_s", "peak_vram_mb", "height", "width", "steps"],
        )
        w.writeheader()
        for row in rows:
            w.writerow({k: row[k] for k in w.fieldnames})

    print(f"Wrote {out_dir / 'bench_results.json'}")


if __name__ == "__main__":
    main()
