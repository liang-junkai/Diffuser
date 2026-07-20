"""Benchmark helpers: latency + peak VRAM."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import torch

from diff_infer.engine.pipeline import run_inference
from diff_infer.memory.optimize import peak_vram_mb, reset_vram_stats


@dataclass
class BenchResult:
    label: str
    latency_s: float
    peak_vram_mb: float
    height: int
    width: int
    steps: int
    extra: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


def benchmark_once(
    pipe: Any,
    *,
    label: str,
    prompt: str,
    negative_prompt: str = "",
    height: int = 512,
    width: int = 512,
    steps: int = 30,
    guidance_scale: float = 7.5,
    seed: int = 42,
    warmup: bool = True,
    extra: Optional[Dict[str, Any]] = None,
) -> BenchResult:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if warmup:
        _ = run_inference(
            pipe,
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=height,
            width=width,
            num_inference_steps=min(2, steps),
            guidance_scale=guidance_scale,
            seed=seed,
            device=device,
        )

    reset_vram_stats()
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    _ = run_inference(
        pipe,
        prompt=prompt,
        negative_prompt=negative_prompt,
        height=height,
        width=width,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        seed=seed,
        device=device,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    latency = time.perf_counter() - t0

    return BenchResult(
        label=label,
        latency_s=latency,
        peak_vram_mb=peak_vram_mb(),
        height=height,
        width=width,
        steps=steps,
        extra=extra or {},
    )
