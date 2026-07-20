"""Memory (VRAM) optimizations built on Diffusers APIs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch


@dataclass
class MemoryConfig:
    attention_slicing: bool = True
    vae_slicing: bool = True
    vae_tiling: bool = False
    cpu_offload: bool = False

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "MemoryConfig":
        d = d or {}
        return cls(
            attention_slicing=bool(d.get("attention_slicing", True)),
            vae_slicing=bool(d.get("vae_slicing", True)),
            vae_tiling=bool(d.get("vae_tiling", False)),
            cpu_offload=bool(d.get("cpu_offload", False)),
        )


def apply_memory_optimizations(pipe: Any, cfg: MemoryConfig) -> Dict[str, str]:
    """
    Apply Diffusers memory optimizations.

    These reduce peak VRAM via activation slicing / tiled VAE decode /
    sequential offload — analogous in spirit to paging intermediate state
    rather than keeping full activations resident.
    """
    applied = {}

    if cfg.cpu_offload:
        # Moves modules between CPU/GPU; large VRAM win, higher latency.
        if hasattr(pipe, "enable_model_cpu_offload"):
            pipe.enable_model_cpu_offload()
            applied["cpu_offload"] = "model_cpu_offload"
        elif hasattr(pipe, "enable_sequential_cpu_offload"):
            pipe.enable_sequential_cpu_offload()
            applied["cpu_offload"] = "sequential_cpu_offload"
    else:
        if cfg.attention_slicing and hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()
            applied["attention_slicing"] = "on"
        if cfg.vae_slicing and hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()
            applied["vae_slicing"] = "on"
        if cfg.vae_tiling and hasattr(pipe, "enable_vae_tiling"):
            pipe.enable_vae_tiling()
            applied["vae_tiling"] = "on"

    return applied


def peak_vram_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024**2)


def reset_vram_stats() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
