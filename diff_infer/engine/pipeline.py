"""Standard Diffusers pipeline factory: schedulers, resolution, dtype."""

from __future__ import annotations

from typing import Any, Optional

import torch
from diffusers import (
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerDiscreteScheduler,
    StableDiffusionPipeline,
    UniPCMultistepScheduler,
)

SCHEDULER_MAP = {
    "euler": EulerDiscreteScheduler,
    "dpm": DPMSolverMultistepScheduler,
    "unipc": UniPCMultistepScheduler,
    "ddim": DDIMScheduler,
}


def resolve_dtype(name: str) -> torch.dtype:
    name = (name or "float16").lower()
    if name in {"fp16", "float16"}:
        return torch.float16
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    return torch.float32


def build_pipeline(
    model_id: str,
    *,
    dtype: str = "float16",
    device: str = "cuda",
    scheduler: str = "dpm",
    local_files_only: bool = False,
) -> StableDiffusionPipeline:
    """Load a standard Stable Diffusion pipeline from Diffusers."""
    torch_dtype = resolve_dtype(dtype)
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        safety_checker=None,
        local_files_only=local_files_only,
    )

    sched_cls = SCHEDULER_MAP.get(scheduler.lower())
    if sched_cls is None:
        raise ValueError(f"Unknown scheduler '{scheduler}'. Choose from {list(SCHEDULER_MAP)}")
    pipe.scheduler = sched_cls.from_config(pipe.scheduler.config)

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        if torch_dtype == torch.float16:
            pipe.to(torch.float32)

    if device != "cpu":
        pipe = pipe.to(device)
    return pipe


@torch.inference_mode()
def run_inference(
    pipe: StableDiffusionPipeline,
    *,
    prompt: str,
    negative_prompt: str = "",
    height: int = 512,
    width: int = 512,
    num_inference_steps: int = 30,
    guidance_scale: float = 7.5,
    seed: Optional[int] = 42,
    device: Optional[str] = None,
) -> Any:
    """Run one text-to-image generation with optional fixed seed."""
    generator = None
    if seed is not None:
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        generator = torch.Generator(device=dev if dev != "mps" else "cpu").manual_seed(seed)

    # Diffusers expects height/width divisible by 8
    height = max(64, (height // 8) * 8)
    width = max(64, (width // 8) * 8)

    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt or None,
        height=height,
        width=width,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generator,
    )
    return result.images[0]
