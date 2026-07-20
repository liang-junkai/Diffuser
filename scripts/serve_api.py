#!/usr/bin/env python
"""Minimal FastAPI serving demo (optional dependency)."""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    try:
        from fastapi import FastAPI
        from fastapi.responses import Response
        import uvicorn
    except ImportError as e:
        raise SystemExit("Install fastapi & uvicorn to use the server demo.") from e

    from diff_infer.engine.pipeline import build_pipeline, run_inference
    from diff_infer.memory.optimize import MemoryConfig, apply_memory_optimizations
    from diff_infer.quant.int8 import QuantConfig, apply_quantization

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    pipe = build_pipeline(
        cfg["model_id"],
        dtype=cfg.get("dtype", "float16"),
        device=cfg.get("device", "cuda"),
        scheduler=cfg.get("scheduler", "dpm"),
    )
    apply_memory_optimizations(pipe, MemoryConfig.from_dict(cfg.get("memory")))
    apply_quantization(pipe, QuantConfig.from_dict(cfg.get("quant")))

    app = FastAPI(title="Diff-Infer Lab")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/generate")
    def generate(prompt: str, steps: int = 20, height: int = 512, width: int = 512):
        image = run_inference(
            pipe,
            prompt=prompt,
            negative_prompt=cfg.get("negative_prompt", ""),
            height=height,
            width=width,
            num_inference_steps=steps,
            guidance_scale=cfg.get("guidance_scale", 7.5),
            seed=cfg.get("seed", 42),
        )
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return Response(content=buf.getvalue(), media_type="image/png")

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
