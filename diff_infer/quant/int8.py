"""INT quantization helpers for Diffusers UNet / text encoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn


@dataclass
class QuantConfig:
    mode: str = "none"  # none | int8_dynamic | int8_weight_only

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "QuantConfig":
        d = d or {}
        return cls(mode=str(d.get("mode", "none")).lower())


class Int8WeightOnlyLinear(nn.Module):
    """Linear layer with per-channel INT8 packed weights; FP activations."""

    def __init__(self, proto: nn.Linear):
        super().__init__()
        assert proto.weight is not None
        w = proto.weight.detach().float()
        scale = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0
        q = torch.round(w / scale.unsqueeze(1)).clamp(-128, 127).to(torch.int8)
        self.register_buffer("weight_int8", q)
        self.register_buffer("scale", scale)
        self.bias = None
        if proto.bias is not None:
            self.bias = nn.Parameter(proto.bias.detach().clone())
        self.in_features = proto.in_features
        self.out_features = proto.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_int8.float() * self.scale.unsqueeze(1)
        w = w.to(dtype=x.dtype, device=x.device)
        bias = None if self.bias is None else self.bias.to(dtype=x.dtype, device=x.device)
        return nn.functional.linear(x, w, bias)


def _replace_linears_with_int8(module: nn.Module) -> int:
    converted = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, Int8WeightOnlyLinear(child))
            converted += 1
        else:
            converted += _replace_linears_with_int8(child)
    return converted


def _quantize_dynamic_linear(module: nn.Module) -> nn.Module:
    return torch.ao.quantization.quantize_dynamic(
        module,
        {nn.Linear},
        dtype=torch.qint8,
    )


def apply_quantization(pipe: Any, cfg: QuantConfig) -> Dict[str, Any]:
    """
    Apply INT quantization to the Stable Diffusion UNet.

    Modes
    -----
    none:
        Keep loaded floating dtype (fp16/bf16/fp32).
    int8_dynamic:
        ``torch.ao.quantization.quantize_dynamic`` on UNet ``Linear`` layers.
        Most reliable on CPU; useful to demonstrate an INT8 compute path.
    int8_weight_only:
        Replace UNet ``Linear`` with per-channel INT8 weight packing.
        Activations remain in floating point (WOQ-style).
    """
    info: Dict[str, Any] = {"mode": cfg.mode}

    if cfg.mode in {"none", "", "fp16", "float16"}:
        info["applied"] = False
        return info

    if not hasattr(pipe, "unet"):
        raise RuntimeError("Pipeline has no `.unet`; this toolkit targets Stable Diffusion.")

    if cfg.mode == "int8_dynamic":
        device = next(pipe.unet.parameters()).device
        pipe.unet = pipe.unet.to("cpu")
        pipe.unet = _quantize_dynamic_linear(pipe.unet)
        info["applied"] = True
        info["target"] = "unet.Linear"
        info["note"] = f"Dynamic INT8 (torch.ao). UNet quantized from device={device}."
        return info

    if cfg.mode == "int8_weight_only":
        n = _replace_linears_with_int8(pipe.unet)
        info["applied"] = True
        info["target"] = "unet.Linear"
        info["layers_converted"] = n
        info["note"] = "Per-channel INT8 weight-only; activations stay floating-point."
        return info

    raise ValueError(f"Unknown quant mode '{cfg.mode}'. Use none|int8_dynamic|int8_weight_only")


def list_linear_param_bytes(module: nn.Module) -> Dict[str, int]:
    weight_bytes = 0
    n = 0
    for m in module.modules():
        if isinstance(m, nn.Linear) and m.weight is not None:
            weight_bytes += m.weight.numel() * m.weight.element_size()
            n += 1
        if isinstance(m, Int8WeightOnlyLinear):
            weight_bytes += m.weight_int8.numel() * m.weight_int8.element_size()
            n += 1
    return {"linear_modules": n, "weight_bytes": weight_bytes}
