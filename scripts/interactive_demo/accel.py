# SPDX-License-Identifier: Apache-2.0
# Part of the ardy-rocm project (unofficial ROCm port; not affiliated with NVIDIA or AMD).
"""Which acceleration and text-encoder choices the demo offers on this machine.

Kept free of demo imports so it can be unit-tested standalone.
"""

import importlib.util
import math
from contextlib import contextmanager

import torch

HALF_PRECISION = "Half precision (fp16)"
ONNX_RUNTIME = "ONNX Runtime"


def has_triton() -> bool:
    """torch.compile needs Triton, which PyTorch's Windows wheels do not include."""
    return importlib.util.find_spec("triton") is not None


def acceleration_options(rocm: bool, triton: bool, onnx: bool = False) -> list[str]:
    """Entries of the Acceleration dropdown. TensorRT only runs on NVIDIA GPUs."""
    if not rocm:
        return ["None", "ONNX-TRT (fp16)", "ONNX-TRT (fp32)", "torch.compile"]
    return ["None", HALF_PRECISION] + ([ONNX_RUNTIME] if onnx else []) + (["torch.compile"] if triton else [])


def initial_acceleration(compile_model: bool, rocm: bool) -> str:
    if not compile_model:
        return "None"
    return HALF_PRECISION if rocm else "ONNX-TRT (fp16)"


def text_encoder_choices(encoder, has_gpu: bool) -> tuple[list[str], str]:
    """Entries and initial value of the Text Encoder dropdown, for the demo's CachedTextEncoder."""
    quant = getattr(encoder, "quant", None)
    if quant:  # fixed at startup: quantized layers can neither move nor change precision
        return [f"cuda / {quant}"], f"cuda / {quant}"
    options = ["cuda / bfloat16", "cuda / float32", "cpu / bfloat16", "cpu / float32"]
    device = torch.device(getattr(encoder, "_device", None) or ("cuda" if has_gpu else "cpu")).type
    precision = "float32" if getattr(encoder, "_dtype", None) == torch.float32 else "bfloat16"
    return options, f"{device} / {precision}"


@contextmanager
def restore_on_failure(model):
    """Put the plain denoiser and autoencoder back if accelerating ``model`` raises, then re-raise."""
    denoiser, autoencoder = model.denoiser, model.autoencoder
    try:
        yield
    except Exception:
        model.denoiser = denoiser
        model.set_autoencoder(autoencoder)
        raise


# One generation step, with margin. Slowest p95 on an RX 9070: 193 ms in half precision, 178 ms on ONNX
# Runtime, 660 ms in full.
FAST_BUDGET_SECONDS = 0.2
SLOW_BUDGET_SECONDS = 0.7
UPSTREAM_TRIGGER_FRAMES = 4  # DEFAULT_REPLAN_TRIGGER_THRESH


def replan_frames(fps: float, rocm: bool, fast: bool) -> tuple[int, int] | None:
    """(replan buffer, replan trigger threshold) for a model, or None to keep the demo's defaults.

    ``fast``: running in half precision or on ONNX Runtime.
    """
    if not rocm:
        return None
    budget = FAST_BUDGET_SECONDS if fast else SLOW_BUDGET_SECONDS
    buffer = math.ceil(budget * fps - 1e-6) - 1
    return buffer, max(buffer, UPSTREAM_TRIGGER_FRAMES)
