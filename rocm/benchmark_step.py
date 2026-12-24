"""Measure how long one autoregressive generation step takes, against the demo's playback budget.

Usage: python rocm/benchmark_step.py --model core|soma [--fp16 | --onnx fp32|fp16] [--compile]

The text encoder is not loaded: prompts are encoded once and cached, so they are not part of a step.
"""

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

import torch

import ardy.backend as backend
from ardy.model import load_model
from ardy.model.precision import use_half_precision_transformers

DENOISING_STEPS = 10
REPLAN_BUFFER_FRAMES = 1  # DEFAULT_REPLAN_BUFFER_SIZE in scripts/interactive_demo/common.py
WARMUP, MEASURED = 3, 20
WINDOW_SECONDS = 10  # the demo's per-step window limit


def run_step(model, history_frames: int, text_feat: torch.Tensor, text_pad_mask: torch.Tensor):
    history = None
    if history_frames:
        history = torch.zeros(1, history_frames, model.motion_rep.motion_rep_dim, device=model.device)
    return model.autoregressive_step(
        num_frames=history_frames + model.gen_horizon_len,
        num_denoising_steps=DENOISING_STEPS,
        motion_mask=None,
        observed_motion=None,
        cfg_weight=(2.0, 2.0),
        text_feat=text_feat,
        text_pad_mask=text_pad_mask,
        init_history_sequence=history,
    )


def measure(model, history_frames: int, pause: float = 0.0) -> list[float]:
    """Step times in milliseconds. ``pause`` seconds of idling precede each step, as during playback."""
    text_feat = torch.randn(1, 1, model.denoiser.model.llm_shape[-1], device=model.device)
    text_pad_mask = torch.ones(1, 1, dtype=torch.bool, device=model.device)
    times = []
    with torch.no_grad():
        for i in range(WARMUP + MEASURED):
            torch.cuda.synchronize()
            time.sleep(pause)
            start = time.perf_counter()
            run_step(model, history_frames, text_feat, text_pad_mask)
            torch.cuda.synchronize()
            if i >= WARMUP:
                times.append((time.perf_counter() - start) * 1000)
    return times


def use_onnx(model, model_cfg, name: str, fp16: bool) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from export_onnx import resolve_model_dir
    from ort_models import ensure_ort_models

    from ardy.model.ort_engine import use_onnx_runtime

    tokens = int(WINDOW_SECONDS * model.motion_rep.fps) // model.num_frames_per_token
    engines_dir = os.path.join(resolve_model_dir(name, os.environ.get("CHECKPOINTS_DIR")), "engines")
    use_onnx_runtime(model, *ensure_ort_models(model, model_cfg, engines_dir, tokens, fp16))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["core", "soma"], default="core")
    engine = parser.add_mutually_exclusive_group()
    engine.add_argument("--fp16", action="store_true", help="half-precision PyTorch transformers")
    engine.add_argument("--onnx", choices=["fp32", "fp16"], help="ONNX Runtime with DirectML")
    parser.add_argument("--compile", action="store_true", help="use torch.compile (needs triton-windows on Windows)")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("No GPU found. Run through rocm\\ardy_env.ps1 so the right card is selected.")

    print(backend.describe())
    model, model_cfg = load_model(args.model, device="cuda:0", text_encoder=False, return_config=True)
    if args.fp16:
        use_half_precision_transformers(model)
    if args.onnx:
        use_onnx(model, model_cfg, args.model, fp16=args.onnx == "fp16")
    if args.compile:
        model.compile_denoiser()

    fps, patch = model.motion_rep.fps, model.num_frames_per_token
    longest = ((int(WINDOW_SECONDS * fps) - model.gen_horizon_len) // patch) * patch
    budget = (REPLAN_BUFFER_FRAMES + 1) / fps * 1000
    print(f"{args.model}: {fps} fps, horizon {model.gen_horizon_len} frames, budget {budget:.0f} ms per step")
    torch.cuda.reset_peak_memory_stats()
    # Pauses let the card drop to lower clocks, so steps during playback are slower than back-to-back ones.
    for pace, pause in (("back to back", 0.0), ("paced", 0.3)):
        for label, history_frames in (("shortest history", patch), ("longest history", longest)):
            times = sorted(measure(model, history_frames, pause))
            p95 = times[max(0, round(0.95 * len(times)) - 1)]
            print(f"{pace}, {label} ({history_frames} frames): median {statistics.median(times):.0f} ms, p95 {p95:.0f} ms")
    print(f"peak VRAM in PyTorch (excludes ONNX Runtime): {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
