# SPDX-License-Identifier: Apache-2.0
# Part of the ardy-rocm project (unofficial ROCm port; not affiliated with NVIDIA or AMD).
"""Export a model's ONNX files for ardy/model/ort_engine.py once, and reuse them afterwards."""

import os

import export_onnx


def _to_fp16(source: str, target: str) -> None:
    """Convert the transformer stacks to fp16, like ardy/model/precision.py; everything else stays fp32."""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    graph = onnx.load(source)
    keep = [node.name for node in graph.graph.node if "seqTransEncoder" not in node.name]
    onnx.save(convert_float_to_float16(graph, keep_io_types=True, node_block_list=keep), target)


def _create(path: str, write) -> None:
    """Call ``write(temporary_path)`` unless ``path`` exists, so an interrupted run leaves nothing half-written."""
    if os.path.exists(path):
        return
    temporary = f"{path}.{os.getpid()}.tmp"
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def ensure_ort_models(
    model, model_cfg, engines_dir: str, num_tokens: int, fp16: bool = False
) -> tuple[dict[int, str], str]:
    """({window size in tokens: denoiser path}, decoder path), for windows of up to ``num_tokens`` tokens.

    The smaller denoiser fits one token of history plus the horizon: playback without waypoints.
    ``model`` must be the plain PyTorch model. ``fp16`` only affects the denoiser, and exists for
    rocm/benchmark_step.py: see README_ROCM.md for why the demo uses fp32.
    """
    os.makedirs(engines_dir, exist_ok=True)
    short = min(model.gen_horizon_len // model.num_frames_per_token + 1, num_tokens)
    denoisers = {}
    for size in {short, num_tokens}:
        path = os.path.join(engines_dir, f"ort_denoiser_{size}.onnx")
        _create(path, lambda p: export_onnx.export_denoiser_onnx(model.denoiser, model_cfg, p, num_tokens=size))
        if fp16:
            full, path = path, os.path.join(engines_dir, f"ort_denoiser_{size}_fp16.onnx")
            _create(path, lambda p: _to_fp16(full, p))
        denoisers[size] = path
    decoder = os.path.join(engines_dir, f"ort_decoder_{num_tokens}.onnx")
    _create(decoder, lambda p: export_onnx.export_decoder_onnx(model.autoencoder, p, num_tokens=num_tokens))
    return denoisers, decoder
