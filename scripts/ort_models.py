# SPDX-License-Identifier: Apache-2.0
# Part of the ardy-rocm project (unofficial ROCm port; not affiliated with NVIDIA or AMD).
"""Export a model's ONNX files for ardy/model/ort_engine.py once, and reuse them afterwards."""

import hashlib
import json
import os
import re
import threading
import time

import export_onnx
import torch

EXPORT_VERSION = 1  # raise this when a change to the export code changes the exported models
_LOCK = threading.Lock()  # the demo loads models on one thread per client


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


def _fingerprint(model, model_cfg) -> str:
    """Identifies the exported content, so that files from other weights are never reused. Takes about a second."""
    digest = hashlib.sha256(json.dumps([EXPORT_VERSION, model_cfg], sort_keys=True, default=str).encode())
    for part in (model.denoiser, model.autoencoder):
        for name, tensor in [*part.named_parameters(), *part.named_buffers()]:
            if tensor.dtype in (torch.float16, torch.bfloat16):
                raise ValueError(f"ONNX export needs the full-precision model, but {name} is {tensor.dtype}")
            digest.update(f"{name} {tuple(tensor.shape)} {tensor.dtype}".encode())
            digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()[:12]


def _remove_superseded(engines_dir: str, key: str) -> None:
    """Delete this module's files for other weights, and temporary files of runs that were killed."""
    for entry in os.scandir(engines_dir):
        if not re.fullmatch(r"ort_(denoiser|decoder)_.+\.(onnx|tmp)", entry.name):
            continue
        abandoned = entry.name.endswith(".tmp") and time.time() - entry.stat().st_mtime > 3600
        if abandoned or (entry.name.endswith(".onnx") and key not in entry.name):
            try:
                os.remove(entry.path)
            except OSError as error:  # in use by another process
                print(f"Could not remove the outdated {entry.name}: {error}")


def ensure_ort_models(
    model, model_cfg, engines_dir: str, num_tokens: int, fp16: bool = False
) -> tuple[dict[int, str], str]:
    """({window size in tokens: denoiser path}, decoder path), for windows of up to ``num_tokens`` tokens.

    The smaller denoiser fits one token of history plus the horizon: playback without waypoints.
    ``model`` must be the plain full-precision PyTorch model. ``fp16`` only affects the denoiser, and exists for
    rocm/benchmark_step.py: see README_ROCM.md for why the demo uses fp32.
    """
    with _LOCK:
        return _ensure(model, model_cfg, engines_dir, num_tokens, fp16)


def _ensure(model, model_cfg, engines_dir, num_tokens, fp16):
    key = _fingerprint(model, model_cfg)
    os.makedirs(engines_dir, exist_ok=True)
    _remove_superseded(engines_dir, key)
    short = min(model.gen_horizon_len // model.num_frames_per_token + 1, num_tokens)
    denoisers = {}
    for size in {short, num_tokens}:
        path = os.path.join(engines_dir, f"ort_denoiser_{size}_{key}.onnx")
        _create(path, lambda p: export_onnx.export_denoiser_onnx(model.denoiser, model_cfg, p, num_tokens=size))
        if fp16:
            full, path = path, os.path.join(engines_dir, f"ort_denoiser_{size}_{key}_fp16.onnx")
            _create(path, lambda p: _to_fp16(full, p))
        denoisers[size] = path
    decoder = os.path.join(engines_dir, f"ort_decoder_{num_tokens}_{key}.onnx")
    _create(decoder, lambda p: export_onnx.export_decoder_onnx(model.autoencoder, p, num_tokens=num_tokens))
    return denoisers, decoder
