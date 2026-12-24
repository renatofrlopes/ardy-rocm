# NOTICE for the ardy-rocm port

This project is a modified version of **ARDY** by NVIDIA Corporation & Affiliates
(https://github.com/nv-tlabs/ardy), licensed under the Apache License, Version 2.0 (see `LICENSE`).
It is an unofficial community port and is not affiliated with or endorsed by NVIDIA or AMD.

## Files modified from upstream

Each carries the line `# Modified for ROCm support by the ardy-rocm project.`

- `ardy/__init__.py`: installs an import stub on PyTorch builds without `torch.distributed`.
- `ardy/viz/core_skin.py`, `ardy/viz/soma_skin.py`: skinning math replaced by `ardy.viz.lbs.linear_blend_skin`.
- `ardy/model/trt.py`: the TensorRT wrappers also accept another engine (ONNX Runtime).
- `ardy/model/load_model.py`: `TEXT_ENCODER_DEVICE` takes precedence when placing the text encoder.
- `ardy/model/llm2vec/llm2vec_wrapper.py`: optional 8-bit / 4-bit text encoder on the GPU (`TEXT_ENCODER_QUANT`).
- `scripts/interactive_demo/embedding_cache.py`: separate cache entries for 8-bit / 4-bit encoders.
- `scripts/interactive_demo/gui/model.py`, `scripts/interactive_demo/loading.py`: acceleration and text-encoder
  choices that fit the machine, half-precision mode, replan buffer sized for ROCm, and full restore of the plain
  model when an acceleration fails.
- `README.md`: a note at the top pointing to `README_ROCM.md` (Markdown, so it has no comment header).
- `pyproject.toml`: `onnx-dml` and `test` extras and pytest configuration.
- `.gitignore`: ignores the ROCm virtual environment and local working files (no comment header).

## Files added

`ardy/_compat.py`, `ardy/backend.py`, `ardy/viz/lbs.py`, `ardy/model/precision.py`, `ardy/model/ort_engine.py`,
`ardy/model/llm2vec/quantize.py`, `scripts/ort_models.py`, `scripts/interactive_demo/accel.py`, `rocm/*`, `tests/*`, `.github/workflows/cpu-tests.yml`,
`.github/ISSUE_TEMPLATE/bug_report.yml`, `README_ROCM.md`, this file, and `docs/superpowers/plans/2026-12-23-ardy-rocm-windows-port.md`.

## Credits

- The ROCm-safe skinning formula in `ardy/viz/lbs.py` follows the workaround published by **JadenChun** in the
  `rocm-wsl-port` branch of https://github.com/JadenChun/kimodo (Apache-2.0).
- Hiding TensorRT and offering other acceleration options on ROCm follows the idea in **yuripourre**'s pull
  request to ARDY (https://github.com/nv-tlabs/ardy/pull/15). No code from it is included.
- Setup, launchers and tests are adapted from kimodo-rocm (https://github.com/renatofrlopes/kimodo-rocm).
