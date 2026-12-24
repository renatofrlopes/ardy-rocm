# Ardy ROCm (Windows, RX 9070) Port Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run ARDY (`scripts/generate.py`, `scripts/visualize.py` and the real-time `scripts/run_demo.py`) natively on Windows 11 with an AMD Radeon RX 9070, with GPU results that match CPU results and uninterrupted demo playback.

**Architecture:** AMD's ROCm PyTorch answers to the `torch.cuda` API, so `"cuda"` code paths stay. The port is (a) a pinned Windows ROCm environment, (b) an import stub for `torch.distributed.nn`, (c) ROCm-safe skinning, (d) a text encoder that fits 16 GB, (e) acceleration options that exclude TensorRT, and (f) launchers. Most of (a), (c), (d), (f) is adapted from `kimodo-rocm`, which already works on this card.

**Tech Stack:** Python 3.12 x64, ROCm 7.2.1, torch 2.9.1+rocm7.2.1, transformers 5.8.1, bitsandbytes 0.51.0, pytest, PowerShell 5.1, CMake + MSVC.

**Spec:** None separate; "Context" and "Approaches" below are the design.

## Context (measured 2026-12-23)

Upstream base: `e706e27` (0 commits behind `nv-tlabs/ardy`).

Probes on the RX 9070, run with Kimodo's ROCm venv against upstream Ardy code (random poses, max absolute error against CPU):

| Check | Result |
|---|---|
| Core skin LBS, 1 frame / 60 frames | 4.8e-07 OK / **4.8 wrong** |
| SOMA skin LBS, 1 frame / 60 frames | **3.5 wrong** / **5.8 wrong** |
| Same with multiply-and-sum instead of `@` | <= 4.8e-07 in all four |
| `batch_rigid_transform`, all 4 skeletons, 300 frames | OK (run in float64; Task 3 repeats it in float32) |
| Scaled dot-product attention at Ardy sizes | OK (<= 1.7e-06) |
| `from torch.distributed import nn` | **ImportError** (distributed is compiled out); an empty stub module fixes it |
| `torch.compile` | **TritonMissing** |

Not yet tested: loading an Ardy checkpoint, the full denoiser, step time.

**Main risk, real-time speed:** the demo's default replan buffer is 1 frame, so a full 10-step generation has to finish in 2 frames: about 67 ms for SOMA (30 fps) and 100 ms for Core (20 fps). NVIDIA reaches its speed with TensorRT, which AMD cards cannot use. For scale, Kimodo on this card takes about 16 s for 100 steps of a 5 s clip (a different model, so only a hint). Offline generation does not depend on this. A larger buffer keeps playback smooth at the cost of slower reaction to new prompts.

Differences from Kimodo that matter:

- `vector-quantize-pytorch` 1.25.x imports `torch.distributed.nn` in `lookup_free_quantization.py:15`, so `import ardy.model` fails.
- `load_text_encoder()` (`ardy/model/load_model.py`) ends with `text_encoder.to(device, dtype)`, which overrides `TEXT_ENCODER_DEVICE=cpu` and moves the ~14 GB encoder onto the GPU.
- The demo's embedding cache is keyed on prompt text only, so 8-bit and full-precision embeddings would be mixed.
- The `[all]` extra installs `tensorrt-cu12`; the demo defaults to `ONNX-TRT (fp16)`.
- The MotionCorrection extension is built by the root `setup.py` (skip variable: `ARDY_SKIP_MOTION_CORRECTION`).
- `scripts/interactive_demo/generation.py` prints `∞`, which a cp1252 console cannot encode.

Prior art, none usable as is; all 17 commits behind (no SOMA models) and none fixes skinning:

- `yuripourre/ardy-ROCm` (Apache-2.0, upstream PR 15): bash launcher; hides TensorRT on ROCm. Reuse the idea of `accel.py`, with credit.
- `diekf/ardy`: Windows + gfx110X nightly wheels, hard-coded paths, manual edit of site-packages, different text encoder.
- `ebowwa/ardy` `bc250/split-setup`: CPU / Vulkan experiments for a BC-250 board.

## Approaches

1. **Adapt `kimodo-rocm` onto current upstream (chosen).** Proven on this exact card, small diff, easy upstream merges.
2. Continue from `yuripourre/ardy-ROCm`. Rejected: carries thousands of unrelated lines and lacks 17 upstream commits.
3. ONNX Runtime as the TensorRT replacement. Not the starting point, but planned as optional Task 7, run only if Task 6's gate calls for it. PyTorch stays the default path. TensorRT itself is closed source and NVIDIA-only, so it cannot be ported. MIGraphX is excluded: its Python package is Linux-only and it is deprecated in Windows ML 2.x.

## Global Constraints

- Python **3.12 x64**; venv at `.venv-rocm` (git-ignored). Never modify `kimodo-rocm` or its venv.
- Torch comes only from AMD's index as pinned in `rocm/requirements-rocm.txt`. Install `.[demo,test]`, never `[all]` or `[trt]`.
- Keep `transformers==5.8.1`. Keep `"cuda"` device strings; no `"hip"` device.
- Behavior on NVIDIA and CPU must not change.
- Each modified upstream source file gets the header line `# Modified for ROCm support by the ardy-rocm project.`; `NOTICE-ROCm.md` lists them and credits JadenChun (skinning) and yuripourre (acceleration options).
- Docs state the project is unofficial and not affiliated with NVIDIA or AMD.
- Test markers: `gpu`, `slow`.

## Review Focus

1. **Stale `HIP_VISIBLE_DEVICES`** (for example a machine-wide `1`, which hides the only ROCm GPU): launchers must still select the RX 9070. Task 1.
2. **Out of memory because the loader moves a CPU encoder to the GPU:** `TEXT_ENCODER_DEVICE` must win. Task 4.
3. **Embeddings from one precision served to another** after switching encoder settings: separate cache keys. Task 4.
4. **Moving an 8-bit encoder from the demo's Text Encoder dropdown:** must be refused with a clear message, leaving the encoder working. Task 4.
5. **Failed `torch.compile` or ONNX engine:** the demo must keep generating with the plain model. Tasks 5 and 7.
6. **DirectML running on the Ryzen's integrated GPU** (it uses its own adapter order and ignores `HIP_VISIBLE_DEVICES`): the RX 9070 must be used. Task 7.

## File Structure

| File | Responsibility |
|---|---|
| `rocm/requirements-rocm.txt`, `rocm/setup_venv.ps1`, `rocm/cmake_generator.ps1` | Environment |
| `rocm/ardy_env.ps1`, `rocm/start_demo.ps1`, `rocm/generate.ps1`, `rocm/visualize.ps1` | Launchers |
| `ardy/backend.py` | Backend and GPU detection |
| `ardy/_compat.py` | `torch.distributed.nn` stub |
| `ardy/viz/lbs.py` | ROCm-safe skinning |
| `ardy/model/llm2vec/quantize.py` | 8-bit / 4-bit encoder |
| `scripts/interactive_demo/accel.py` | Acceleration choices |
| `rocm/benchmark_step.py` | Step-time measurement |
| `ardy/model/ort_engine.py` | ONNX Runtime engine (optional Task 7) |
| `tests/*` | One file per unit above |

---

### Task 1: Environment, backend detection and import stub

**Files:**
- Create: `rocm/requirements-rocm.txt`, `rocm/setup_venv.ps1`, `rocm/cmake_generator.ps1`, `rocm/ardy_env.ps1`, `ardy/backend.py`, `ardy/_compat.py`, `tests/conftest.py`, `tests/launch_probe.py`, `tests/test_backend.py`, `tests/test_compat.py`, `tests/test_launch_env.py`
- Modify: `ardy/__init__.py`, `pyproject.toml`, `.gitignore`

**Interfaces:**
- Produces: `ardy.backend` with the same functions as `kimodo.backend`: `is_rocm() -> bool`, `gpu_arch(index=0) -> str | None`, `pick_discrete_device_index(names, integrated=None) -> int`, `discrete_device_index() -> int | None`, `describe(index=0) -> str`. Omit `is_fatal_gpu_error` (Ardy has no health check).
- Produces: `ardy._compat.ensure_distributed_nn() -> bool` (True when it installed the stub).
- Produces: `rocm/ardy_env.ps1` setting `HIP_VISIBLE_DEVICES`, `TEXT_ENCODER_DEVICE`, `TEXT_ENCODER_QUANT`, `PYTORCH_ALLOC_CONF`, `PYTHONUTF8=1`, `ARDY_BACKEND_DESCRIPTION`, and `Invoke-ArdyScript([string]$Script, [string[]]$Arguments)`. Overrides: `ARDY_HIP_DEVICE`, `ARDY_VENV`.

- [ ] **Step 1: Copy and adapt from `kimodo-rocm`:** `rocm/requirements-rocm.txt` and `rocm/cmake_generator.ps1` unchanged; `kimodo/backend.py`, `rocm/kimodo_env.ps1`, `rocm/setup_venv.ps1`, `tests/conftest.py`, `tests/launch_probe.py`, `tests/test_backend.py`, `tests/test_launch_env.py` with `kimodo`/`KIMODO` renamed to `ardy`/`ARDY`. Leave `test_launcher_fails_when_executable_missing` out; Task 8 adds its replacement.
- [ ] **Step 2: Adapt `setup_venv.ps1`:** set `CMAKE_GENERATOR` from `Get-VsGenerator`, then one `pip install -e "$Root[demo,test]"` (builds MotionCorrection too; there is no separate MotionCorrection install). Keep the viser client pre-build, the "torch is still ROCm" guard and `import motion_correction`.
- [ ] **Step 3: Add to `pyproject.toml`:** extra `test = ["pytest>=8"]` and the `[tool.pytest.ini_options]` block from Kimodo. Add `.venv-rocm/` to `.gitignore`.
- [ ] **Step 4: Write `tests/test_compat.py`:**

```python
def test_vector_quantize_imports():
    import ardy  # installs the stub when needed
    from vector_quantize_pytorch import FSQ
    assert FSQ(levels=[8, 8]) is not None

def test_stub_only_without_distributed():
    import torch.distributed as dist
    from ardy._compat import ensure_distributed_nn
    if dist.is_available():
        assert ensure_distributed_nn() is False
```

  Add to `test_launch_env.py`: `test_utf8_enabled` asserting `PYTHONUTF8` is `1`.
- [ ] **Step 5: Run setup:** `powershell -ExecutionPolicy Bypass -File rocm\setup_venv.ps1`. Expected last line contains `RX 9070` and `gfx1201`. Needs about 8 GB on E:.
- [ ] **Step 6: Run `.venv-rocm\Scripts\python -m pytest tests/test_compat.py -v`.** Expected: `test_vector_quantize_imports` FAILS with `ImportError`.
- [ ] **Step 7: Implement `ensure_distributed_nn()`:** when `torch.distributed.is_available()` is False, register an empty `types.ModuleType("torch.distributed.nn")` in `sys.modules` and as `torch.distributed.nn`. Call it from `ardy/__init__.py`. FSQ inference never calls into it.
- [ ] **Step 8: Run `pytest tests/test_backend.py tests/test_compat.py tests/test_launch_env.py -v`.** Expected: PASS, including the stale `HIP_VISIBLE_DEVICES=1` case.
- [ ] **Step 9: Commit** `rocm: Windows environment, backend detection and import stub`

### Task 2: ROCm-safe skinning

**Files:**
- Create: `ardy/viz/lbs.py`, `tests/test_lbs_parity.py`
- Modify: `ardy/viz/core_skin.py` (`CoreSkin.lbs`), `ardy/viz/soma_skin.py` (`SOMASkin.lbs`)

**Interfaces:**
- Produces: `linear_blend_skin(affine_mat, bind_vertices, lbs_indices, lbs_weights) -> Tensor`, identical to `kimodo/viz/lbs.py`.

- [ ] **Step 1: Copy `tests/test_lbs_parity.py` from Kimodo**, renamed, and add a test on the shipped skins:

```python
@pytest.mark.gpu
@pytest.mark.parametrize("skel_cls, skin_cls", [(CoreSkeleton27, CoreSkin), (SOMASkeleton77, SOMASkin)])
@pytest.mark.parametrize("frames", [1, 60])
def test_real_skin_gpu_matches_cpu(gpu_device, skel_cls, skin_cls, frames):
    cpu, gpu = skin_cls(skel_cls()), skin_cls(skel_cls().to(gpu_device))
    torch.manual_seed(0)
    pose = torch.eye(4).repeat(frames, cpu.bind_rig_transform.shape[0], 1, 1)
    pose[..., :3, :] = torch.randn_like(pose[..., :3, :])
    torch.testing.assert_close(gpu.lbs(pose.to(gpu_device)).cpu(), cpu.lbs(pose), atol=1e-4, rtol=1e-4)
```

- [ ] **Step 2: Run it.** Expected: import error for `ardy.viz.lbs`; after adding only that file, `test_real_skin_gpu_matches_cpu` FAILS for Core at 60 frames and SOMA at 1 and 60.
- [ ] **Step 3: Replace the `vs`/`ws`/`resv` lines in both `lbs` methods** with `linear_blend_skin(affine_mat, bind_vertices, self.lbs_indices, lbs_weights)`. Keep the signatures and unsqueeze loop.
- [ ] **Step 4: Run it.** Expected: PASS; the upstream-formula test is XFAIL.
- [ ] **Step 5: Commit** `viz: ROCm-safe linear blend skinning for Core and SOMA`

### Task 3: Kinematics and model parity

**Files:**
- Create: `tests/test_fk_parity.py`, `tests/test_model_parity.py`

**Interfaces:**
- Consumes: `load_model(name, device=..., text_encoder=False)`, `Ardy.autoregressive_step(...)`, `model.motion_rep.inverse(...)`.

- [ ] **Step 1: `test_fk_parity.py`:** parametrize over the Core27, G1 34, SOMA30 and SOMA77 skeletons; 300 frames, float32 rotations and joints; `batch_rigid_transform` CPU against GPU at `atol=rtol=1e-4`.
- [ ] **Step 2: `test_model_parity.py`** (`gpu`, `slow`), for `core` and `soma`. Downloads about 0.7 GB per model; skip only when the CPU load fails to download.
  - `test_denoiser_single_step`: one `denoising_step` on seeded CPU-made inputs, `atol=rtol=2e-3`, output finite. Take argument names and shapes from `Ardy.warmup()` and `Ardy.denoising_step()`.
  - `test_tokenizer_decode`: decode the same seeded latent tokens on both devices, same tolerance.
  - `test_generated_step_parity`: patch `torch.randn` to draw on the CPU and move to the requested device, run one `autoregressive_step` with random `text_feat` of shape `(1, 1, 4096)`, then `inverse`. Assert mean `posed_joints` difference < 0.01 m.
- [ ] **Step 3: Run both files.** Expected: PASS. If one fails, use forward hooks to find the first diverging module, add a unit test for that op, and replace the broadcasted matmul as in Task 2. Do not loosen tolerances to pass.
- [ ] **Step 4: Commit** `tests: kinematics and model CPU/GPU parity`

### Task 4: Text encoder that fits a 16 GB card

**Files:**
- Create: `ardy/model/llm2vec/quantize.py`, `tests/test_text_encoder_quant.py`, `tests/test_text_encoder_placement.py`
- Modify: `ardy/model/llm2vec/llm2vec_wrapper.py`, `ardy/model/load_model.py` (`load_text_encoder`), `scripts/interactive_demo/embedding_cache.py`, `scripts/interactive_demo/gui/model.py`

**Interfaces:**
- Produces: `parse_quant(value) -> "8bit" | "4bit" | None` and `quantize_linears(module, mode, device, compute_dtype) -> int`, copied from Kimodo.
- Produces: `LLM2VecEncoder.quant: str | None`. With `quant` set, `.to()` ignores `dtype`, accepts the current device, and raises `ValueError` mentioning `TEXT_ENCODER_QUANT` for any other device.
- Produces: `EmbeddingCache(cache_dir, max_mem_entries, namespace: str = "")`; an empty namespace gives upstream's exact key, otherwise the key is `sha256(f"{namespace}\0{text}")`.

- [ ] **Step 1: Copy `tests/test_text_encoder_quant.py`** from Kimodo, renamed.
- [ ] **Step 2: Write `tests/test_text_encoder_placement.py`** using a fake encoder that records `.to()` calls:
  - `test_env_device_wins`: `TEXT_ENCODER_DEVICE=cpu`, `load_text_encoder(mode="local", device="cuda")` ends with `.to(device="cpu", ...)`.
  - `test_without_env_device_is_unchanged`: ends with `device="cuda"`.
  - `test_quantized_to_same_device_is_noop` and `test_quantized_to_cpu_is_refused`.
  - `test_cache_key_unchanged_without_namespace` and `test_cache_key_differs_by_namespace`.
- [ ] **Step 3: Run.** Expected: FAIL.
- [ ] **Step 4: Implement.** In the wrapper, apply Kimodo's diff (check settings before loading, merge the LoRA, quantize). In `load_text_encoder`, resolve the device as `TEXT_ENCODER_DEVICE`, then the argument, then automatic. `CachedTextEncoder` passes the wrapped encoder's `quant` as the namespace. The remote-service encoder has no `quant`, so its cache stays shared as upstream.
- [ ] **Step 5: Demo dropdown:** its initial value reflects the encoder's real device; when `encoder.quant` is set, show the single option `cuda / 8bit` (or `cuda / 4bit`).
- [ ] **Step 6: Run all encoder tests, including `slow`.** Expected: PASS, 8-bit against bf16 cosine > 0.99. Llama-3 and both LLM2Vec adapters are already in the Hugging Face cache. The bf16 reference needs about 16 GB of free RAM: close other large programs first, and run nothing else beside it.
- [ ] **Step 7: Commit** `text encoder: honor TEXT_ENCODER_DEVICE, add 8-bit and 4-bit GPU modes`

### Task 5: Acceleration options

**Files:**
- Create: `scripts/interactive_demo/accel.py`, `tests/test_accel.py`
- Modify: `scripts/interactive_demo/gui/model.py`, `scripts/interactive_demo/loading.py`

**Interfaces:**
- Produces: `acceleration_options(rocm: bool, triton: bool) -> list[str]` and `initial_acceleration(compile_model: bool, rocm: bool) -> str`.

- [ ] **Step 1: Write the tests:**

```python
UPSTREAM = ["None", "ONNX-TRT (fp16)", "ONNX-TRT (fp32)", "torch.compile"]

def test_options():
    assert acceleration_options(rocm=False, triton=False) == UPSTREAM
    assert acceleration_options(rocm=True, triton=False) == ["None"]
    assert acceleration_options(rocm=True, triton=True) == ["None", "torch.compile"]

def test_initial():
    assert initial_acceleration(True, rocm=False) == "ONNX-TRT (fp16)"
    assert initial_acceleration(True, rocm=True) == "None"
    assert initial_acceleration(False, rocm=False) == "None"
```

  Plus `test_failed_compile_restores_denoiser`: with `compile_denoiser` replaced by a function that swaps the denoiser and raises, the loaded model keeps its original denoiser. Extract the acceleration block of `ModelLoadingMixin.load_model` into a function only if the test cannot reach it otherwise.
- [ ] **Step 2: Run (FAIL), implement, run (PASS).**
- [ ] **Step 3: Commit** `demo: hide TensorRT on ROCm`

### Task 6: Real-time speed

**Files:**
- Create: `rocm/benchmark_step.py`
- Modify (only if the target is missed): `scripts/interactive_demo/common.py`

**Interfaces:**
- Produces: `python rocm/benchmark_step.py --model core|soma [--compile]`, printing median and p95 step time in ms, peak VRAM, and the playback budget.

- [ ] **Step 1: Write the benchmark:** random `text_feat`, 3 warm-up steps, 20 measured steps, shortest and longest history, and `torch.cuda.synchronize()` around each timing. It should finish in about a minute.
- [ ] **Step 2: Run for `core` and `soma`.** Target: p95 below `(DEFAULT_REPLAN_BUFFER_SIZE + 1) / fps` (67 ms SOMA, 100 ms Core), the README's own rule. Minimum acceptable: p95 below half the generation horizon (1 s for both), which still allows continuous playback with a larger buffer.
- [ ] **Step 3: Apply the gate to the measured p95** (slower of Core and SOMA):
  - At or below target: done; skip Task 7.
  - Up to 250 ms: on ROCm only, set the smallest replan buffer that covers p95 and document the added reaction delay; skip Task 7.
  - Above 250 ms: try `triton-windows` with `torch.compile`. Keep it only if it is at least 20% faster and passes Task 3's parity tests, then apply this gate again. If still above 250 ms, do Task 7.
- [ ] **Step 4: Record the numbers and the gate's outcome in this plan,** under this step.

  **Outcome (2026-12-24, RX 9070):** full precision p95 was 530 ms (Core) and 660 ms (SOMA). Profiling showed fp32 linear layers taking up to 8 times as long as fp16 on gfx1201. Running the two transformer stacks in fp16 (`ardy/model/precision.py`, not in the original plan) gives a worst p95 of 141 ms (Core) and 148 ms (SOMA), with joints about 3 mm from full precision on average. Gate: under 250 ms, so the replan buffer was raised and Triton and Task 7 (ONNX) were skipped.
- [ ] **Step 5: Commit** `rocm: step-time benchmark`

### Task 7 (optional): ONNX Runtime acceleration

**Run only if Task 6's gate says so.** Skipped at first (see Task 6), then built on request.

**Outcome (2026-12-24, RX 9070):** in fp32, over four runs per model without Unreal running, 22 to 28% (Core) and 12 to 26% (SOMA) less time per step than PyTorch fp16 in normal playback; in the longest window, 6 to 10% less on Core and between 8% less and 14% more on SOMA. Joints are within 0.1 mm of full precision on average. Only Core in normal playback clears Step 9's 20% limit every time, so it is offered in the demo when installed but is not the default. In fp16 it is slower than fp32 in normal playback and unreliable, so it is only available in the benchmark. A second, smaller denoiser engine (Step 7) was needed; Step 8 was not.

Upstream already does the hard parts. `scripts/export_onnx.py` exports the denoiser (guidance included) and decoder to ONNX, and `TRTCFGDenoiser`, `TRTDecoder` and `TRTAutoencoder` in `ardy/model/trt.py` pad every input to one fixed size and slice the result back. They use the engine only through `infer(...)` and `output_names`, so a different engine can sit underneath.

**Files:**
- Create: `ardy/model/ort_engine.py`, `tests/test_ort_engine.py`
- Modify: `ardy/model/trt.py`, `scripts/interactive_demo/accel.py`, `scripts/interactive_demo/loading.py`, `rocm/benchmark_step.py`, `pyproject.toml`, `tests/test_accel.py`

**Interfaces:**
- Produces: `OrtEngine(onnx_path: str, provider: str = "DmlExecutionProvider")` with `output_names: list[str]` (graph order), `active_provider: str`, and `infer(output_shapes=None, **inputs) -> dict[str, Tensor]`, returning tensors on the inputs' device. Raises `RuntimeError` if ONNX Runtime falls back to the CPU provider.
- Changes: `TRTCFGDenoiser` and `TRTDecoder` accept an engine object as well as a path; a path still builds `TRTEngine`, so NVIDIA behavior is unchanged.
- Changes: `acceleration_options(rocm, triton, onnx=False)` appends `"ONNX Runtime"` on ROCm when `onnx` is True; `initial_acceleration(compile_model, rocm, onnx=False)` returns it in that case.
- Changes: `benchmark_step.py` gains `--onnx`.

- [ ] **Step 1: Add the extra** `onnx-dml = ["onnxruntime-directml==1.24.4"]` and install it in `.venv-rocm`. Never install it next to another `onnxruntime*` package: they share one module name. Afterwards check that `torch.version.hip` is still set.
- [ ] **Step 2: Write `tests/test_ort_engine.py`:**
  - `test_infer_matches_torch`: export a tiny two-output module, run it with `CPUExecutionProvider`; outputs match PyTorch at `1e-5` and keep graph order.
  - `test_missing_provider_raises`: an unavailable provider raises `RuntimeError`.
  - `test_wrappers_accept_engine_object`: a fake engine passed to `TRTDecoder` receives padded inputs, and the outputs are sliced to the real frame count.
  - `test_real_engines_match_pytorch` (`gpu`, `slow`, `core` and `soma`): export at the full 10 s window (`max_tok = (10 * fps) // 4`). Denoiser and decoder maximum difference < 0.01. Snap decoder latents with `autoencoder.requantize` first, as `verify_decoder` does. Then Task 3's `test_generated_step_parity` limit: mean joint difference < 0.01 m.

  Extend `test_accel.py` for the `onnx` argument, and add `test_failed_onnx_restores_model`: when the decoder engine fails to load, both the original denoiser and the original autoencoder remain in place.
- [ ] **Step 3: Run.** Expected: FAIL.
- [ ] **Step 4: Implement `OrtEngine`.** For DirectML use provider options `{"performance_preference": "high_performance", "device_filter": "gpu"}`, `enable_mem_pattern = False` and sequential execution. Pass data through NumPy: inputs are small and this avoids sharing memory between HIP and DirectX.
- [ ] **Step 5: Wire up `loading.py`.** Cache files as `engines/ort_{denoiser,decoder}_{max_tok}.onnx` beside the checkpoint. Create both engines before replacing anything on the model.
- [ ] **Step 6: Run all tests in this task.** Expected: PASS. In Task Manager, confirm that load appears on the RX 9070 and not on the integrated GPU.
- [ ] **Step 7: Measure** with `benchmark_step.py --onnx` for both models. Every call pays for the full 10 s window. If that is the bottleneck, also export a smaller size (history + horizon, no future constraints) and use the smallest engine that fits.
- [ ] **Step 8: If p95 is still above 250 ms,** test AMD's `AMDGPUExecutionProvider` through Windows ML in a separate throwaway venv (`onnxruntime-windowsml`), using the exported files. Its Python setup is unconfirmed, so limit this to checking that it loads, matches the parity limits and is faster. Adopt it only if all three hold.
- [ ] **Step 9: Decide.** Keep ONNX only if it is at least 20% faster than the best PyTorch result; otherwise remove it from the demo's options. Then set the smallest replan buffer that covers the best p95. Fewer denoising steps may be documented as a user option, not a default. If the best p95 is above 1 s, stop and report the numbers.
- [ ] **Step 10: Commit** `demo: ONNX Runtime acceleration for AMD GPUs`

### Task 8: Launchers, end-to-end check and docs

**Files:**
- Create: `rocm/start_demo.ps1`, `rocm/generate.ps1`, `rocm/visualize.ps1`, `README_ROCM.md`, `NOTICE-ROCm.md`, `.github/workflows/cpu-tests.yml`
- Modify: `README.md` (pointer at the top), `tests/test_launch_env.py`

- [ ] **Step 1: Add `test_launcher_fails_when_venv_missing`:** `ARDY_VENV` set to an empty folder makes `generate.ps1 --help` exit non-zero and name `setup_venv.ps1`. Run it: FAIL.
- [ ] **Step 2: Write the launchers** (`run_demo.py`, `generate.py`, `visualize.py` through `Invoke-ArdyScript`, returning the exit code). Run the test: PASS.
- [ ] **Step 3: Generate from the command line:** `rocm\generate.ps1 "A person walks in a circle." --model soma --seed 0 --output smoke_soma`, and the same with `--model core`. Expected: exit code 0 and an `.npz` under `outputs/` with finite values.
- [ ] **Step 4: Check in the browser:** `rocm\visualize.ps1 outputs\smoke_soma.npz` at `http://localhost:2334`, then `rocm\start_demo.ps1` at `http://localhost:2333`. Expected: undistorted Core and SOMA meshes; 60 s of continuous playback with two prompt changes and one waypoint, without stalls. Record VRAM use.
- [ ] **Step 5: Write the docs.** `README_ROCM.md` covers setup, launchers, encoder choices, measured speed and VRAM, licenses (code Apache-2.0; models NVIDIA Open Model License; encoder Llama 3), and that the demo listens on all network interfaces (`0.0.0.0:2333`), as upstream does. `NOTICE-ROCm.md` lists modified files and credits.
- [ ] **Step 6: Adapt Kimodo's `cpu-tests.yml`,** using `ARDY_SKIP_MOTION_CORRECTION=1` and `.[demo,test]`.
- [ ] **Step 7: Run the full suite:** `-m "not gpu"` and `-m gpu`. Expected: all pass, apart from the one documented XFAIL.
- [ ] **Step 8: Commit** `rocm: launchers, docs and CPU tests`

## Out of scope

- BVH/FBX export and Unreal retargeting (a natural next project; the `.npz` output is compatible with existing converters).
- G1 robot-specific work beyond kinematics parity.
- The padded-batch attention-mask bug (upstream PR 17): Ardy encodes one prompt at a time, so it is not triggered here.
- Training, the BONES-SEED dataset, WSL/Linux.
