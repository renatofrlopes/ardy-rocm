# ardy-rocm: ARDY on AMD Radeon GPUs (Windows, ROCm)

> **Unofficial.** This is a community port of [nv-tlabs/ardy](https://github.com/nv-tlabs/ardy).
> It is not affiliated with, endorsed by or supported by NVIDIA or AMD.

[![cpu-tests](https://github.com/renatofrlopes/ardy-rocm/actions/workflows/cpu-tests.yml/badge.svg)](https://github.com/renatofrlopes/ardy-rocm/actions/workflows/cpu-tests.yml)

This fork runs ARDY's text-to-motion generation (command line and interactive web demo) natively on Windows with
an AMD Radeon GPU, using AMD's ROCm build of PyTorch. No WSL or Docker is needed. ONNX Runtime with DirectML is an
optional replacement for ARDY's NVIDIA-only TensorRT acceleration.

[Speed](#speed) · [Requirements](#requirements) · [Setup](#setup) · [Run](#run) ·
[Demo settings](#demo-settings-on-rocm) · [Limits and troubleshooting](#known-limits-and-troubleshooting) ·
[Changes from upstream](#what-changed-from-upstream) · [Tests](#tests) · [Licenses](#licenses)

PyTorch's ROCm build exposes the GPU through the usual `torch.cuda` API, so ARDY still reports
`Using device: cuda:0`. That is expected on AMD.

## Tested on

| | |
|---|---|
| GPU | AMD Radeon RX 9070 (gfx1201, 16 GB) |
| OS | Windows 11 |
| Runtime | ROCm 7.2.1 for Windows, PyTorch 2.9.1+rocm7.2.1 |
| Python | 3.12 x64 (required by AMD's Windows wheels) |
| Optional | ONNX Runtime 1.24.4 with DirectML |
| Models | ARDY-Core-RP-20FPS-Horizon40, ARDY-SOMA-RP-30FPS-Horizon60 |

The G1 robot model shares this code, but only its kinematics were tested. Other Radeon cards that AMD's Windows
ROCm 7.2.1 supports should work, but are untested.

### Speed

Time for one generation step (10 denoising steps, 2 s of motion) on Core and SOMA. The ranges cover several runs;
timings vary with the card's clocks and other programs. *Normal* is playback without waypoints; the longest window
is 10 s.

| Acceleration | Normal, median | Longest window, median | Slowest p95 |
|---|---|---|---|
| Half precision (demo default) | 95 to 130 ms | 115 to 155 ms | 193 ms |
| ONNX Runtime (optional, full precision) | 85 to 110 ms | 115 to 145 ms | 178 ms |
| None (full precision) | 150 to 320 ms | 260 to 630 ms | 660 ms |

[Half precision or ONNX Runtime?](#half-precision-or-onnx-runtime) compares them side by side.

In the demo, SOMA played for a minute at 29 of 30 fps in half precision, with steps of about 130 ms. The first step of a session, or the first with a constraint, takes longer while the GPU
kernels load, and can cause one short pause. The demo process used about 11 GB of VRAM with the 8-bit text encoder;
ONNX Runtime adds about 1.5 GB.

## Requirements

- Windows 11 and an AMD Adrenalin driver recent enough for ROCm 7.2.1.
- Python 3.12 x64 (from python.org, or `uv python install 3.12`).
- Visual Studio 2019, 2022 or 2026 (or its Build Tools) with the C++ workload, and CMake, to build the
  MotionCorrection extension. Without Visual Studio, setup uses MinGW-w64 if `g++` is on PATH.
- Node.js LTS (with npm) on PATH, to build the demo's 3D viewer once during setup.
- About 8 GB of disk for ROCm, PyTorch and dependencies, about 0.7 GB per ARDY model (plus 1.4 GB with ONNX Runtime),
  and about 16 GB for the text-encoder model.
- 32 GB of RAM, with about 16 GB **free** when starting: the text encoder is read at full precision before it moves
  to the GPU. Close other large programs first.
- A Hugging Face account with access to `meta-llama/Meta-Llama-3-8B-Instruct`, logged in with `hf auth login`.

## Setup

```powershell
git clone https://github.com/renatofrlopes/ardy-rocm.git
cd ardy-rocm
powershell -ExecutionPolicy Bypass -File rocm\setup_venv.ps1
```

This creates `.venv-rocm`, installs ROCm and PyTorch from `repo.radeon.com`, installs ARDY, builds
MotionCorrection and pre-builds the web viewer. The last line it prints should name your Radeon card and its `gfx`
architecture. Don't install the `[all]` or `[trt]` extras: they add TensorRT, which only runs on NVIDIA GPUs.

## Run

The interactive demo, then open http://localhost:2333:

```powershell
powershell -ExecutionPolicy Bypass -File rocm\start_demo.ps1
```

> As upstream, the demo listens on all network interfaces, so other computers on your network can open it unless
> your firewall blocks port 2333.

From the command line, and a viewer for the result (http://localhost:2334):

```powershell
powershell -ExecutionPolicy Bypass -File rocm\generate.ps1 "A person walks in a circle." --model soma --output walk
powershell -ExecutionPolicy Bypass -File rocm\visualize.ps1 outputs\walk.npz
```

The launchers load `rocm\ardy_env.ps1`, which changes only that PowerShell process:

- **`HIP_VISIBLE_DEVICES`** is set to the first GPU that is not integrated, replacing any stale value.
  Set `ARDY_HIP_DEVICE` to force a device index.
- **Text encoder:** 8-bit on the GPU when the card has 12 GB of VRAM or more, otherwise full precision on the CPU.
  Embeddings stay close to full precision (cosine above 0.99), but the same seed can give a somewhat different
  motion. For upstream's precision, set `$env:TEXT_ENCODER_DEVICE = "cpu"` before launching.
  `TEXT_ENCODER_QUANT=4bit` uses less VRAM and is less accurate.
- **`PYTHONUTF8=1`**, **`PYTHONUNBUFFERED=1`** and **`PYTORCH_ALLOC_CONF=expandable_segments:True`**.

## Demo settings on ROCm

- **Acceleration** (Model tab): *Half precision (fp16)* is the default. It moves joints by 2 to 2.5 mm on average
  compared with full precision; some seeds differ more. Choose *None* and press **Load Model** for full precision.
  *torch.compile* appears only when Triton is installed, and is untested here.
- *ONNX Runtime* (optional) runs the models through DirectML at full precision. Install it once with
  `.venv-rocm\Scripts\python -m pip install "onnxruntime-directml==1.24.4" "onnx>=1.16,<1.20"`,
  then choose it under **Acceleration** and press **Load Model**. The first load exports the models: about 10 seconds, and
  about 1.4 GB per model beside its checkpoint. They are exported again if the weights change. Never install it next
  to another `onnxruntime` package: they share one module name.
- **Replan Buffer** and **Replan Trigger Thresh** are set on every model load to cover one step: 0.2 s of frames in
  half precision or with ONNX Runtime, 0.7 s otherwise. A new prompt or waypoint takes effect that much later.

The command line (`generate.ps1`) always generates at full precision with PyTorch.

### Half precision or ONNX Runtime?

Median step times, measured alternately in one run per model on the RX 9070, with no other heavy programs open and
pauses between steps as during playback. The difference is the average distance between joints and full-precision
PyTorch over 16 seeds.

| | Core: normal / longest window | SOMA: normal / longest window | Joint difference: Core / SOMA |
|---|---|---|---|
| PyTorch, fp32 (*None*) | 156 / 283 ms | 168 / 367 ms | 0 / 0 mm |
| PyTorch, fp16 (default) | 118 / 133 ms | 124 / 142 ms | 2.5 / 1.9 mm |
| ONNX Runtime, fp32 | 92 / 120 ms | 92 / 141 ms | 0.06 / 0.03 mm |
| ONNX Runtime, fp16 (not offered) | 95 / 107 ms | 105 / 115 ms | 105 / 5 mm |

ONNX Runtime is the choice for full-precision motion in real time. Over four runs per model it took 22 to 28% less time than the default in normal playback on Core
and 12 to 26% less on SOMA. In the longest window it took 6 to 10% less on Core, and between 8% less and 14% more on
SOMA. It is not the default because the gain is not consistent, it needs an extra install, and it uses about 1.5 GB
more VRAM. With fp16 it is unreliable: some of Core's attention scores exceed the fp16 range, and one seed moved
joints by 1 m.

To time your own card (`--fp16` for half precision, `--onnx fp32` for ONNX Runtime, neither for full precision):

```powershell
powershell -ExecutionPolicy Bypass -Command ". rocm\ardy_env.ps1; .venv-rocm\Scripts\python rocm\benchmark_step.py --model soma --fp16"
```

## Known limits and troubleshooting

- **Only the RX 9070 was tested**, with Core and SOMA. G1 motion generation, other cards and Linux were not.
- **TensorRT is not available** on AMD GPUs, so the demo hides it. ONNX Runtime takes its place.
- **"No ROCm GPU found":** update the AMD Adrenalin driver. If the wrong card is chosen, set `ARDY_HIP_DEVICE`.
  ONNX Runtime picks its own GPU (the fastest one) and ignores that setting.
- **Playback jumps or pauses:** close other programs that use the GPU, then raise **Replan Buffer** and
  **Replan Trigger Thresh**.
- **Out of memory while starting:** the text encoder needs about 16 GB of free RAM. Close other large programs.
- **ONNX Runtime is not in the list:** it is not installed or not usable; the console names the error if it is broken.
- **An acceleration fails to load:** the demo says so and continues at full precision without it, which is slower.

## What changed from upstream

- `ardy/viz/lbs.py`: skinning without the batched matmul that returns wrong vertices on ROCm 7.2.1 / gfx1201.
- `ardy/model/precision.py`: half-precision transformers; 32-bit linear layers are up to 8 times slower on this card.
- `ardy/model/ort_engine.py`, `scripts/ort_models.py`: optional ONNX Runtime (DirectML) engines under upstream's
  TensorRT wrappers in `ardy/model/trt.py`.
- `ardy/_compat.py`: import stub, since AMD's Windows PyTorch has no `torch.distributed`.
- `ardy/model/llm2vec/`, `ardy/model/load_model.py`: 8-bit / 4-bit text encoder; `TEXT_ENCODER_DEVICE` is honored.
- `scripts/interactive_demo/`: TensorRT hidden on ROCm, and the settings above.
- `rocm/`, `tests/`: setup, launchers, benchmark and tests.

Half precision and the replan settings apply only on ROCm. [NOTICE-ROCm.md](NOTICE-ROCm.md) lists every changed file.

## Tests

```powershell
$env:HIP_VISIBLE_DEVICES = "0"   # the tests don't use the launchers; a stale value would skip the GPU tests
.venv-rocm\Scripts\python -m pytest                  # everything; needs about 16 GB of free RAM
.venv-rocm\Scripts\python -m pytest -m "not slow"    # without loading models
.venv-rocm\Scripts\python -m pytest -m "not gpu"     # CPU only
```

## Licenses

- **Code**: Apache-2.0, as upstream. See [LICENSE](LICENSE) and [NOTICE-ROCm.md](NOTICE-ROCm.md).
- **ARDY model weights**: NVIDIA Open Model License, as listed in [README.md](README.md) and on each Hugging Face page.
- **Text encoder**: LLM2Vec on Meta-Llama-3-8B-Instruct, under the Meta Llama 3 Community License.
- **ROCm and PyTorch wheels** come from AMD under their own licenses; **bitsandbytes** and **ONNX Runtime** are MIT.
