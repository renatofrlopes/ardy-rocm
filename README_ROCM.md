# ardy-rocm: ARDY on AMD Radeon GPUs (Windows, ROCm)

> **Unofficial.** This is a community port of [nv-tlabs/ardy](https://github.com/nv-tlabs/ardy).
> It is not affiliated with, endorsed by or supported by NVIDIA or AMD.

This fork runs ARDY's text-to-motion generation (command line and interactive web demo) natively on Windows with
an AMD Radeon GPU, using AMD's ROCm build of PyTorch. No WSL or Docker is needed.

PyTorch's ROCm build exposes the GPU through the usual `torch.cuda` API, so ARDY still reports
`Using device: cuda:0`. That is expected on AMD.

## Tested on

| | |
|---|---|
| GPU | AMD Radeon RX 9070 (gfx1201, 16 GB) |
| OS | Windows 11 |
| Runtime | ROCm 7.2.1 for Windows, PyTorch 2.9.1+rocm7.2.1 |
| Python | 3.12 x64 (required by AMD's Windows wheels) |
| Models | ARDY-Core-RP-20FPS-Horizon40, ARDY-SOMA-RP-30FPS-Horizon60 |

The G1 robot model shares this code, but only its kinematics were tested. Other Radeon cards that AMD's Windows
ROCm 7.2.1 supports should work, but are untested.

### Speed

Time for one generation step (10 denoising steps, 2 s of motion), from `rocm\benchmark_step.py`. The ranges cover
several runs on a PC in normal use; timings vary with the card's clocks and other programs.

| Precision | Shortest history, median | Longest history, median | Slowest p95 |
|---|---|---|---|
| Half (demo default) | about 110 ms | 120 to 135 ms | 174 ms |
| Full | 150 to 320 ms | 260 to 630 ms | 660 ms |

In the demo, SOMA played for a minute at 29 of 30 fps
with steps of about 130 ms. The first step of a session, or the first with a constraint, takes longer while the GPU
kernels load, and can cause one short pause. The demo process used about 11 GB of VRAM with the 8-bit text encoder.

## Requirements

- Windows 11 and an AMD Adrenalin driver recent enough for ROCm 7.2.1.
- Python 3.12 x64 (from python.org, or `uv python install 3.12`).
- Visual Studio 2019, 2022 or 2026 (or its Build Tools) with the C++ workload, and CMake, to build the
  MotionCorrection extension. Without Visual Studio, setup uses MinGW-w64 if `g++` is on PATH.
- Node.js LTS (with npm) on PATH, to build the demo's 3D viewer once during setup.
- About 8 GB of disk for ROCm, PyTorch and dependencies, about 0.7 GB per ARDY model, and about 16 GB for the
  text-encoder model.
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

- **Acceleration** (Model tab): *Half precision (fp16)* is the default. It moves joints by about 3 mm on average
  compared with full precision; some seeds differ more. Choose *None* and press **Load Model** for full precision.
  *torch.compile* appears only when Triton is installed, and is untested here.
- **Replan Buffer** and **Replan Trigger Thresh** are set on every model load to cover one step: 0.2 s of frames in
  half precision, 0.7 s otherwise. A new prompt or waypoint takes effect that much later. If playback jumps or
  pauses, raise both.

The command line always generates at full precision.

## What changed from upstream

- `ardy/viz/lbs.py`: skinning without the batched matmul that returns wrong vertices on ROCm 7.2.1 / gfx1201.
- `ardy/model/precision.py`: half-precision transformers; 32-bit linear layers are up to 8 times slower on this card.
- `ardy/_compat.py`: import stub, since AMD's Windows PyTorch has no `torch.distributed`.
- `ardy/model/llm2vec/`, `ardy/model/load_model.py`: 8-bit / 4-bit text encoder; `TEXT_ENCODER_DEVICE` is honored.
- `scripts/interactive_demo/`: TensorRT hidden on ROCm, and the settings above.
- `rocm/`, `tests/`: setup, launchers, benchmark and tests.

Half precision and the replan settings apply only on ROCm. `NOTICE-ROCm.md` lists every changed file.

## Tests

```powershell
$env:HIP_VISIBLE_DEVICES = "0"   # the tests don't use the launchers; a stale value would skip the GPU tests
.venv-rocm\Scripts\python -m pytest                  # everything; needs about 16 GB of free RAM
.venv-rocm\Scripts\python -m pytest -m "not slow"    # without loading models
.venv-rocm\Scripts\python -m pytest -m "not gpu"     # CPU only
```

## Licenses

- **Code**: Apache-2.0, as upstream. See `LICENSE` and `NOTICE-ROCm.md`.
- **ARDY model weights**: NVIDIA Open Model License, as listed in `README.md` and on each Hugging Face page.
- **Text encoder**: LLM2Vec on Meta-Llama-3-8B-Instruct, under the Meta Llama 3 Community License.
- **ROCm and PyTorch wheels** come from AMD under their own licenses; **bitsandbytes** is MIT.
