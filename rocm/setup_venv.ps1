# Creates .venv-rocm (Python 3.12) with AMD's Windows ROCm PyTorch and installs Ardy into it.
# Usage (from anywhere):  powershell -ExecutionPolicy Bypass -File rocm\setup_venv.ps1
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Venv = Join-Path $Root ".venv-rocm"
$Py = Join-Path $Venv "Scripts\python.exe"

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $Exe $($Arguments -join ' ')" }
}

function Find-Python312 {
    # Native stderr must not abort the lookup (PowerShell 5.1 + Stop turns it into an error).
    $ErrorActionPreference = "Continue"
    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if ($launcher) {
        $path = & py -3.12 -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $path) { return $path.Trim() }
    }
    $uv = Get-Command uv -ErrorAction SilentlyContinue
    if ($uv) {
        $path = & uv python find 3.12 2>$null
        if ($LASTEXITCODE -eq 0 -and $path) { return $path.Trim() }
    }
    throw "Python 3.12 x64 not found. Install it from python.org (or 'uv python install 3.12') and re-run."
}

if (-not (Test-Path $Py)) {
    $base = Find-Python312
    Write-Host "Creating $Venv with $base"
    Invoke-Checked $base @("-m", "venv", $Venv)
}

Invoke-Checked $Py @("-m", "pip", "install", "--upgrade", "pip", "wheel", "setuptools")
Invoke-Checked $Py @("-m", "pip", "install", "-r", (Join-Path $PSScriptRoot "requirements-rocm.txt"))

# Ardy itself. Its setup.py also builds the MotionCorrection C++ extension: prefer MSVC (newest installed
# Visual Studio / Build Tools with C++). Without it, setup.py falls back to MinGW when g++ is on PATH.
# Never install the [all] or [trt] extras: they pull in TensorRT, which needs an NVIDIA GPU.
. (Join-Path $PSScriptRoot "cmake_generator.ps1")
$generator = Get-VsGenerator
if ($generator) {
    $env:CMAKE_GENERATOR = $generator
} elseif (-not (Get-Command g++ -ErrorAction SilentlyContinue)) {
    throw "No C++ compiler found. Install Visual Studio Build Tools with the 'Desktop development with C++' workload."
}
Invoke-Checked $Py @("-m", "pip", "install", "-e", "$Root[demo,test]")
Remove-Item Env:CMAKE_GENERATOR -ErrorAction SilentlyContinue

# Pre-build viser's web client with the system Node.js. viser's own first-run build calls `npm`
# without `.cmd` and fails on Windows with "WinError 193"; a finished build makes it skip that step.
$ViserClient = & $Py -c "import viser, pathlib; print(pathlib.Path(viser.__file__).parent / 'client')"
if (-not (Test-Path (Join-Path $ViserClient "build\index.html"))) {
    if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
        throw "Node.js (npm) is required to build the demo's 3D viewer. Install Node.js LTS and re-run."
    }
    Push-Location $ViserClient
    try {
        $ErrorActionPreference = "Continue"
        & npm install --legacy-peer-deps
        if ($LASTEXITCODE -ne 0) { throw "npm install failed in $ViserClient" }
        & npx vite build --base ./ --outDir build
        if ($LASTEXITCODE -ne 0) { throw "vite build failed in $ViserClient" }
    } finally {
        $ErrorActionPreference = "Stop"
        Pop-Location
    }
}

# Guard: a dependency must not have swapped the ROCm torch for a PyPI build.
Invoke-Checked $Py @("-c", "import torch, sys; sys.exit(0 if torch.version.hip else 'torch is not a ROCm build: ' + torch.__version__)")
Invoke-Checked $Py @("-c", "from motion_correction import _motion_correction")
# Same GPU selection as the launchers, so a stale HIP_VISIBLE_DEVICES doesn't hide the card here.
. (Join-Path $PSScriptRoot "ardy_env.ps1")
Invoke-Checked $Py @("-W", "ignore", "-c", "import ardy.backend as b; print(b.describe())")
