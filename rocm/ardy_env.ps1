# Environment for running Ardy on an AMD GPU with ROCm. Dot-source it:  . rocm\ardy_env.ps1
# Changes only the current PowerShell process, never the user's saved environment.
#
#  - HIP_VISIBLE_DEVICES: inherited HIP_/CUDA_/ROCR_VISIBLE_DEVICES values are cleared (a stale one can hide the
#    only ROCm GPU; HIP on Windows honours CUDA_VISIBLE_DEVICES too), then the first GPU that is not integrated
#    is selected. Override with $env:ARDY_HIP_DEVICE = "<index>".
#  - ARDY_BACKEND_DESCRIPTION: one line naming torch, HIP and the selected GPU, for the launchers to print.
#  - TEXT_ENCODER_DEVICE / TEXT_ENCODER_QUANT: when neither is set, the 8-bit text encoder runs on the GPU
#    (about 7.5 GiB of VRAM) if the selected card has 12 GiB or more and bitsandbytes is installed;
#    otherwise the full-precision encoder runs on the CPU (needs about 16 GB of RAM). The bf16 encoder does
#    not fit next to the motion model on a 16 GB card. Explicit values are kept; TEXT_ENCODER_QUANT=none
#    alone means the full-precision encoder on the CPU, 8bit or 4bit alone means the GPU.
#  - PYTORCH_ALLOC_CONF: expandable segments reduce fragmentation-related out-of-memory errors.
#  - PYTHONUTF8: the demo prints characters that a legacy Windows console code page cannot encode.
#  - PYTHONUNBUFFERED: shows messages at once, also when the output goes to a file.
#  - ARDY_VENV: path of the virtual environment (default: .venv-rocm in the repository).

$ArdyRoot = Split-Path -Parent $PSScriptRoot
$ArdyVenv = if ($env:ARDY_VENV) { $env:ARDY_VENV } else { Join-Path $ArdyRoot ".venv-rocm" }
$ArdyPython = Join-Path $ArdyVenv "Scripts\python.exe"

foreach ($name in "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES") {
    Remove-Item "Env:$name" -ErrorAction SilentlyContinue
}
Remove-Item Env:ARDY_BACKEND_DESCRIPTION -ErrorAction SilentlyContinue

if (Test-Path $ArdyPython) {
    # One Python start both picks the device and describes it (importing torch takes seconds).
    $select = "import os; from ardy.backend import describe, discrete_device_index as d; " +
              "o = os.environ.get('ARDY_HIP_DEVICE'); i = int(o) if o else d(); " +
              "print('' if i is None else i); print(describe(i or 0)); " +
              "import importlib.util as u, torch; ok = i is not None and i < torch.cuda.device_count(); " +
              "g = torch.cuda.get_device_properties(i).total_memory / 2**30 if ok else 0; " +
              "print('%.1f %d' % (g, u.find_spec('bitsandbytes') is not None))"
    $ErrorActionPreference_saved = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $lines = @(& $ArdyPython -W ignore -c $select 2>$null)
    $ErrorActionPreference = $ErrorActionPreference_saved
    $vramGiB = 0.0
    $hasBitsandbytes = $false
    if ($lines.Count -ge 3) {
        $index = $lines[-3]
        $env:ARDY_BACKEND_DESCRIPTION = $lines[-2]
        $vram, $bnb = $lines[-1] -split " "
        $vramGiB = [double]::Parse($vram, [Globalization.CultureInfo]::InvariantCulture)
        $hasBitsandbytes = $bnb -eq "1"
    } else {
        $index = ""
    }
    if ($index -match '^\d+$') {
        $env:HIP_VISIBLE_DEVICES = $index
    } else {
        Write-Warning "No ROCm GPU found. Check the AMD Adrenalin driver supports ROCm 7.2.1; Ardy will run on CPU."
    }
} else {
    Write-Warning "ROCm venv not found at $ArdyPython. Run rocm\setup_venv.ps1 first."
}

# Run in the user's own window, this script leaves its choices behind. Forget the ones the user has not changed
# since, so that setting only one of the two variables works the same as in a fresh window.
if ($env:ARDY_AUTO_ENCODER) {
    $autoDevice, $autoQuant = $env:ARDY_AUTO_ENCODER -split "/"
    if ($env:TEXT_ENCODER_DEVICE -eq $autoDevice) { $env:TEXT_ENCODER_DEVICE = $null }
    if ($autoQuant -and $env:TEXT_ENCODER_QUANT -eq $autoQuant) { $env:TEXT_ENCODER_QUANT = $null }
    $env:ARDY_AUTO_ENCODER = $null
}
if (-not $env:TEXT_ENCODER_DEVICE) {
    $autoQuant = ""
    $quant = "$env:TEXT_ENCODER_QUANT".Trim().ToLower()
    if ($quant -in "8bit", "int8", "4bit", "nf4") {
        $env:TEXT_ENCODER_DEVICE = "cuda"
    } elseif (-not $quant -and $vramGiB -ge 12 -and $hasBitsandbytes) {
        $env:TEXT_ENCODER_DEVICE = "cuda"
        $env:TEXT_ENCODER_QUANT = $autoQuant = "8bit"
    } else {
        $env:TEXT_ENCODER_DEVICE = "cpu"
    }
    $env:ARDY_AUTO_ENCODER = "$env:TEXT_ENCODER_DEVICE/$autoQuant"
}
if (-not $env:PYTORCH_ALLOC_CONF) { $env:PYTORCH_ALLOC_CONF = "expandable_segments:True" }
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
if (-not $env:HF_HUB_DISABLE_SYMLINKS_WARNING) { $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1" }

function ConvertTo-NativeArgument([string]$Value) {
    # Windows PowerShell drops empty arguments and does not escape quotes when it starts a program.
    if ($Value -eq "") { return '""' }
    $escaped = $Value -replace '(\\*)"', '$1$1\"'
    if ($escaped -match '\s') { $escaped = $escaped -replace '(\\+)$', '$1$1' }
    return $escaped
}

function Invoke-ArdyScript {
    # Runs a script from the repository with the venv's Python; the caller exits with $LASTEXITCODE.
    # Python writes straight to the console: through a pipe, PowerShell would garble non-ASCII text.
    param([string]$Script, [string[]]$Arguments)
    if (-not (Test-Path $ArdyPython)) {
        Write-Error "$ArdyPython not found. Run rocm\setup_venv.ps1 first." -ErrorAction Continue
        $global:LASTEXITCODE = 1
        return
    }
    if ($env:ARDY_BACKEND_DESCRIPTION) { Write-Host $env:ARDY_BACKEND_DESCRIPTION }
    $native = @($Arguments | Where-Object { $null -ne $_ })
    if ($PSVersionTable.PSVersion.Major -lt 7) { $native = @($native | ForEach-Object { ConvertTo-NativeArgument $_ }) }
    & $ArdyPython (Join-Path $ArdyRoot $Script) @native
}
