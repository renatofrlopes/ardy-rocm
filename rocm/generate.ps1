# Generates motion from the command line on an AMD GPU (ROCm). Arguments go straight to scripts\generate.py.
# Usage:  powershell -ExecutionPolicy Bypass -File rocm\generate.ps1 [options]
. (Join-Path $PSScriptRoot "ardy_env.ps1")
Invoke-ArdyScript "scripts\generate.py" $args
exit $LASTEXITCODE
