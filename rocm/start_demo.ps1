# Starts the Ardy web demo on an AMD GPU (ROCm). Open http://localhost:2333 when it is ready.
# Usage:  powershell -ExecutionPolicy Bypass -File rocm\start_demo.ps1 [options]
. (Join-Path $PSScriptRoot "ardy_env.ps1")
Invoke-ArdyScript "scripts\run_demo.py" $args
exit $LASTEXITCODE
