# Plays a generated .npz file in the browser. Open http://localhost:2334 when it is ready.
# Usage:  powershell -ExecutionPolicy Bypass -File rocm\visualize.ps1 [options]
. (Join-Path $PSScriptRoot "ardy_env.ps1")
Invoke-ArdyScript "scripts\visualize.py" $args
exit $LASTEXITCODE
