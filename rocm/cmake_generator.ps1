# Helpers for picking CMake's Visual Studio generator. Dot-source it:  . rocm\cmake_generator.ps1

function ConvertTo-VsGenerator {
    # Maps a Visual Studio installationVersion (e.g. "17.14.36301.6") to a CMake generator name, or "".
    param([string]$Version)
    $names = @{ 16 = "Visual Studio 16 2019"; 17 = "Visual Studio 17 2022"; 18 = "Visual Studio 18 2026" }
    if ($Version -match '^(\d+)\.') {
        $major = [int]$Matches[1]
        if ($names.ContainsKey($major)) { return $names[$major] }
    }
    return ""
}

function Get-VsGenerator {
    # Newest installed Visual Studio (or Build Tools) with the C++ toolset, as a CMake generator name, or "".
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) { return "" }
    $version = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
        -property installationVersion 2>$null | Select-Object -First 1
    return ConvertTo-VsGenerator "$version"
}
