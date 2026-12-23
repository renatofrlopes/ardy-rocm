"""rocm/cmake_generator.ps1 maps the installed Visual Studio version to CMake's generator name."""

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "rocm" / "cmake_generator.ps1"

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="PowerShell scripts are Windows-only")


def generator_for(version: str) -> str:
    command = f". '{SCRIPT}'; \"GEN=$(ConvertTo-VsGenerator '{version}')\""
    result = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return next(line for line in result.stdout.splitlines() if line.startswith("GEN=")).removeprefix("GEN=")


@pytest.mark.parametrize(
    "version, generator",
    [
        ("17.14.36301.6", "Visual Studio 17 2022"),
        ("18.0.11205.157", "Visual Studio 18 2026"),
        ("16.11.5", "Visual Studio 16 2019"),
        ("", ""),
        ("15.9", ""),
    ],
)
def test_vs_version_to_generator(version, generator):
    assert generator_for(version) == generator
