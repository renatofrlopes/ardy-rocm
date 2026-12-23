"""Run by tests/test_launch_env.py inside a launcher-configured PowerShell; prints KEY=value lines."""

import os

import torch

print(f"HIP={os.environ.get('HIP_VISIBLE_DEVICES', '')}")
print(f"AVAILABLE={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"INTEGRATED={bool(torch.cuda.get_device_properties(0).is_integrated)}")
