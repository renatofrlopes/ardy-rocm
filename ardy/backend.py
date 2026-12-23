# SPDX-License-Identifier: Apache-2.0
# Part of the ardy-rocm project (unofficial ROCm port; not affiliated with NVIDIA or AMD).
"""GPU backend introspection: tells ROCm (HIP) and CUDA builds of PyTorch apart.

PyTorch's ROCm build answers to the ``torch.cuda`` API, so the rest of Ardy keeps using
``"cuda"`` device strings; this module only reports what is actually underneath.
"""

import re
from typing import List, Optional

import torch

# Integrated Radeons: "Radeon(TM) Graphics", "Radeon 780M Graphics", "Radeon(TM) 8060S Graphics", ...
_IGPU_NAME = re.compile(r"Radeon(\(TM\))?( \d+[A-Z]*)? Graphics$")


def is_rocm() -> bool:
    """True when this PyTorch is a ROCm/HIP build."""
    return torch.version.hip is not None


def gpu_arch(index: int = 0) -> Optional[str]:
    """GPU architecture name such as ``"gfx1201"`` (ROCm) or ``"sm_89"`` (CUDA); None without a GPU."""
    if not torch.cuda.is_available() or index >= torch.cuda.device_count():
        return None
    props = torch.cuda.get_device_properties(index)
    arch = getattr(props, "gcnArchName", None)
    if arch:
        return arch.split(":")[0]
    return f"sm_{props.major}{props.minor}"


def pick_discrete_device_index(names: List[str], integrated: Optional[List[bool]] = None) -> int:
    """Index of the first discrete GPU, else 0.

    ``integrated`` (from ``torch.cuda.get_device_properties(i).is_integrated``) decides when given;
    otherwise integrated Radeons are recognised by name.
    """
    for index, name in enumerate(names):
        is_igpu = bool(integrated[index]) if integrated is not None else bool(_IGPU_NAME.search(name))
        if not is_igpu:
            return index
    return 0


def discrete_device_index() -> Optional[int]:
    """Index of the first discrete GPU PyTorch can see, or None without a GPU."""
    count = torch.cuda.device_count()
    if count == 0:
        return None
    props = [torch.cuda.get_device_properties(i) for i in range(count)]
    return pick_discrete_device_index([p.name for p in props], [bool(p.is_integrated) for p in props])


def describe(index: int = 0) -> str:
    """One line describing torch, its GPU runtime and device ``index``."""
    runtime = f"HIP {torch.version.hip}" if is_rocm() else f"CUDA {torch.version.cuda}"
    if torch.cuda.is_available() and index < torch.cuda.device_count():
        device = f"{torch.cuda.get_device_name(index)} ({gpu_arch(index)})"
    else:
        device = "no GPU visible (check HIP_VISIBLE_DEVICES and the AMD driver)"
    return f"torch {torch.__version__} | {runtime} | {device}"
