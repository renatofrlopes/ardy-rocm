"""Workarounds for PyTorch builds that lack features Ardy's dependencies import."""

import sys
import types


def ensure_distributed_nn() -> bool:
    """Let ``vector_quantize_pytorch`` import on PyTorch builds without ``torch.distributed``.

    AMD's Windows ROCm wheels are built without distributed support, so ``import torch.distributed.nn``
    raises. The library imports it but only calls into it during multi-process training, so an empty
    module is enough. Returns True when the stub was installed.
    """
    import torch.distributed as dist

    if dist.is_available() or "torch.distributed.nn" in sys.modules:
        return False
    stub = types.ModuleType("torch.distributed.nn")
    sys.modules["torch.distributed.nn"] = stub
    dist.nn = stub
    return True
