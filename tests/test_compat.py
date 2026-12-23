"""Ardy must import on PyTorch builds without torch.distributed (AMD's Windows ROCm wheels)."""

import torch.distributed as dist


def test_vector_quantize_imports():
    import ardy  # noqa: F401  installs the stub when needed
    from vector_quantize_pytorch import FSQ

    assert FSQ(levels=[8, 8]) is not None


def test_stub_only_without_distributed():
    from ardy._compat import ensure_distributed_nn

    if dist.is_available():
        assert ensure_distributed_nn() is False
    else:
        assert dist.nn is not None
        assert ensure_distributed_nn() is False  # already installed by ardy/__init__.py
