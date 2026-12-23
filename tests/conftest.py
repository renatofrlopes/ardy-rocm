import pytest
import torch


@pytest.fixture
def gpu_device() -> str:
    """The GPU device string ("cuda:0" also on ROCm), or skip the test when there is no GPU."""
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    return "cuda:0"
