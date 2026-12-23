import pytest
import torch

from ardy import backend


def test_pick_discrete_skips_igpu():
    assert backend.pick_discrete_device_index(["AMD Radeon(TM) Graphics", "AMD Radeon RX 9070"]) == 1


@pytest.mark.parametrize(
    "igpu_name",
    ["AMD Radeon 780M Graphics", "AMD Radeon(TM) 890M Graphics", "AMD Radeon(TM) 8060S Graphics"],
)
def test_pick_discrete_skips_numbered_igpu(igpu_name):
    assert backend.pick_discrete_device_index([igpu_name, "AMD Radeon RX 9070 XT"]) == 1


def test_pick_discrete_prefers_integrated_flags_over_names():
    names = ["AMD Radeon Pro W7900", "AMD Radeon RX 9070"]
    assert backend.pick_discrete_device_index(names, integrated=[True, False]) == 1


def test_pick_discrete_defaults_to_zero():
    assert backend.pick_discrete_device_index(["AMD Radeon RX 9070"]) == 0


@pytest.mark.gpu
def test_discrete_device_index_is_not_integrated(gpu_device):
    index = backend.discrete_device_index()
    assert index is not None
    assert not torch.cuda.get_device_properties(index).is_integrated
    assert backend.gpu_arch(index)


@pytest.mark.gpu
@pytest.mark.skipif(not backend.is_rocm(), reason="ROCm build only")
def test_rocm_backend_reports_hip(gpu_device):
    assert "HIP" in backend.describe()
