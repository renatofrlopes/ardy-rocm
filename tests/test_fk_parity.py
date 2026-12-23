"""Forward kinematics must give the same answer on the GPU (ROCm/CUDA) as on the CPU, for every Ardy skeleton."""

import pytest
import torch

from ardy.skeleton import CoreSkeleton27, G1Skeleton34, SOMASkeleton30, SOMASkeleton77
from ardy.skeleton.kinematics import batch_rigid_transform

NUM_FRAMES = 300  # the model's full 10 s window at 30 fps


def random_rotations(*shape: int) -> torch.Tensor:
    """Random rotation matrices with shape ``(*shape, 3, 3)`` and det = +1."""
    q, r = torch.linalg.qr(torch.randn(*shape, 3, 3))
    q = q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1)).unsqueeze(-2)
    q[..., :, 0] = q[..., :, 0] * torch.det(q).unsqueeze(-1)
    return q


@pytest.mark.gpu
@pytest.mark.parametrize("skel_cls", [CoreSkeleton27, G1Skeleton34, SOMASkeleton30, SOMASkeleton77])
def test_fk_parity(gpu_device, skel_cls):
    skeleton = skel_cls()
    parents, root = skeleton.joint_parents, skeleton.root_idx
    torch.manual_seed(0)
    rot_mats = random_rotations(NUM_FRAMES, len(parents))
    joints = skeleton.neutral_joints.float().expand(NUM_FRAMES, -1, -1).contiguous()
    assert rot_mats.dtype == joints.dtype == torch.float32

    cpu_out = batch_rigid_transform(rot_mats, joints, parents, root)
    gpu_out = batch_rigid_transform(rot_mats.to(gpu_device), joints.to(gpu_device), parents.to(gpu_device), root)

    for cpu_t, gpu_t in zip(cpu_out, gpu_out):
        torch.testing.assert_close(gpu_t.cpu(), cpu_t, atol=1e-4, rtol=1e-4)
