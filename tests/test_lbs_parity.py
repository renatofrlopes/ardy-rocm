"""Linear blend skinning must match the upstream formula, on CPU and on the GPU.

On ROCm 7.2 / PyTorch 2.9 / gfx1201 (RX 9000 series) the upstream broadcasted ``@`` gives wrong
results, which is why ``ardy.viz.lbs.linear_blend_skin`` exists.
"""

import pytest
import torch

from ardy.skeleton import CoreSkeleton27, SOMASkeleton77
from ardy.viz.core_skin import CoreSkin
from ardy.viz.lbs import linear_blend_skin
from ardy.viz.soma_skin import SOMASkin

# Realistic SOMA-sized mesh: the ROCm bug only shows at these sizes (not with a few hundred vertices).
NUM_JOINTS, NUM_VERTS, NUM_INFLUENCES = 77, 20000, 4
BATCH = (2, 4)


def reference_lbs(affine_mat, bind_vertices, lbs_indices, lbs_weights):
    """Upstream expression from ardy/viz/soma_skin.py, kept verbatim as the oracle."""
    vs = (
        affine_mat[..., lbs_indices, :, :]
        @ torch.concat([bind_vertices, torch.ones_like(bind_vertices[..., 0:1])], dim=-1)[..., None, :, None]
    )  # [..., V, W, 3, 1]
    ws = lbs_weights[..., None, None]
    return (vs * ws).sum(dim=-3).squeeze(-1)  # [..., V, 3]


def make_inputs(batch_vertices: bool):
    """Inputs shaped as the skinning classes pass them: shared bind data gets singleton batch dims."""
    torch.manual_seed(0)
    affine_mat = torch.randn(*BATCH, NUM_JOINTS, 3, 4)
    vert_shape = (*BATCH, NUM_VERTS, 3) if batch_vertices else (1, 1, NUM_VERTS, 3)
    bind_vertices = torch.randn(*vert_shape)
    lbs_indices = torch.randint(0, NUM_JOINTS, (NUM_VERTS, NUM_INFLUENCES))
    lbs_weights = torch.softmax(torch.randn(1, 1, NUM_VERTS, NUM_INFLUENCES), dim=-1)
    return affine_mat, bind_vertices, lbs_indices, lbs_weights


@pytest.mark.parametrize("batch_vertices", [False, True])
def test_matches_reference_on_cpu(batch_vertices):
    inputs = make_inputs(batch_vertices)
    out = linear_blend_skin(*inputs)
    assert out.shape == (*BATCH, NUM_VERTS, 3)
    torch.testing.assert_close(out, reference_lbs(*inputs), atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("batch_vertices", [False, True])
def test_gpu_matches_cpu(gpu_device, batch_vertices):
    inputs = make_inputs(batch_vertices)
    gpu_out = linear_blend_skin(*(t.to(gpu_device) for t in inputs))
    torch.testing.assert_close(gpu_out.cpu(), reference_lbs(*inputs), atol=1e-4, rtol=1e-4)


@pytest.mark.gpu
@pytest.mark.parametrize("skel_cls, skin_cls", [(CoreSkeleton27, CoreSkin), (SOMASkeleton77, SOMASkin)])
@pytest.mark.parametrize("frames", [1, 60])
def test_real_skin_gpu_matches_cpu(gpu_device, skel_cls, skin_cls, frames):
    """The skins shipped with Ardy, at one frame (live playback) and a longer clip."""
    cpu, gpu = skin_cls(skel_cls()), skin_cls(skel_cls().to(gpu_device))
    torch.manual_seed(0)
    pose = torch.eye(4).repeat(frames, cpu.bind_rig_transform.shape[0], 1, 1)
    pose[..., :3, :] = torch.randn_like(pose[..., :3, :])
    torch.testing.assert_close(gpu.lbs(pose.to(gpu_device)).cpu(), cpu.lbs(pose), atol=1e-4, rtol=1e-4)


@pytest.mark.gpu
@pytest.mark.xfail(reason="broadcasted batched matmul is wrong on ROCm 7.2 gfx1201", strict=False)
def test_upstream_matmul_on_gpu_is_broken(gpu_device):
    """Documents the ROCm bug. When this XPASSes on a newer ROCm, the workaround may be dropped."""
    inputs = make_inputs(batch_vertices=False)
    gpu_ref = reference_lbs(*(t.to(gpu_device) for t in inputs))
    torch.testing.assert_close(gpu_ref.cpu(), reference_lbs(*inputs), atol=1e-4, rtol=1e-4)


@pytest.mark.gpu
def test_gpu_peak_memory_not_above_upstream(gpu_device):
    """SMPL-X-sized chunk (64 frames, 10475 vertices, 55 influences): no more VRAM than the upstream formula."""
    torch.manual_seed(0)
    num_joints, num_verts, influences = 55, 10475, 55
    inputs = (
        torch.randn(64, num_joints, 3, 4, device=gpu_device),
        torch.randn(1, num_verts, 3, device=gpu_device),
        torch.randint(0, num_joints, (num_verts, influences), device=gpu_device),
        torch.softmax(torch.randn(1, num_verts, influences, device=gpu_device), dim=-1),
    )

    def peak_bytes(fn):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        out = fn(*inputs)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        del out
        torch.cuda.empty_cache()
        return peak

    upstream = peak_bytes(reference_lbs)
    ours = peak_bytes(linear_blend_skin)
    assert ours <= upstream, f"linear_blend_skin peak {ours / 2**30:.2f} GiB > upstream {upstream / 2**30:.2f} GiB"
