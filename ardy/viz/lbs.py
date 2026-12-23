# SPDX-License-Identifier: Apache-2.0
# Part of the ardy-rocm project (unofficial ROCm port; not affiliated with NVIDIA or AMD).
"""Linear blend skinning shared by the Core and SOMA skinning classes.

Upstream computed the per-vertex transform with a broadcasted batched matmul
(``affine[..., V, W, 3, 4] @ vertex[..., V, 1, 4, 1]``). On ROCm 7.2 / PyTorch 2.9 / gfx1201
(Radeon RX 9000 series) that call returns wrong values, which shows up as a distorted body mesh.
Replacing the matmul with element-wise multiply-and-sum avoids it (workaround first published by
JadenChun in the ``rocm-wsl-port`` branch of a Kimodo fork). Here the joint transforms are also blended
one influence at a time, so no ``[..., V, W, 3, 4]`` tensor is built: peak memory stays below upstream's.
"""

import torch


def linear_blend_skin(
    affine_mat: torch.Tensor,
    bind_vertices: torch.Tensor,
    lbs_indices: torch.Tensor,
    lbs_weights: torch.Tensor,
) -> torch.Tensor:
    """Skin bind-pose vertices.

    Args:
        affine_mat: Per-joint ``posed @ bind_inverse`` transforms, top 3 rows: ``[..., J, 3, 4]``.
        bind_vertices: Bind-pose vertices, batch dims broadcastable to ``...``: ``[..., V, 3]``.
        lbs_indices: Joint index of each vertex influence: ``[V, W]``.
        lbs_weights: Weight of each influence, batch dims broadcastable to ``...``: ``[..., V, W]``.

    Returns:
        Skinned vertices ``[..., V, 3]``.
    """
    # Blend the joint transforms per vertex: sum_w weight[v, w] * affine[joint(v, w)] -> [..., V, 3, 4].
    blended = None
    for k in range(lbs_indices.shape[-1]):
        term = affine_mat[..., lbs_indices[:, k], :, :] * lbs_weights[..., k, None, None]
        blended = term if blended is None else blended.add_(term)
    homogeneous = torch.cat([bind_vertices, torch.ones_like(bind_vertices[..., 0:1])], dim=-1)  # [..., V, 4]
    return (blended * homogeneous[..., None, :]).sum(dim=-1)  # [..., V, 3]
