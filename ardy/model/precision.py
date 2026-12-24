# SPDX-License-Identifier: Apache-2.0
# Part of the ardy-rocm project (unofficial ROCm port; not affiliated with NVIDIA or AMD).
"""Run the denoiser's two transformer stacks in fp16.

On ROCm 7.2 / PyTorch 2.9 / gfx1201, fp32 linear layers of this size take up to 8 times as long as fp16
ones, and they dominate a generation step. Only the stacks are converted; root-motion math, projections
and the decoder stay in fp32. bf16 is just as fast, but moves joints several times further from the fp32
result. torch.autocast does not help: in inference mode it converts the weights again on every call.
"""

import copy

import torch


class HalfPrecisionEncoder(torch.nn.Module):
    """An fp16 copy of ``encoder`` that takes and returns the caller's dtype."""

    def __init__(self, encoder: torch.nn.Module) -> None:
        super().__init__()
        self.encoder = copy.deepcopy(encoder).half()

    def forward(self, src: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.encoder(src.half(), **kwargs).to(src.dtype)


def use_half_precision_transformers(model) -> None:
    """Swap both stacks of ``model.denoiser`` for fp16 copies; on failure, neither is changed."""
    inner = model.denoiser.model
    blocks = (inner.root_model, inner.body_model)
    converted = [HalfPrecisionEncoder(block.seqTransEncoder) for block in blocks]
    for block, encoder in zip(blocks, converted):
        block.seqTransEncoder = encoder
