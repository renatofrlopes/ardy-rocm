"""Half-precision transformer stacks: the ROCm replacement for TensorRT's fp16 engines."""

import copy
from types import SimpleNamespace

import pytest
import torch

from ardy.model.backbone import SDPATransformerEncoder, SDPATransformerEncoderLayer
from ardy.model.precision import use_half_precision_transformers


def tiny_model():
    torch.manual_seed(0)
    layer = SDPATransformerEncoderLayer(32, 4, 64, norm_first=True)
    blocks = [torch.nn.Module() for _ in range(2)]
    for block in blocks:
        block.seqTransEncoder = SDPATransformerEncoder(layer, 2).eval()
    inner = SimpleNamespace(root_model=blocks[0], body_model=blocks[1])
    return SimpleNamespace(denoiser=SimpleNamespace(model=inner)), blocks


def test_stacks_run_in_fp16_and_return_the_input_dtype():
    model, blocks = tiny_model()
    x, pad = torch.randn(1, 6, 32), torch.zeros(1, 6, dtype=torch.bool)
    pad[:, -1] = True
    with torch.no_grad():
        reference = blocks[0].seqTransEncoder(x, src_key_padding_mask=pad)
        use_half_precision_transformers(model)
        out = blocks[0].seqTransEncoder(x, src_key_padding_mask=pad)
    for block in blocks:
        assert {p.dtype for p in block.seqTransEncoder.parameters()} == {torch.float16}
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, reference, atol=1e-2, rtol=1e-2)


def test_failure_leaves_both_stacks_untouched(monkeypatch):
    model, blocks = tiny_model()
    originals = [b.seqTransEncoder for b in blocks]
    real, calls = copy.deepcopy, []

    def fail_on_second(value, *args):
        if value in originals:
            calls.append(value)
            if len(calls) == 2:
                raise RuntimeError("out of memory")
        return real(value, *args)

    monkeypatch.setattr("ardy.model.precision.copy.deepcopy", fail_on_second)
    with pytest.raises(RuntimeError, match="out of memory"):
        use_half_precision_transformers(model)
    assert [b.seqTransEncoder for b in blocks] == originals
    assert next(originals[0].parameters()).dtype == torch.float32
