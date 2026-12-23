# Added for the ROCm port (Apache-2.0); see NOTICE-ROCm.md.
"""Optional 8-bit / 4-bit text encoder on the GPU (TEXT_ENCODER_QUANT)."""

import pytest
import torch

from ardy.model.llm2vec.quantize import parse_quant


@pytest.mark.parametrize("value", [None, "", "none", "NONE", " off "])
def test_parse_quant_off(value):
    assert parse_quant(value) is None


@pytest.mark.parametrize("value, expected", [("8bit", "8bit"), ("4BIT", "4bit"), (" int8 ", "8bit"), ("nf4", "4bit")])
def test_parse_quant_modes(value, expected):
    assert parse_quant(value) == expected


def test_parse_quant_rejects_unknown_values():
    with pytest.raises(ValueError, match="TEXT_ENCODER_QUANT"):
        parse_quant("2bit")


def test_quantized_encoder_on_cpu_is_refused_before_loading(monkeypatch):
    """bitsandbytes needs the GPU; fail at once instead of after loading 16 GB of weights."""
    from ardy.model.llm2vec.llm2vec_wrapper import LLM2VecEncoder

    monkeypatch.setenv("TEXT_ENCODER_QUANT", "8bit")
    monkeypatch.setenv("TEXT_ENCODER_DEVICE", "cpu")
    with pytest.raises(ValueError, match="TEXT_ENCODER_DEVICE"):
        LLM2VecEncoder("does-not-exist/base", "does-not-exist/peft", "bfloat16", 4096)


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(16, 256)
        self.block = torch.nn.Sequential(torch.nn.Linear(256, 512), torch.nn.GELU(), torch.nn.Linear(512, 256, bias=False))
        self.norm = torch.nn.LayerNorm(256)

    def forward(self, ids):
        return self.norm(self.block(self.embed(ids)))


@pytest.mark.gpu
@pytest.mark.parametrize("mode, max_rel_err", [("8bit", 0.03), ("4bit", 0.15)])
def test_quantize_linears_keeps_outputs_close(gpu_device, mode, max_rel_err):
    from ardy.model.llm2vec.quantize import quantize_linears

    torch.manual_seed(0)
    model = _Tiny().to(torch.bfloat16).eval()
    ids = torch.randint(0, 16, (4, 8))
    with torch.no_grad():
        ref = model(ids).float()
        replaced = quantize_linears(model, mode, gpu_device, torch.bfloat16)
        out = model(ids.to(gpu_device)).float().cpu()

    assert replaced == 2
    assert not any(type(m) is torch.nn.Linear for m in model.modules())
    assert all(p.device.type == "cuda" for p in model.parameters())
    assert ((out - ref).norm() / ref.norm()).item() < max_rel_err


@pytest.mark.gpu
@pytest.mark.slow
def test_real_encoder_8bit_matches_bf16(gpu_device, monkeypatch):
    """The 8-bit GPU encoder gives embeddings within cosine 0.99 of the bf16 CPU one (measured 0.998)."""
    from ardy.model.llm2vec.llm2vec_wrapper import LLM2VecEncoder
    from ardy.model.load_model import TEXT_ENCODER_PRESETS

    kwargs = dict(TEXT_ENCODER_PRESETS["llm2vec"]["kwargs"])
    prompts = ["a person walks forward and waves", "someone jumps over an obstacle"]
    try:
        monkeypatch.setenv("TEXT_ENCODER_DEVICE", "cpu")
        monkeypatch.delenv("TEXT_ENCODER_QUANT", raising=False)
        reference = LLM2VecEncoder(**kwargs)
    except OSError as error:  # weights not downloaded / no Hugging Face access
        pytest.skip(f"text encoder weights unavailable: {error}")
    ref = reference(prompts)[0].float().cpu()
    del reference

    monkeypatch.setenv("TEXT_ENCODER_DEVICE", gpu_device)
    monkeypatch.setenv("TEXT_ENCODER_QUANT", "8bit")
    out = LLM2VecEncoder(**kwargs)(prompts)[0].float().cpu()

    cosine = torch.nn.functional.cosine_similarity(out.flatten(1), ref.flatten(1))
    assert cosine.min().item() > 0.99, cosine.tolist()
