"""Where the text encoder runs, and which cached embeddings it may reuse."""

import sys
from pathlib import Path

import pytest
import torch

from ardy.model import load_model as _  # noqa: F401  (package import installs compat stubs)
from ardy.model.llm2vec.llm2vec_wrapper import LLM2VecEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import importlib  # noqa: E402

load_model_module = importlib.import_module("ardy.model.load_model")
# Imported by file name: the interactive_demo package itself needs viser and a browser-facing setup.
spec = importlib.util.spec_from_file_location(
    "embedding_cache", Path(__file__).resolve().parents[1] / "scripts" / "interactive_demo" / "embedding_cache.py"
)
embedding_cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(embedding_cache)


class FakeEncoder:
    def __init__(self, quant=None):
        self.moves, self.quant, self.calls = [], quant, 0

    def to(self, device=None, dtype=None):
        self.moves.append(str(device))
        return self

    def __call__(self, texts):
        self.calls += 1
        return torch.ones(len(texts), 1, 4), [1] * len(texts)


@pytest.fixture
def fake_local(monkeypatch):
    encoder = FakeEncoder()
    monkeypatch.setattr(load_model_module, "instantiate_from_dict", lambda conf, **kw: encoder)
    monkeypatch.delenv("TEXT_ENCODER_DEVICE", raising=False)
    return encoder


def test_env_device_wins(fake_local, monkeypatch):
    """Otherwise a 14 GB encoder meant for the CPU is moved onto the GPU and runs it out of memory."""
    monkeypatch.setenv("TEXT_ENCODER_DEVICE", "cpu")
    load_model_module.load_text_encoder(mode="local", device="cuda")
    assert fake_local.moves == ["cpu"]


def test_without_env_device_is_unchanged(fake_local):
    load_model_module.load_text_encoder(mode="local", device="cuda")
    assert fake_local.moves == ["cuda"]


def quantized_encoder():
    encoder = LLM2VecEncoder.__new__(LLM2VecEncoder)
    encoder.model = torch.nn.Linear(2, 2)
    encoder.quant, encoder._device = "8bit", "cuda"
    return encoder


@pytest.mark.parametrize("device", [None, "cuda", "cuda:0", torch.device("cuda", 0)])
def test_quantized_to_same_device_is_noop(device):
    encoder = quantized_encoder()
    assert encoder.to(device=device, dtype=torch.float32) is encoder
    assert encoder.model.weight.device.type == "cpu"  # untouched
    assert encoder._device == "cuda"


def test_quantized_to_cpu_is_refused():
    encoder = quantized_encoder()
    with pytest.raises(ValueError, match="TEXT_ENCODER_QUANT"):
        encoder.to(device="cpu")
    assert encoder._device == "cuda"


def test_cache_key_unchanged_without_namespace(tmp_path):
    import hashlib

    cache = embedding_cache.EmbeddingCache(cache_dir=str(tmp_path))
    assert cache._make_key("walk") == hashlib.sha256(b"walk").hexdigest()


def test_cache_key_differs_by_namespace(tmp_path):
    keys = {embedding_cache.EmbeddingCache(str(tmp_path), namespace=n)._make_key("walk") for n in ("", "8bit", "4bit")}
    assert len(keys) == 3


def test_quantized_encoder_does_not_reuse_full_precision_embeddings(tmp_path):
    full, quantized = FakeEncoder(), FakeEncoder(quant="8bit")
    embedding_cache.CachedTextEncoder(full, cache_dir=str(tmp_path))(["walk"])
    embedding_cache.CachedTextEncoder(quantized, cache_dir=str(tmp_path))(["walk"])
    assert (full.calls, quantized.calls) == (1, 1)
