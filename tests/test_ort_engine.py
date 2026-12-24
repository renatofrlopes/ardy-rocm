"""ONNX Runtime engines (ardy/model/ort_engine.py) and the wrappers that use them."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ort = pytest.importorskip("onnxruntime")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from ardy.model import ort_engine  # noqa: E402
from ardy.model.ort_engine import OrtEngine  # noqa: E402
from ardy.model.trt import TRTDecoder  # noqa: E402

CPU = "CPUExecutionProvider"
TEXT_DIM = 4096


class TwoOutputs(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 3)

    def forward(self, x, unused):
        return self.linear(x), x.sum(-1, keepdim=True)


@pytest.fixture
def tiny(tmp_path):
    pytest.importorskip("onnx")
    module, x = TwoOutputs().eval(), torch.randn(1, 5, 4)
    path = tmp_path / "tiny.onnx"
    names = {"input_names": ["x", "unused"], "output_names": ["zebra", "apple"]}
    torch.onnx.export(module, (x, torch.zeros(1)), str(path), dynamo=False, **names)
    return module, x, path


def test_infer_matches_torch(tiny):
    module, x, path = tiny
    engine = OrtEngine(str(path), provider=CPU)
    # The wrappers pass every input; the exporter drops those the model does not use.
    out = engine.infer(x=x, unused=torch.zeros(1))
    assert engine.output_names == list(out) == ["zebra", "apple"]
    for got, expected in zip(out.values(), module(x, None)):
        torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


def test_inputs_survive_the_combined_copy():
    tensors = {"a": torch.randn(2, 3), "n": torch.tensor([7]), "b": torch.randn(1), "m": torch.arange(4).view(2, 2)}
    arrays = ort_engine._to_numpy(tensors)
    assert arrays.keys() == tensors.keys()
    for name, tensor in tensors.items():
        assert arrays[name].shape == tuple(tensor.shape)
        torch.testing.assert_close(torch.from_numpy(arrays[name]), tensor, atol=0, rtol=0)


def test_missing_provider_raises(tiny):
    with pytest.raises(RuntimeError, match="NoSuchExecutionProvider"):
        OrtEngine(str(tiny[2]), provider="NoSuchExecutionProvider")


def test_silent_cpu_fallback_raises(tiny, monkeypatch):
    """ONNX Runtime only warns when a GPU provider fails to start, then runs on the CPU."""
    monkeypatch.setattr(ort, "get_available_providers", lambda: [ort_engine.DML, CPU])
    real = ort.InferenceSession
    monkeypatch.setattr(ort, "InferenceSession", lambda path, options, providers: real(path, options, providers=[CPU]))
    with pytest.raises(RuntimeError, match=CPU):
        OrtEngine(str(tiny[2]))


def test_wrappers_accept_engine_object():
    class FakeEngine:
        output_names = ["root", "body"]

        def infer(self, output_shapes=None, **inputs):
            self.shapes = {name: tuple(t.shape) for name, t in inputs.items()}
            frames = inputs["motion_pad_mask"].shape[1]
            return {"root": torch.ones(1, frames, 5), "body": torch.zeros(1, frames, 7)}

    engine = FakeEngine()
    decoder = TRTDecoder(engine, num_tokens=8, num_frames_per_token=4)
    root, body = decoder(torch.randn(1, 3, 6), torch.randn(1, 12, 2), torch.ones(1, 12))
    assert engine.shapes == {"latent_tokens": (1, 8, 6), "external_cond": (1, 32, 2), "motion_pad_mask": (1, 32)}
    assert (root.shape, body.shape) == ((1, 12, 5), (1, 12, 7))


def test_failed_onnx_restores_model(monkeypatch):
    """When the decoder engine fails to load, nothing on the model may have changed."""

    class Model:
        num_frames_per_token = 4
        denoiser, autoencoder = object(), object()

        def set_autoencoder(self, autoencoder):
            self.autoencoder = autoencoder

    def load(path, *args, **kwargs):
        if "decoder" in path:
            raise RuntimeError("broken file")

    monkeypatch.setattr(ort_engine, "OrtEngine", load)
    model = Model()
    before = model.denoiser, model.autoencoder
    with pytest.raises(RuntimeError, match="broken file"):
        ort_engine.use_onnx_runtime(model, {8: "denoiser.onnx"}, "decoder.onnx")
    assert (model.denoiser, model.autoencoder) == before


def test_smallest_engine_that_fits_is_used():
    """Every call costs as much as the engine's full window, so short windows get their own engine."""

    class Engine(torch.nn.Module):
        def __init__(self, tokens):
            super().__init__()
            self.tokens = tokens

        def forward(self, weight_text, weight_cstr, x, *rest):
            return self.tokens

    denoiser = ort_engine.SizedDenoiser({75: Engine(75), 16: Engine(16)}, torch.nn.Identity())
    assert [denoiser(None, None, torch.zeros(1, n, 2)) for n in (3, 16, 17, 75, 80)] == [16, 16, 75, 75, 75]


def test_interrupted_export_leaves_no_cached_file(tmp_path, monkeypatch):
    """A half-written file under the final name would break every later start."""
    import export_onnx
    import ort_models

    def fail(denoiser, cfg, path, num_tokens):
        Path(path).write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(export_onnx, "export_denoiser_onnx", fail)
    model = SimpleNamespace(denoiser=None, autoencoder=None, gen_horizon_len=8, num_frames_per_token=4)
    with pytest.raises(KeyboardInterrupt):
        ort_models.ensure_ort_models(model, {}, str(tmp_path), 8)
    assert not list(tmp_path.glob("*.onnx"))


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("name", ["core", "soma"])
def test_real_engines_match_pytorch(name, tmp_path, monkeypatch, gpu_device):
    from export_onnx import make_decoder_dummy_inputs, make_denoiser_dummy_inputs
    from ort_models import ensure_ort_models
    from test_model_parity import generate

    from ardy.model import load_model

    if ort_engine.DML not in ort.get_available_providers():
        pytest.skip("onnxruntime-directml is not installed")
    model, cfg = load_model(name, device=gpu_device, text_encoder=False, return_config=True)
    tokens = int(10 * model.motion_rep.fps) // model.num_frames_per_token
    torch.manual_seed(0)
    den_in = make_denoiser_dummy_inputs(model.denoiser, tokens)
    dec_in = make_decoder_dummy_inputs(model.autoencoder, tokens)
    dec_in["latent_tokens"] = model.autoencoder.requantize(dec_in["latent_tokens"])
    dec_in["motion_pad_mask"] = dec_in["motion_pad_mask"] > 0.5
    # The exported graph uses the exact GELU, PyTorch's GPU fast path an approximation (see test_model_parity.py).
    previous = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.no_grad():
            den_ref, dec_ref = model.denoiser(*den_in.values()), model.autoencoder.detokenize(*dec_in.values())
        joints_ref = [generate(model, monkeypatch, seed) for seed in range(3)]
    finally:
        torch.backends.mha.set_fastpath_enabled(previous)

    paths = ensure_ort_models(model, cfg, str(tmp_path), tokens)
    assert len(paths[0]) == 2
    ort_engine.use_onnx_runtime(model, *paths)
    with torch.no_grad():
        den, dec = model.denoiser(*den_in.values()), model.autoencoder.detokenize(*dec_in.values())
    assert den.device == den_ref.device
    torch.testing.assert_close(den, den_ref, atol=0.01, rtol=2e-3)
    assert dec.keys() == dec_ref.keys()
    for key in dec_ref:
        torch.testing.assert_close(dec[key], dec_ref[key], atol=0.01, rtol=2e-3)
    for seed, expected in enumerate(joints_ref):
        error = (generate(model, monkeypatch, seed) - expected).norm(dim=-1).mean().item()
        assert error < 0.01, f"seed {seed}: mean joint difference {error:.4f} m"
