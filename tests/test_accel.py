"""The demo's Acceleration dropdown and what happens when an acceleration fails to start."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "interactive_demo" / "accel.py"
# Imported by file name: the interactive_demo package itself needs viser and sets up the demo on import.
spec = importlib.util.spec_from_file_location("accel", SCRIPT)
accel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(accel)

UPSTREAM = ["None", "ONNX-TRT (fp16)", "ONNX-TRT (fp32)", "torch.compile"]


def test_options():
    assert accel.acceleration_options(rocm=False, triton=False) == UPSTREAM
    assert accel.acceleration_options(rocm=True, triton=False) == ["None"]
    assert accel.acceleration_options(rocm=True, triton=True) == ["None", "torch.compile"]


def test_initial():
    assert accel.initial_acceleration(True, rocm=False) == "ONNX-TRT (fp16)"
    assert accel.initial_acceleration(True, rocm=True) == "None"
    assert accel.initial_acceleration(False, rocm=False) == "None"


def test_failed_acceleration_restores_model():
    """A failure halfway must leave the plain model generating, including the decoder."""
    model = SimpleNamespace(denoiser="plain denoiser", autoencoder="plain autoencoder")
    model.set_autoencoder = lambda value: setattr(model, "autoencoder", value)

    with pytest.raises(RuntimeError, match="no triton"):
        with accel.restore_on_failure(model):
            model.denoiser = "compiled"
            model.set_autoencoder("engine")
            raise RuntimeError("no triton")

    assert (model.denoiser, model.autoencoder) == ("plain denoiser", "plain autoencoder")


def test_successful_acceleration_is_kept():
    model = SimpleNamespace(denoiser="plain", autoencoder="plain")
    with accel.restore_on_failure(model):
        model.denoiser = "compiled"
    assert model.denoiser == "compiled"


def encoder(device="cuda", dtype=torch.bfloat16, quant=None):
    return SimpleNamespace(_device=device, _dtype=dtype, quant=quant)


ALL_ENCODER_OPTIONS = ["cuda / bfloat16", "cuda / float32", "cpu / bfloat16", "cpu / float32"]


@pytest.mark.parametrize(
    "current, initial",
    [
        (encoder("cpu"), "cpu / bfloat16"),
        (encoder(torch.device("cuda", 0)), "cuda / bfloat16"),
        (encoder("cpu", torch.float32), "cpu / float32"),
        (None, "cuda / bfloat16"),
    ],
)
def test_text_encoder_choices_show_where_it_really_is(current, initial):
    assert accel.text_encoder_choices(current, has_gpu=True) == (ALL_ENCODER_OPTIONS, initial)


def test_text_encoder_choices_without_gpu_or_encoder():
    assert accel.text_encoder_choices(None, has_gpu=False) == (ALL_ENCODER_OPTIONS, "cpu / bfloat16")


def test_quantized_text_encoder_has_one_choice():
    assert accel.text_encoder_choices(encoder(quant="8bit"), has_gpu=True) == (["cuda / 8bit"], "cuda / 8bit")
