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

FP16 = "Half precision (fp16)"
UPSTREAM = ["None", "ONNX-TRT (fp16)", "ONNX-TRT (fp32)", "torch.compile"]


def test_options():
    assert accel.acceleration_options(rocm=False, triton=False) == UPSTREAM
    assert accel.acceleration_options(rocm=True, triton=False) == ["None", FP16]
    assert accel.acceleration_options(rocm=True, triton=True) == ["None", FP16, "torch.compile"]


def test_initial():
    assert accel.initial_acceleration(True, rocm=False) == "ONNX-TRT (fp16)"
    assert accel.initial_acceleration(True, rocm=True) == FP16
    assert accel.initial_acceleration(False, rocm=False) == "None"
    assert accel.initial_acceleration(False, rocm=True) == "None"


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


@pytest.mark.parametrize("fps, expected", [(30, (5, 5)), (20, (3, 4))])
def test_replan_frames_cover_a_step_on_rocm(fps, expected):
    """(buffer + 1) frames must last longer than one step (p95 up to 193 ms on an RX 9070) or playback jumps."""
    buffer, trigger = accel.replan_frames(fps, rocm=True, fast=True)
    assert (buffer, trigger) == expected
    assert (buffer + 1) / fps >= 0.2 and trigger >= buffer


def test_replan_frames_unchanged_elsewhere():
    assert accel.replan_frames(30, rocm=False, fast=False) is None


@pytest.mark.parametrize("fps", [20, 30])
def test_replan_frames_cover_a_full_precision_step(fps):
    """Full precision took up to 660 ms with a long history; the trigger must rise with the buffer."""
    buffer, trigger = accel.replan_frames(fps, rocm=True, fast=False)
    assert (buffer + 1) / fps >= 0.7 and trigger >= buffer


def test_onnx_is_offered_on_rocm_when_installed():
    assert accel.acceleration_options(rocm=True, triton=False, onnx=True) == ["None", FP16, accel.ONNX_RUNTIME]
    assert accel.acceleration_options(rocm=False, triton=False, onnx=True) == UPSTREAM
