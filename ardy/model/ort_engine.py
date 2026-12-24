# SPDX-License-Identifier: Apache-2.0
# Part of the ardy-rocm project (unofficial ROCm port; not affiliated with NVIDIA or AMD).
"""ONNX Runtime as the engine under the TRT wrappers, for GPUs without TensorRT (DirectML on Windows)."""

import importlib.util
import threading

import numpy as np
import torch

from .trt import TRTAutoencoder, TRTCFGDenoiser, TRTDecoder

DML = "DmlExecutionProvider"
# DirectML numbers adapters itself and ignores HIP_VISIBLE_DEVICES; without this it could pick an integrated GPU.
_PROVIDER_OPTIONS = {DML: {"performance_preference": "high_performance", "device_filter": "gpu"}}


def has_directml() -> bool:
    """Both packages are needed: onnx to export the models, ONNX Runtime with DirectML to run them."""
    if importlib.util.find_spec("onnx") is None or importlib.util.find_spec("onnxruntime") is None:
        return False
    try:
        import onnxruntime

        return DML in onnxruntime.get_available_providers()
    except Exception as error:  # e.g. a folder left by an uninstall, or a DLL that does not load
        print(f"ONNX Runtime is installed but not usable: {error}")
        return False


def _to_numpy(tensors: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    """Copy tensors to system memory, which ROCm and DirectX have to go through to exchange data here.

    One combined copy per dtype: each copy waits for the GPU, which costs more than the data itself.
    """
    arrays = {}
    for dtype in {t.dtype for t in tensors.values()}:
        group = {name: t.detach() for name, t in tensors.items() if t.dtype == dtype}
        flat = torch.cat([t.reshape(-1) for t in group.values()]).cpu().numpy()
        ends = np.cumsum([t.numel() for t in group.values()])[:-1]
        for (name, t), part in zip(group.items(), np.split(flat, ends)):
            arrays[name] = part.reshape(t.shape)
    return arrays


class OrtEngine:
    """Runs an ONNX file behind the part of TRTEngine's interface that the TRT wrappers use."""

    def __init__(self, onnx_path: str, provider: str = DML) -> None:
        import onnxruntime as ort

        if provider not in ort.get_available_providers():
            raise RuntimeError(f"ONNX Runtime has no {provider}; available: {ort.get_available_providers()}")
        options = ort.SessionOptions()
        options.enable_mem_pattern = False  # required by DirectML, as is sequential execution
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.log_severity_level = 3  # hide the notice that small shape operations run on the CPU
        self._session = ort.InferenceSession(
            str(onnx_path), options, providers=[(provider, _PROVIDER_OPTIONS.get(provider, {}))]
        )
        self.active_provider = self._session.get_providers()[0]
        if self.active_provider != provider:
            raise RuntimeError(f"ONNX Runtime could not start {provider} and fell back to {self.active_provider}")
        self._session.disable_fallback()  # otherwise a GPU failure in run() moves the session to the CPU for good
        self._input_names = [i.name for i in self._session.get_inputs()]
        self.output_names = [o.name for o in self._session.get_outputs()]
        self._lock = threading.Lock()  # a DirectML session must not run on two threads at once

    def infer(self, output_shapes=None, **inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Outputs by name, on the inputs' device. ``output_shapes`` is only there to match TRTEngine."""
        device = next(iter(inputs.values())).device
        feed = _to_numpy({name: inputs[name] for name in self._input_names})
        with self._lock:
            outputs = self._session.run(self.output_names, feed)
        return {name: torch.from_numpy(value).to(device) for name, value in zip(self.output_names, outputs)}


class SizedDenoiser(torch.nn.Module):
    """Denoiser engines of several window sizes; each call uses the smallest one that fits.

    An engine always computes its full window, and playback mostly needs far less than the longest one.
    """

    def __init__(self, engines: dict[int, torch.nn.Module], denoiser: torch.nn.Module) -> None:
        super().__init__()
        self._sizes = sorted(engines)
        self._engines = torch.nn.ModuleList(engines[size] for size in self._sizes)
        self.model = denoiser

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("model"), name)

    def forward(self, cfg_weight_text, cfg_weight_cstr, token_seq_t, *args, **kwargs):
        tokens = token_seq_t.shape[1]
        index = next((i for i, size in enumerate(self._sizes) if tokens <= size), -1)  # too long: the largest raises
        return self._engines[index](cfg_weight_text, cfg_weight_cstr, token_seq_t, *args, **kwargs)


def use_onnx_runtime(model, denoiser_onnx: dict[int, str], decoder_onnx: str) -> None:
    """Swap the denoiser and decoder for ONNX Runtime engines; if any fails to load, neither is changed.

    ``denoiser_onnx`` maps window sizes in tokens to files; the decoder's window is the largest of them.
    """
    engines = {size: OrtEngine(path) for size, path in denoiser_onnx.items()}
    decoder_engine = OrtEngine(decoder_onnx)
    patch = model.num_frames_per_token
    denoisers = {
        size: TRTCFGDenoiser(engine, model.denoiser, patch, size, num_text_tokens=1) for size, engine in engines.items()
    }
    decoder = TRTDecoder(decoder_engine, num_tokens=max(denoiser_onnx), num_frames_per_token=patch)
    denoiser = SizedDenoiser(denoisers, model.denoiser)
    autoencoder = TRTAutoencoder(decoder, model.autoencoder)
    model.denoiser = denoiser
    model.set_autoencoder(autoencoder)
