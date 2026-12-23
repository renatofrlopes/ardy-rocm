# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for ROCm support by the ardy-rocm project.
"""LLM2Vec encoder wrapper for ARDY text conditioning."""

import os

import numpy as np
import torch

from .llm2vec import LLM2Vec
from .quantize import parse_quant, quantize_linears


def _same_device(a: torch.device | str, b: torch.device | str) -> bool:
    """Compare devices, treating "cuda" and "cuda:0" as the same one."""
    a, b = torch.device(a), torch.device(b)
    return (a.type, a.index or 0) == (b.type, b.index or 0)


class LLM2VecEncoder:
    """LLM2Vec text embeddings."""

    def __init__(
        self,
        base_model_name_or_path: str,
        peft_model_name_or_path: str,
        dtype: str,
        llm_dim: int,
        device: str = "auto",
    ) -> None:
        torch_dtype = getattr(torch, dtype)
        self.llm_dim = llm_dim

        # Optional 8-bit / 4-bit encoder on the GPU. Checked before the slow model load.
        env_device = os.environ.get("TEXT_ENCODER_DEVICE")
        if env_device:
            device = env_device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.quant = parse_quant(os.environ.get("TEXT_ENCODER_QUANT"))
        if self.quant and not str(device).startswith("cuda"):
            raise ValueError(
                f"TEXT_ENCODER_QUANT={self.quant} needs the text encoder on the GPU, "
                f"but TEXT_ENCODER_DEVICE resolves to {device!r}. Set TEXT_ENCODER_DEVICE=cuda."
            )

        cache_dir = os.environ.get("HUGGINGFACE_CACHE_DIR")

        if "TEXT_ENCODERS_DIR" in os.environ:
            base_model_name_or_path = os.path.join(os.environ["TEXT_ENCODERS_DIR"], base_model_name_or_path)
            peft_model_name_or_path = os.path.join(os.environ["TEXT_ENCODERS_DIR"], peft_model_name_or_path)

        self.model = LLM2Vec.from_pretrained(
            base_model_name_or_path=base_model_name_or_path,
            peft_model_name_or_path=peft_model_name_or_path,
            torch_dtype=torch_dtype,
            cache_dir=cache_dir,
        )

        self._device = device
        if self.quant:
            # Merge the supervised LoRA at full precision, then quantize layer by layer onto the GPU.
            if hasattr(self.model.model, "merge_and_unload"):
                self.model.model = self.model.model.merge_and_unload()
            quantize_linears(self.model.model, self.quant, device, torch_dtype)
        elif device is not None:
            self.model = self.model.to(device)

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def to(self, device: torch.device | str | None = None, dtype: torch.dtype | None = None):
        if self.quant:
            # Quantized layers cannot change precision or leave the GPU they were quantized on.
            if device is not None and not _same_device(device, self._device):
                raise ValueError(
                    f"The {self.quant} text encoder cannot be moved from {self._device} to {device}. "
                    "Restart with TEXT_ENCODER_QUANT=none to choose another device."
                )
            return self
        if device is not None and dtype is not None:
            self.model = self.model.to(device=device, dtype=dtype)
        elif device is not None:
            self.model = self.model.to(device)
        elif dtype is not None:
            self.model = self.model.to(dtype=dtype)
        if device is not None:
            self._device = str(device) if not isinstance(device, str) else device
        return self

    def eval(self):
        self.model.eval()
        return self

    def get_device(self):
        return self.model.model.device

    def __call__(self, text: list[str] | str):
        is_string = False
        if isinstance(text, str):
            text = [text]
            is_string = True

        with torch.no_grad():
            encoded_text = self.model.encode(
                text,
                # IMPORTANT: different batch sizes unexpectedly change the output embeddings, so we always set it to 1
                #            here for repeatability no matter how many texts are being encoded. This
                #            is a fundamental issue with transformers, and is especially bad at lower
                #            precisions (https://github.com/huggingface/transformers/issues/25420#issuecomment-1775317535)
                #            note: this is an internal batch size used by llm2vec - the text list can still be of arbitrary length.
                batch_size=1,
                show_progress_bar=False,
                device=self._device,
            )

        assert len(encoded_text.shape)
        assert self.llm_dim == encoded_text.shape[-1]

        encoded_text = encoded_text[:, None]
        lengths = np.ones(len(encoded_text), dtype=int).tolist()

        if is_string:
            encoded_text = encoded_text[0]
            lengths = lengths[0]

        encoded_text = torch.tensor(encoded_text).to(self._device)
        return encoded_text, lengths
