# Added for the ROCm port (Apache-2.0); see NOTICE-ROCm.md.
"""Optional 8-bit / 4-bit text encoder, so Llama-3-8B fits on a 16 GB GPU next to the motion model.

Set TEXT_ENCODER_QUANT=8bit (about 7.5 GiB of VRAM) or 4bit (about 4.3 GiB, NF4) together with a GPU
TEXT_ENCODER_DEVICE. The model is loaded and its LoRA adapters merged at full precision first, then
each nn.Linear is replaced by a bitsandbytes layer as it moves to the GPU. Needs bitsandbytes >= 0.51,
whose Windows wheel ships the ROCm 7.2 library.
"""

import torch

_ALIASES = {"8bit": "8bit", "int8": "8bit", "4bit": "4bit", "nf4": "4bit"}
_OFF = {"", "none", "off", "0", "false"}


def parse_quant(value: str | None) -> str | None:
    """Normalise a TEXT_ENCODER_QUANT value to "8bit", "4bit" or None (no quantization)."""
    if value is None or value.strip().lower() in _OFF:
        return None
    key = value.strip().lower()
    if key not in _ALIASES:
        raise ValueError(f"Unknown TEXT_ENCODER_QUANT={value!r}. Use 8bit, 4bit or none.")
    return _ALIASES[key]


def _quantized_copy(linear: torch.nn.Linear, mode: str, device: str, compute_dtype: torch.dtype):
    import bitsandbytes as bnb

    has_bias = linear.bias is not None
    if mode == "8bit":
        layer = bnb.nn.Linear8bitLt(
            linear.in_features, linear.out_features, bias=has_bias, has_fp16_weights=False, device="meta"
        )
        layer.weight = bnb.nn.Int8Params(linear.weight.data, requires_grad=False, has_fp16_weights=False)
    else:
        layer = bnb.nn.Linear4bit(
            linear.in_features,
            linear.out_features,
            bias=has_bias,
            compute_dtype=compute_dtype,
            quant_type="nf4",
            device="meta",
        )
        layer.weight = bnb.nn.Params4bit(linear.weight.data, requires_grad=False, quant_type="nf4")
    if has_bias:
        layer.bias = torch.nn.Parameter(linear.bias.data, requires_grad=False)
    return layer.to(device)  # quantizes the weights


def quantize_linears(module: torch.nn.Module, mode: str, device: str, compute_dtype: torch.dtype) -> int:
    """Replace every nn.Linear in `module` with a quantized layer on `device`, move the rest there too.

    Layers are converted one at a time, so the GPU never holds the full-precision model. Returns how many
    linear layers were replaced.
    """
    replaced = 0

    def swap(parent: torch.nn.Module) -> None:
        nonlocal replaced
        for name, child in list(parent.named_children()):
            if type(child) is torch.nn.Linear:
                setattr(parent, name, _quantized_copy(child, mode, device, compute_dtype))
                replaced += 1
            else:
                swap(child)

    with torch.no_grad():
        swap(module)
    module.to(device)
    return replaced
