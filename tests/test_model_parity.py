"""The real Ardy models must agree between CPU and GPU (downloads about 0.7 GB per model on first run).

The text encoder is replaced by synthetic features, so the 8B Llama encoder is not needed here.
"""

import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.slow]
TEXT_DIM = 4096  # LLM2Vec-Llama-3-8B hidden size
STEPS = 10


@pytest.fixture(scope="module", params=["core", "soma"])
def models(request):
    """(cpu_model, gpu_model). Only a failed download skips; GPU errors must fail the test."""
    from ardy.model import load_model

    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    try:
        cpu = load_model(request.param, device="cpu", text_encoder=False)
    except OSError as error:
        pytest.skip(f"cannot load {request.param}: {error}")
    gpu = load_model(request.param, device="cuda:0", text_encoder=False)
    assert next(gpu.denoiser.parameters()).device.type == "cuda"
    return cpu, gpu


def step_inputs(model, device):
    """A full window: 2 history tokens, one horizon, 1 future token, with random root/body observations."""
    gen = torch.Generator().manual_seed(0)
    nfpt = model.num_frames_per_token
    counts = (2, model.gen_horizon_len // nfpt, 1)
    tokens = sum(counts)
    spans = [(0, counts[0]), (counts[0], counts[0] + counts[1]), (counts[0] + counts[1], tokens)]
    token_masks = []
    for start, end in spans:
        mask = torch.zeros(1, tokens, dtype=torch.bool)
        mask[:, start:end] = True
        token_masks.append(mask)
    frame_masks = [m.repeat_interleave(nfpt, dim=1) for m in token_masks]
    inner = model.denoiser.model
    dim = inner.nframe_root_dim + inner.latent_embedding_dim
    rep_dim = model.motion_rep.motion_rep_dim
    motion_mask = frame_masks[2][..., None].float().expand(-1, -1, rep_dim).contiguous()
    names = ("history", "generation", "future")
    inputs = {
        "x": torch.randn(1, tokens, dim, generator=gen),
        "text_feat": torch.randn(1, 1, TEXT_DIM, generator=gen),
        "text_pad_mask": torch.ones(1, 1, dtype=torch.bool),
        "t": torch.tensor([STEPS - 1]),
        "first_heading_angle": torch.zeros(1),
        "motion_mask": motion_mask,
        "observed_motion": torch.randn(1, tokens * nfpt, rep_dim, generator=gen) * motion_mask,
        "num_denoising_steps": torch.tensor([STEPS]),
    }
    for name, count, tmask, fmask in zip(names, counts, token_masks, frame_masks):
        inputs[f"{name}_len"] = torch.tensor([count * nfpt])
        inputs[f"{name}_token_mask"] = tmask
        inputs[f"{name}_mask"] = fmask
    return {k: v.to(device) for k, v in inputs.items()} | {"cfg_weight": (2.0, 2.0)}


def test_denoiser_single_step(models):
    cpu, gpu = models
    cpu_out = cpu.denoising_step(**step_inputs(cpu, "cpu"))
    gpu_out = gpu.denoising_step(**step_inputs(gpu, "cuda:0"))
    assert torch.isfinite(gpu_out).all()
    torch.testing.assert_close(gpu_out.cpu(), cpu_out, atol=2e-3, rtol=2e-3)


def decode(model, device, latents, cond, fast_path):
    """Decode with PyTorch's combined transformer fast path on or off."""
    previous = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(fast_path)
    try:
        with torch.no_grad():
            pad_mask = torch.ones(1, cond.shape[1], dtype=torch.bool, device=device)
            out = model.autoencoder.detokenize(latents.to(device), cond.to(device), pad_mask)
        return {key: value.cpu() for key, value in out.items()}
    finally:
        torch.backends.mha.set_fastpath_enabled(previous)


@pytest.mark.parametrize("fast_path", [False, True])
def test_tokenizer_decode(models, monkeypatch, fast_path):
    """On a GPU, PyTorch's fast path (used by default) computes GELU with the tanh approximation; the CPU never does.

    The CPU reference therefore uses the same formula, so that a real numerical error is not hidden by the
    difference between the two formulas (up to 0.09 on the raw decoder output).
    """
    cpu, gpu = models
    ae, frames = cpu.autoencoder, cpu.gen_horizon_len
    gen = torch.Generator().manual_seed(1)
    latents = torch.randn(1, frames // cpu.num_frames_per_token, ae._latent_embedding_dim, generator=gen)
    cond = torch.randn(1, frames, ae.decoder._external_cond_dim, generator=gen)
    with torch.no_grad():
        latents = ae.requantize(latents)  # values between two grid points could round differently

    gpu_out = decode(gpu, "cuda:0", latents, cond, fast_path)
    if fast_path:
        for layer in ae.decoder.seqTransEncoder.layers:
            monkeypatch.setattr(layer, "activation", lambda x: torch.nn.functional.gelu(x, approximate="tanh"))
    cpu_out = decode(cpu, "cpu", latents, cond, fast_path=False)

    assert cpu_out.keys() == gpu_out.keys()
    for key in cpu_out:
        torch.testing.assert_close(gpu_out[key], cpu_out[key], atol=2e-3, rtol=2e-3)


def generate(model, monkeypatch, seed=3):
    """One autoregressive step from the same noise on any device; returns joint positions."""
    real_randn = torch.randn

    def cpu_randn(*args, device=None, **kwargs):
        return real_randn(*args, **kwargs).to(device or "cpu")

    text = real_randn(1, 1, TEXT_DIM, generator=torch.Generator().manual_seed(seed + 100)).to(model.device)
    with monkeypatch.context() as patch, torch.no_grad():
        patch.setattr(torch, "randn", cpu_randn)
        torch.manual_seed(seed)
        motion = model.autoregressive_step(
            num_frames=model.gen_horizon_len,
            num_denoising_steps=STEPS,
            motion_mask=None,
            observed_motion=None,
            cfg_weight=(2.0, 2.0),
            text_feat=text,
            text_pad_mask=torch.ones(1, 1, dtype=torch.bool, device=model.device),
        )
        return model.motion_rep.inverse(motion, is_normalized=True)["posed_joints"].cpu()


def test_generated_step_parity(models, monkeypatch):
    cpu_joints, gpu_joints = (generate(m, monkeypatch) for m in models)
    assert torch.isfinite(gpu_joints).all()
    error = (cpu_joints - gpu_joints).norm(dim=-1).mean().item()
    assert error < 0.01, f"mean joint difference {error:.4f} m"


def test_half_precision_step_parity(models, monkeypatch):
    """The demo's default on ROCm. Averaged over seeds: the odd sample settles on a slightly different motion."""
    from ardy.model.precision import use_half_precision_transformers

    gpu = models[1]
    blocks = (gpu.denoiser.model.root_model, gpu.denoiser.model.body_model)
    originals = [b.seqTransEncoder for b in blocks]
    seeds = range(8)
    full = [generate(gpu, monkeypatch, seed) for seed in seeds]
    try:
        use_half_precision_transformers(gpu)
        half = [generate(gpu, monkeypatch, seed) for seed in seeds]
    finally:
        for block, original in zip(blocks, originals):
            block.seqTransEncoder = original
    assert all(torch.isfinite(joints).all() for joints in half)
    errors = [(a - b).norm(dim=-1).mean().item() for a, b in zip(full, half)]
    assert sum(errors) / len(errors) < 0.01, f"mean joint difference per seed (m): {errors}"
