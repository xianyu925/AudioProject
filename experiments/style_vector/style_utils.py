"""Utilities isolated from the existing demo and earlier experiments."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = HERE / "outputs/gtsinger_breathy_v1"
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".cache/style_vector/numba"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/style_vector/matplotlib"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "checkpoints/hf_cache"))
sys.path.insert(0, str(ROOT / "experiments/pitch_shift"))
sys.path.insert(0, str(ROOT))
from pitch_utils import (CHECKPOINT, CONFIG, sha256, save_json, seed_all, read_excerpt,
                         load_bundle, extract, pitch, pitch_metrics, speaker_embedding)
import librosa
import numpy as np
import torch
import torchaudio


@torch.no_grad()
def embedding(wave, camp, device):
    wave = wave.reshape(1, -1).to(device)
    bank = torchaudio.compliance.kaldi.fbank(
        torchaudio.functional.resample(wave, 44100, 16000),
        num_mel_bins=80, dither=0, sample_frequency=16000)
    return camp((bank-bank.mean(0, keepdim=True))[None]).float().cpu().reshape(-1)


def acoustic(wave):
    """Energy-invariant spectral diagnostics, not a breathy detector."""
    wave = np.asarray(wave, dtype=np.float64).reshape(-1)
    wave = librosa.resample(wave, orig_sr=44100, target_sr=16000)
    spectrum = np.abs(librosa.stft(wave, n_fft=2048, hop_length=256)) ** 2 + 1e-12
    power = spectrum.sum(0)
    active = power > power.max() * 1e-3
    frequency = librosa.fft_frequencies(sr=16000, n_fft=2048)
    high = (frequency >= 2000) & (frequency <= 7500)
    middle = (frequency >= 500) & (frequency <= 4000)
    normalized = spectrum[:, active] / power[active]
    band = normalized[high]
    flatness = np.exp(np.log(band).mean(0)) / band.mean(0)
    x = np.log2(frequency[middle] / 1000)
    x -= x.mean()
    db = 10 * np.log10(normalized[middle])
    slope = (x[:, None] * db).sum(0) / (x*x).sum()
    return {"highband_flatness": float(np.median(flatness)),
            "highband_power_db": float(np.median(10*np.log10(normalized[high].sum(0)))),
            "spectral_slope_db_oct": float(np.median(slope))}


def inject(base, direction, alpha):
    """Preserve the raw CAMPPlus embedding norm; alpha=0 is exactly identity."""
    if alpha == 0:
        return base.clone()
    edited = base + float(alpha) * direction.to(base)
    return edited * (base.norm(dim=-1, keepdim=True) / edited.norm(dim=-1, keepdim=True).clamp_min(1e-8))


@torch.no_grad()
def condition(feat, style, bundle):
    length = torch.tensor([feat["mel"].shape[-1]], device=style.device)
    cond, _, _, _, _, residual = bundle[0].length_regulator(
        feat["semantic"], ylens=length, f0=feat["f0"], style=style,
        return_style_residual=True)
    return cond, residual


@torch.no_grad()
def generate(source, reference, style, bundle, device, seed, steps=30, cfg=0.7):
    # Keep the natural prompt and its conditioning fixed for all vector edits.
    prompt, prompt_residual = condition(reference, reference["style"], bundle)
    content, source_residual = condition(source, style, bundle)
    cond = torch.cat([prompt, content], 1)
    residual = torch.cat([prompt_residual, source_residual], 1)
    seed_all(seed)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        mel = bundle[0].cfm.inference(cond, torch.tensor([cond.shape[1]], device=device),
            reference["mel"], style, None, steps, inference_cfg_rate=cfg, style_r=residual)
    wave = bundle[3](mel[:, :, reference["mel"].shape[-1]:].float()).reshape(-1)
    if not torch.isfinite(wave).all() or wave.abs().max() == 0:
        raise FloatingPointError("Invalid generated waveform")
    return wave
