"""Frozen YingMusic-SVC utilities and explicit semitone scoring."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "checkpoints/YingMusic-SVC/YingMusic-SVC-full.pt"
CONFIG = ROOT / "configs/YingMusic-SVC.yml"
SELECTION = ROOT / "experiments/energy_adapter/outputs/m4_energy_v1/evaluation/disjoint/examples.json"
DEFAULT_RUN = HERE / "outputs/nus20_v1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "checkpoints/hf_cache"))
os.environ.setdefault("TQDM_DISABLE", "1")
sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf
import torch
import torchaudio


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def shift_f0(f0, semitones):
    """Transpose only voiced F0. Zero/unvoiced values are preserved exactly."""
    if not np.isfinite(semitones):
        raise ValueError("Semitone offset must be finite")
    out = f0.clone()
    voiced = out > 1
    out[voiced] *= 2 ** (float(semitones) / 12)
    return out


def pitch_metrics(reference, observed):
    """No octave correction or DTW; missing output frames count as unvoiced."""
    reference = np.asarray(reference, dtype="float64").reshape(-1)
    observed = np.asarray(observed, dtype="float64").reshape(-1)
    if not len(reference) or not np.isfinite(reference).all() or not np.isfinite(observed).all():
        raise ValueError("Invalid F0")
    aligned = np.zeros_like(reference)
    n = min(len(reference), len(observed))
    aligned[:n] = observed[:n]
    vr, vo = reference > 1, aligned > 1
    both = vr & vo
    signed = 1200 * np.log2(aligned[both] / reference[both])
    return {
        "acc50": float(np.sum(np.abs(signed) <= 50) / vr.sum()) if vr.any() else None,
        "mae_cent": float(np.mean(np.abs(signed))) if both.any() else None,
        "median_bias_cent": float(np.median(signed)) if both.any() else None,
        "voiced_coverage": float(np.sum(both) / vr.sum()) if vr.any() else None,
        "voicing_false_alarm": float(np.sum(~vr & vo) / np.sum(~vr)) if np.any(~vr) else None,
        "reference_voiced_frames": int(vr.sum()), "both_voiced_frames": int(both.sum()),
        "reference_frames": len(reference), "observed_frames": len(observed),
    }


def read_excerpt(path, start, seconds):
    with sf.SoundFile(str(path)) as f:
        if start < 0 or start + seconds > len(f) / f.samplerate + 0.02:
            raise ValueError(f"Invalid excerpt bounds: {path}")
        f.seek(round(start * f.samplerate))
        wave = f.read(round(seconds * f.samplerate), dtype="float32", always_2d=True).mean(1)
        sr = f.samplerate
    wave = torch.from_numpy(wave)
    if sr != 44100:
        wave = torchaudio.functional.resample(wave, sr, 44100)
    if wave.numel() < 2048 or not torch.isfinite(wave).all():
        raise ValueError(f"Invalid audio: {path}")
    return wave


def load_bundle(device):
    from types import SimpleNamespace
    from transformers.utils import logging
    logging.set_verbosity_error()
    from my_inference import load_models_api
    bundle = load_models_api(SimpleNamespace(checkpoint=str(CHECKPOINT), config=str(CONFIG)), device=device)
    for model in bundle[0].values():
        model.eval().requires_grad_(False)
    weights = torch.load(CHECKPOINT, map_location="cpu", weights_only=True, mmap=True)
    for name, model in bundle[0].items():
        state = {key.removeprefix("module."): value for key, value in weights["net"][name].items()}
        for key, parameter in model.named_parameters():
            if key not in state or state[key].shape != parameter.shape:
                raise ValueError(f"Missing/mismatched parameter {name}.{key}")
    return bundle


@torch.no_grad()
def extract(wave, bundle, device):
    _, semantic, f0, _, camp, mel_fn, _ = bundle
    wave = wave[None].to(device)
    w16 = torchaudio.functional.resample(wave, 44100, 16000)
    fbank = torchaudio.compliance.kaldi.fbank(w16, num_mel_bins=80, dither=0, sample_frequency=16000)
    style = camp((fbank - fbank.mean(0, keepdim=True))[None])
    return {"wave": wave, "mel": mel_fn(wave), "semantic": semantic(w16),
            "f0": torch.from_numpy(f0(w16[0], thred=0.03)).float().to(device)[None], "style": style}


@torch.no_grad()
def pitch(wave, bundle):
    w16 = torchaudio.functional.resample(wave.reshape(1, -1), 44100, 16000)
    return np.asarray(bundle[2](w16[0], thred=0.03), dtype="float32")


@torch.no_grad()
def speaker_embedding(wave, bundle):
    w16 = torchaudio.functional.resample(wave.reshape(1, -1), 44100, 16000)
    bank = torchaudio.compliance.kaldi.fbank(w16, num_mel_bins=80, dither=0, sample_frequency=16000)
    return bundle[4]((bank - bank.mean(0, keepdim=True))[None])


def energy_db(wave):
    wave = wave.float().flatten()
    padded = torch.nn.functional.pad(wave[None, None], (768, 768), mode="reflect")[0, 0]
    return 10 * torch.log10(padded.unfold(0, 2048, 512).square().mean(-1).clamp_min(1e-12))
