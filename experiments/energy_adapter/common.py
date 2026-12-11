import hashlib
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEFAULT_RUN = HERE / "outputs" / "m4_energy_v1"
CONFIG = ROOT / "configs/YingMusic-SVC.yml"
CHECKPOINT = ROOT / "checkpoints/YingMusic-SVC/YingMusic-SVC-full.pt"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "checkpoints/hf_cache"))
sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf
import torch
import torchaudio
import yaml

from adapter import mel_energy_db


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save_torch(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_backbone(device):
    from modules.commons import build_model, recursive_munch
    config = yaml.safe_load(CONFIG.read_text())
    model = build_model(recursive_munch(config["model_params"]), stage="DiT")
    weights = torch.load(CHECKPOINT, map_location="cpu", weights_only=True, mmap=True)
    for name, module in model.items():
        state = {k.removeprefix("module."): v for k, v in weights["net"][name].items()}
        missing, unexpected = module.load_state_dict(state, strict=False)
        # Some published weights omit non-parameter bookkeeping buffers.
        parameters = dict(module.named_parameters())
        if any(key in parameters for key in missing) or unexpected:
            raise RuntimeError(f"Incompatible checkpoint: {name}: {missing}, {unexpected}")
        module.to(device).eval().requires_grad_(False)
    model.cfm.estimator.setup_caches(max_batch_size=8, max_seq_length=2048)
    return model


def load_bundle(device):
    from transformers.utils import logging
    # The existing closure receives explicitly resampled 16 kHz audio. Avoid
    # repeating its missing-keyword advisory once for every cached recording.
    logging.set_verbosity_error()
    from my_inference import load_models_api
    bundle = load_models_api(SimpleNamespace(checkpoint=str(CHECKPOINT), config=str(CONFIG)), device=device)
    for module in bundle[0].values():
        module.eval().requires_grad_(False)
    return bundle


def read_audio(path, max_seconds=10.0, start_seconds=0.0):
    with sf.SoundFile(str(path)) as f:
        f.seek(min(int(start_seconds * f.samplerate), max(0, len(f) - 1)))
        wav = f.read(int(max_seconds * f.samplerate), dtype="float32", always_2d=True).mean(axis=1)
        sr = f.samplerate
    wave = torch.from_numpy(wav)
    if sr != 44100:
        wave = torchaudio.functional.resample(wave, sr, 44100)
    if wave.numel() < 2048 or not torch.isfinite(wave).all():
        raise ValueError(f"Invalid audio: {path}")
    return wave


@torch.no_grad()
def features(wave, bundle, device, target_style=None, pitch_shift=0):
    model, semantic, f0_fn, _, camp, mel_fn, _ = bundle
    wave = wave.to(device)[None]
    w16 = torchaudio.functional.resample(wave, 44100, 16000)
    sem = semantic(w16)
    f0 = torch.from_numpy(f0_fn(w16[0], thred=0.03)).to(device)[None].float()
    if pitch_shift:
        f0 = f0 * 2 ** (pitch_shift / 12)
    mel = mel_fn(wave.float())
    if target_style is None:
        bank = torchaudio.compliance.kaldi.fbank(w16, num_mel_bins=80, dither=0, sample_frequency=16000)
        bank = bank - bank.mean(0, keepdim=True)
        style = camp(bank[None])
    else:
        style = target_style.to(device)
    mu, _, _, _, _, style_r = model.length_regulator(
        sem, ylens=torch.tensor([mel.shape[-1]], device=device), f0=f0,
        style=style, return_style_residual=True,
    )
    return {
        "mel": mel[0].half().cpu(), "mu": mu[0].half().cpu(),
        "style_r": style_r[0].half().cpu(), "style": style[0].float().cpu(),
        "energy": mel_energy_db(mel[0]).cpu(), "f0": f0[0].cpu(),
        "wave": wave[0].cpu(),
    }


def wave_energy_db(wave, n_fft=2048, hop=512):
    wave = wave.float().reshape(-1)
    padded = torch.nn.functional.pad(wave[None, None], (768, 768), mode="reflect")[0, 0]
    frames = padded.unfold(0, n_fft, hop)
    return 10 * torch.log10(frames.square().mean(-1).clamp_min(1e-12))
