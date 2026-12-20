"""Offline separation and sample-aligned remix shared by CLI and Studio."""
from pathlib import Path
import json
import os

import numpy as np
import torch
import torchaudio
from scipy import signal

SR = 44100
ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "configs" / "vocal_calibration.json"
MASK = ROOT / "configs" / "vocal_mask.json"
ROFORMER = ROOT / "checkpoints" / "bs_roformer.ckpt"


def load_roformer(device):
    import sys
    import yaml
    for folder in (ROOT / "accom_separation", ROOT / ".cache/roformer-libs", ROOT / ".cache/bs-deps"):
        if folder.is_dir() and str(folder) not in sys.path:
            sys.path.append(str(folder))
    from models.bs_roformer import BSRoformer
    config = ROOT / "accom_separation/ckpt/bs_roformer/config_bd_roformer.yaml"
    model = BSRoformer(**yaml.full_load(config.read_text(encoding="utf-8"))["model"])
    state = torch.load(ROFORMER, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, assign=True)
    return model.eval().to(device)


@torch.inference_mode()
def split_tracks(mix, model, device):
    audio = torch.from_numpy(mix).expand(2, -1)
    length = audio.shape[-1]
    window = 8 * SR
    stems = torch.zeros(3, 2, length)
    total = torch.zeros(length)
    for start in range(0, length, window//2):
        end = min(start+window, length)
        chunk = audio[:, start:end].to(device)
        chunk = torch.nn.functional.pad(chunk, (0, window-chunk.shape[-1]))
        weight = torch.hann_window(window)[:end-start].clamp_min(.001)
        stems[:, :, start:end] += model(chunk[None])[0, :, :, :end-start].cpu() * weight
        total[start:end] += weight
        if end == length:
            break
    stems /= total
    if not torch.isfinite(stems).all() or stems[0].mean(0).std() < 1e-6:
        raise ValueError("未能提取有效主唱。")
    if len(mix) == 1:
        stems = stems.mean(1, keepdim=True)
    return stems.numpy()


def three_stems(mix, model, device):
    vocals, harmony, instruments = split_tracks(mix, model, device)
    lead = vocals.mean(0)
    background = harmony + instruments
    return lead, background.T.copy(), {"separator":"YingMusic BS-RoFormer", "calibrated":False,
        "original_vocal_rms":float(np.sqrt(np.mean(lead**2))), "backing_vocals":True}


def spectrum(wave):
    return signal.stft(wave, fs=SR, nperseg=2048, noverlap=1536)[2]


def suppress_bleed(instruments, lead, second=None):
    """Estimate coherent centre leakage. Keep stereo side and harmony untouched."""
    from scipy.ndimage import uniform_filter1d
    mid = instruments.mean(0)
    if not np.isfinite(mid).all() or not np.isfinite(lead).all():
        raise ValueError("音轨包含无效数据。")
    if np.std(lead) < 1e-6 or np.std(mid) < 1e-6:
        return instruments.copy()
    # Estimate over 0.8 s using 20 ms steps. Remove only positive,
    # persistent correlation. Regularization avoids copying noise into gaps.
    hop = SR//50
    starts = np.arange(0, len(mid), hop)
    def local(x):
        return uniform_filter1d(np.add.reduceat(x.astype(np.float64), starts)/hop, 41)
    energy = local(lead**2)
    floor = max(np.mean(energy)*.08, 1e-10)
    ratio = local(lead*mid)/(energy+floor)
    gain = .45*np.clip(ratio-.012, 0, .18)
    if second is not None:
        # Use the second separator as corroboration only. Blindly subtracting
        # its entire vocal estimate also removes melodic instruments.
        confirmation = local(lead*second.mean(0))/(energy+floor)
        gain += .45*np.minimum(np.maximum(confirmation-.003,0), np.clip(ratio-.012,0,.18))
    curve = np.interp(np.arange(len(mid)), starts+hop/2, gain).astype(np.float32)
    return instruments - (curve * lead)[None]


def bins(lead, mixture):
    # Group time-frequency cells by frequency and lead/background ratio.
    ratio = np.abs(lead) / (np.abs(mixture - lead) + 1e-8)
    band = np.searchsorted([100, 250, 500, 1000, 2000, 4000, 8000],
                           np.fft.rfftfreq(2048, 1 / SR))[:, None]
    return 12 * band + np.clip(np.floor(2 * np.log2(ratio + 1e-8)) + 6, 0, 11).astype(int)


def calibrate(lead, mixture, gains):
    z = spectrum(lead)
    mask = np.asarray(gains, dtype=np.float32)[bins(z, spectrum(mixture))]
    return signal.istft(z * mask, fs=SR, nperseg=2048, noverlap=1536)[1][:len(lead)]


@torch.inference_mode()
def separate(path, device, mode="auto", max_seconds=None):
    import librosa
    if mode not in ("auto", "raw", "calibrated", "neural", "roformer", "guarded", "adaptive"):
        raise ValueError("未知分离模式")
    if max_seconds and librosa.get_duration(path=path) > max_seconds + 0.01:
        raise ValueError(f"请上传 {max_seconds} 秒以内的歌曲片段。")
    mix, _ = librosa.load(path, sr=SR, mono=False, dtype=np.float32)
    mix = np.atleast_2d(mix)
    if mix.shape[0] not in (1, 2) or mix.shape[1] < SR // 2 or not np.isfinite(mix).all():
        raise ValueError("请选择至少 0.5 秒的单声道或立体声歌曲。")
    if mode in ("guarded", "adaptive"):
        vocals, harmony, instruments = split_tracks(mix, load_roformer(device), device)
        lead = vocals.mean(0)
        confirmation = demucs_voice(instruments, device) if mode == "guarded" else None
        filtered = suppress_bleed(instruments, lead, confirmation)
        return lead, (harmony+filtered).T.copy(), {
            "separator":"YingMusic BS-RoFormer + " + ("Demucs" if mode == "guarded" else "Adaptive"), "calibrated":False,
            "original_vocal_rms":float(np.sqrt(np.mean(lead**2))), "backing_vocals":True,
            "instrument_cleanup":mode}
    if mode == "roformer" or (mode == "auto" and ROFORMER.is_file()):
        return three_stems(mix, load_roformer(device), device)
    return demucs_separate(mix, device, mode)


def load_demucs(device):
    weights = Path(os.environ.get("SVC_DEMUCS", ROOT / "checkpoints/hdemucs_high_trained.pt"))
    if not weights.is_file():
        raise FileNotFoundError(f"缺少 Hybrid Demucs 权重，请检查 {weights}")
    model = torchaudio.models.hdemucs_high(sources=["drums", "bass", "other", "vocals"])
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval().to(device)


@torch.inference_mode()
def demucs_voice(mix, device, model=None):
    model = model if model is not None else load_demucs(device)
    audio = torch.from_numpy(mix).expand(2, -1)
    center = audio.mean(0)
    std = center.std()
    if std < 1e-6:
        return np.zeros_like(mix)
    normalized = (audio - center.mean()) / std
    length = mix.shape[1]
    lead = torch.zeros_like(normalized)
    norm = torch.zeros(length)
    window = 10 * SR
    # Weighted overlap-add keeps long recordings bounded in GPU memory.
    for start in range(0, length, window // 2):
        end = min(length, start + window)
        chunk = normalized[:, start:end].to(device)
        if chunk.size(1) < SR * 2:
            chunk = torch.nn.functional.pad(chunk, (0, SR * 2 - chunk.size(1)))
        voice = model(chunk[None])[0, 3, :, :end-start].cpu() * std
        weight = torch.hann_window(end-start).clamp_min(0.001)
        lead[:, start:end] += voice * weight
        norm[start:end] += weight
        if end == length:
            break
    lead = (lead / norm).numpy()
    return lead if len(mix)==2 else lead.mean(0,keepdims=True)


def demucs_separate(mix, device, mode):
    mono = mix.mean(axis=0)
    lead = demucs_voice(mix, device)
    raw = lead.mean(axis=0)
    if not np.isfinite(raw).all() or np.std(raw) < 1e-6:
        raise ValueError("没有分离出有效人声。")
    backing = (mix - (lead if len(mix) == 2 else raw[None])).T.copy()
    profile = json.loads(PROFILE.read_text(encoding="utf-8")) if PROFILE.exists() else {}
    if mode == "auto":
        mode = "calibrated" if profile.get("enabled", False) else "raw"
        if MASK.exists() and json.loads(MASK.read_text(encoding="utf-8"))["enabled"]:
            mode = "neural"
    if mode == "calibrated" and not profile:
        raise ValueError("请先训练分离校正器，或选择 raw 模式。")
    vocal = calibrate(raw, mono, profile["gains"]) if mode == "calibrated" else raw
    if mode == "neural":
        from modules.vocal_mask import enhance
        mask = json.loads(MASK.read_text(encoding="utf-8"))
        vocal = enhance(raw, mono, mask)
    return vocal, backing, {"separator": "Hybrid Demucs high", "calibrated": mode != "raw",
                            "correction": mode,
                            "original_vocal_rms": float(np.sqrt(np.mean(raw**2)))}


def guide_gain(guide, converted, target_rms):
    """Follow phrase dynamics and reject loud synthesis in instrumental gaps."""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    hop = SR // 50
    positions = np.arange(0, len(converted), hop)
    count = np.diff(np.r_[positions, len(converted)])

    def envelope(wave):
        power = np.add.reduceat(wave.astype(np.float64)**2, positions) / count
        return np.sqrt(gaussian_filter1d(power, 2))

    source = envelope(guide)
    output = envelope(converted)
    floor = max(target_rms * .035, 1e-7)
    # Keep the normal slow correction for sung parts. Allow 80 ms of
    # timing mismatch before treating a weak passage as a possible gap.
    slow_src = gaussian_filter1d(source, 5)
    slow_out = gaussian_filter1d(output, 5)
    normal = np.clip(10*np.log10((slow_src+floor)/(slow_out+floor)), -5, 3)
    nearby = maximum_filter1d(source, size=9)
    reference = max(target_rms, np.percentile(source, 95), 1e-7)
    weak_db = 20*np.log10(reference / np.maximum(nearby, 1e-9))
    # Soft knee from -14 to -23 dB. Only limit energy that exceeds the
    # local guide, so quiet matching breaths are left intact.
    weight = np.clip((weak_db-14)/9, 0, 1)
    ceiling = 20*np.log10((nearby*1.25 + reference*.001)/(output+1e-9))
    correction = normal + weight * np.minimum(0, np.maximum(-42, ceiling)-normal)
    centers = positions + (count-1)/2
    return 10**(np.interp(np.arange(len(converted)), centers,
                          gaussian_filter1d(correction, 1.5))/20)


def remix(vocal, backing, target_rms, vocal_db=0, guide=None, room=0):
    if not np.isfinite(vocal_db) or abs(vocal_db) > 12:
        raise ValueError("人声相对增益范围为 ±12 dB。")
    if abs(len(vocal) - len(backing)) > SR * 0.1:
        raise ValueError("换声与伴奏时长差超过 100 ms，请检查时长设置。")
    rms = float(np.sqrt(np.mean(vocal**2)))
    if not np.isfinite(rms) or rms < 1e-7:
        raise ValueError("转换人声无效。")
    aligned = np.zeros(len(backing), dtype=np.float32)
    n = min(len(vocal), len(backing))
    aligned[:n] = vocal[:n]
    gain = np.clip(target_rms / rms, 0.1, 10.0) * 10**(vocal_db / 20)
    aligned *= np.float32(gain)
    if guide is not None:
        # Gentle rumble removal and slow level tracking; avoid boosting pauses.
        aligned = signal.sosfilt(signal.butter(2, 55, "highpass", fs=SR, output="sos"), aligned)
        aligned *= guide_gain(guide, aligned / 10**(vocal_db/20), target_rms)
    if not np.isfinite(room) or not 0 <= room <= .2:
        raise ValueError("混响量需在 0 至 0.2 之间。")
    if room:
        impulse = np.zeros(int(.35*SR))
        delays = np.arange(int(.024*SR), len(impulse))
        impulse[delays] = np.random.default_rng(42).normal(size=len(delays))*np.exp(-delays/(.065*SR))
        impulse /= np.linalg.norm(impulse)
        aligned += room * signal.fftconvolve(aligned, impulse)[:len(aligned)]
    result = backing + aligned[:, None]
    return result.astype(np.float32)
