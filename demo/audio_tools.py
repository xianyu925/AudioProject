"""Audio I/O and explicit, shared headroom for the demo's PCM previews."""
import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def read_audio(path, *, start=0, seconds=None, max_seconds=None):
    if not path or not Path(path).is_file():
        raise ValueError("请先上传或录制音频。")
    import librosa
    try:
        if max_seconds is not None and librosa.get_duration(path=path) > max_seconds + 0.01:
            raise ValueError(f"源音频请控制在 {max_seconds:g} 秒以内，可先在音频编辑器中裁剪。")
        wave, _ = librosa.load(path, sr=SR, mono=True, offset=start, duration=seconds)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("无法读取音频，请尝试 WAV、FLAC 或 MP3 文件。") from exc
    if len(wave) < SR//2:
        raise ValueError("音频至少需要 0.5 秒。")
    if not np.isfinite(wave).all() or np.max(np.abs(wave)) < 1e-5:
        raise ValueError("音频为空、接近静音或包含无效数值，请重新录制。")
    return wave.astype(np.float32)


def write_pcm(path, wave):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not np.isfinite(wave).all() or np.max(np.abs(wave)) > 0.999:
        raise ValueError("试听波形超出安全峰值范围。")
    sf.write(path, wave, SR, subtype="PCM_16")
    return str(path)


def render_pair(baseline, edited, gain_db, previous_scale=1.0):
    """One scale for both clips; the requested output gain remains exact.

    Reserve +12 dB of headroom, without limiting, clipping or normalizing the
    two signals independently. Retain scale as edits accumulate in a session.
    """
    if not np.isfinite(gain_db) or not -12 <= gain_db <= 12:
        raise ValueError("输出增益应在 −12 至 +12 dB 之间。")
    if not all(np.isfinite(w).all() for w in (baseline, edited)):
        raise ValueError("模型输出包含无效数值。")
    peak = max(float(np.max(np.abs(baseline))), float(np.max(np.abs(edited))))
    if peak < 1e-8:
        raise ValueError("模型输出接近静音，请更换清晰的清唱或音色参考。")
    scale = min(float(previous_scale), 0.95/(peak*10**(12/20)))
    return (np.asarray(baseline*scale, dtype=np.float32),
            np.asarray(edited*scale*10**(gain_db/20), dtype=np.float32), scale)
