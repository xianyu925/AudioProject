"""Rank whole takes on the same source-active frames, independent of RMVPE."""
import numpy as np
from scipy.ndimage import uniform_filter1d

SR = 44100


def track(wave):
    try:
        import pyworld as pw
    except ImportError as exc:
        raise RuntimeError("音准优选需要 pyworld，可关闭优选或安装 pyworld==0.3.5") from exc
    x = np.ascontiguousarray(wave, dtype=np.float64)
    f, t = pw.dio(x, SR, f0_floor=60, f0_ceil=1100, frame_period=10)
    return pw.stonemask(x, f, t, SR)


def reference(wave, semitones):
    f = track(wave)
    power = uniform_filter1d(np.asarray(wave, dtype=float)**2, 2205)
    rms = np.sqrt(np.maximum(0, power[np.minimum(np.arange(len(f))*441, len(wave)-1)]))
    active = (f > 0) & (rms > max(np.percentile(rms, 95)*.08, 1e-5))
    return np.where(active, f * 2**(semitones/12), 0.)


def measure(ref, pred):
    # A missing note must not disappear from the denominator.
    target = ref[ref > 0]
    hz = np.zeros_like(ref)
    n = min(len(ref), len(pred))
    hz[:n] = pred[:n]
    hz = hz[ref > 0]
    voiced = hz > 0
    errors = np.abs(1200*np.log2(hz[voiced]/target[voiced]))
    cost = np.full(len(target), 300.)
    cost[voiced] = np.minimum(errors, 600.)
    return dict(frames=len(target), missed=int(sum(~voiced)),
                over_100c=int(sum(errors > 100)),
                median_cents=float(np.median(errors)) if errors.size else None,
                score=float(cost.mean()) if cost.size else None)


def choose_take(source, semitones, start_seed, generate):
    ref = reference(source, semitones)
    rows = []
    best = None
    for i in range(3 if np.count_nonzero(ref) >= 50 else 1):
        seed = (start_seed+i) % (2**31)
        wave = generate(seed)
        rows.append(dict(seed=seed, **measure(ref, track(wave))))
        if i == 0 or rows[i]["score"] < rows[best]["score"]:
            best, selected = i, wave
    return selected, dict(selected_seed=rows[best]["seed"], candidates=rows)
