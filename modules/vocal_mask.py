"""Local spectral features and a small learned vocal gain estimator."""
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.special import expit
from scipy import signal

from modules.song_mix import spectrum, SR


def features(z, mix):
    v, b = np.abs(z), np.abs(mix - z)
    eps = max(float(v.max()) * 1e-6, 1e-10)
    def ratio(x, y):
        return np.clip(np.log((x + eps) / (y + eps)), -6, 6) / 3
    f = np.linspace(0, 1, len(z), dtype=np.float32)[:, None]
    items = [ratio(v, b), ratio(v, v.max() * .03),
             np.broadcast_to(np.sqrt(f), v.shape),
             ((mix-z)*z.conj()).real / ((v+eps)*(b+eps))]
    for size in ((3, 9), (17, 3), (1, 43)):
        local = uniform_filter(v, size)
        items.extend([ratio(local, uniform_filter(b, size)), ratio(v, local)])
    return np.stack(items, axis=-1).reshape(-1, len(items))


def enhance(lead, mixture, profile):
    z = spectrum(lead)
    # Keep feature memory bounded for full songs, with context for local filters.
    m = spectrum(mixture)
    w1, b1, w2, b2 = [np.asarray(x, dtype=np.float32) for x in profile["weights"]]
    for start in range(0, z.shape[1], 256):
        end = min(start+256, z.shape[1])
        left, right = max(start-24, 0), min(end+24, z.shape[1])
        x = features(z[:, left:right], m[:, left:right])
        gain = .05 + 1.45 * expit(np.tanh(x @ w1.T + b1) @ w2.T + b2)
        if start == 0:
            out = np.empty_like(z)
        out[:, start:end] = z[:, start:end] * gain.reshape(len(z), -1)[:, start-left:end-left]
    return signal.istft(out, fs=SR, nperseg=2048, noverlap=1536)[1][:len(lead)]
