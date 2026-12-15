"""Local F0 evidence from the phase derivatives of several harmonics."""

from functools import lru_cache

import numpy as np

from modules.high_f0_repair import HOP, SAMPLE_RATE


# The 40 ms Hann window is centered on the same 10 ms grid as RMVPE.
_WIDTH = 640
_FFT = 4096
_FREQUENCIES = np.fft.rfftfreq(_FFT, d=1 / SAMPLE_RATE)


@lru_cache(maxsize=16)
def _analysis_window(width):
    phase = 2 * np.pi * (np.arange(width) - (width - 1) / 2) / width
    return (1 + np.cos(phase)) / 2, -np.pi / width * np.sin(phase)


def _pitch_in_window(excerpt, anchor, *, minimum_partials=3):
    window, slope = _analysis_window(len(excerpt))
    spectrum = np.fft.rfft(excerpt * window, n=_FFT)
    derivative = np.fft.rfft(excerpt * slope, n=_FFT)
    power = np.abs(spectrum) ** 2
    minimum_power = np.max(power) * 1e-3
    if minimum_power <= 0:
        return 0.0
    offsets, weights, harmonics = [], [], []
    for harmonic in range(1, min(12, int(4500 / anchor)) + 1):
        center = anchor * harmonic
        radius = min(0.42 * anchor, 0.10 * center)
        lo, hi = np.searchsorted(_FREQUENCIES, [center - radius, center + radius])
        peak = lo + np.argmax(power[lo:hi])
        if not lo < peak < hi - 1 or power[peak] < minimum_power:
            continue
        hz = _FREQUENCIES[peak] - np.imag(derivative[peak] / spectrum[peak]) * SAMPLE_RATE / (2 * np.pi)
        if hz <= 0:
            continue
        offset = 1200 * np.log2(hz / center)
        if abs(offset) <= 115:
            offsets.append(offset)
            weights.append(power[peak] ** 0.35)
            harmonics.append(harmonic)
    if len(offsets) < minimum_partials:
        return 0.0
    offsets, weights = np.asarray(offsets), np.asarray(weights)
    coherent = np.abs(offsets - np.median(offsets)) <= 22
    if np.count_nonzero(coherent) < minimum_partials or weights[coherent].sum() < 0.65 * weights.sum():
        return 0.0
    if minimum_partials == 2 and np.gcd.reduce(np.asarray(harmonics)[coherent]) != 1:
        return 0.0
    return anchor * 2 ** (np.average(offsets[coherent], weights=weights[coherent]) / 1200)


def harmonic_pitch(samples, anchors, start, end):
    """Estimate local F0, returning zero when fewer than three partials agree."""
    pitch = np.zeros(end - start)
    for frame in range(start, min(end, len(anchors))):
        anchor = anchors[frame]
        left = frame * HOP - _WIDTH // 2
        if 100 <= anchor <= 1100 and left >= 0 and left + _WIDTH <= len(samples):
            pitch[frame - start] = _pitch_in_window(samples[left:left + _WIDTH], anchor)
    return pitch


def _unchirped_window(samples, center, width, rate):
    # Undo the local relative slope. The map has unit derivative at the center.
    target = np.arange(width) - (width - 1) / 2
    original = center + 2 * target / (1 + np.sqrt(1 + 2 * rate * target))
    first, last = int(np.floor(original[0])), int(np.ceil(original[-1]))
    if first < 0 or last >= len(samples):
        return None
    return np.interp(original - first, np.arange(last - first + 1), samples[first:last + 1])


def _pitch_from_cycles(excerpt, anchor):
    period = SAMPLE_RATE / anchor
    middle = (len(excerpt) - 1) / 2
    positions = middle + np.arange(-round(period), round(period) + 1)
    grid = np.arange(len(excerpt))
    center = np.interp(positions, grid, excerpt)
    center -= center.mean()
    lags = np.linspace(0.94 * period, 1.06 * period, 17)
    offsets = np.r_[-lags, lags][:, None] + positions
    cycles = np.interp(offsets, grid, excerpt)
    cycles -= cycles.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(cycles, axis=1) * np.linalg.norm(center)
    score = ((cycles @ center) / np.maximum(norms, 1e-8)).reshape(2, -1).min(axis=0)
    peak = int(np.argmax(score))
    if peak == 0 or peak == len(lags) - 1 or score[peak] < 0.83:
        return 0.0
    left, peak_score, right = score[peak - 1:peak + 2]
    curvature = left - 2 * peak_score + right
    if curvature >= 0:
        return 0.0
    lag = lags[peak] + (lags[1] - lags[0]) * 0.5 * (left - right) / curvature
    return SAMPLE_RATE / lag


def recover_harmonic_pitch(samples, anchors, start, pitch):
    """Fill gaps only when two adaptive windows and adjacent cycles support F0."""
    recovered = pitch.copy()
    for offset in np.flatnonzero(pitch == 0):
        frame = start + offset
        if not 2 <= frame < len(anchors) - 2:
            continue
        nearby = anchors[frame - 2:frame + 3]
        if not np.all((100 <= nearby) & (nearby <= 1100)):
            continue
        changes = np.diff(np.log(nearby))
        if np.max(np.abs(changes)) > 0.10 or np.ptp(changes) > 0.075:
            continue
        rate = np.mean(changes[1:3]) / HOP
        anchor = nearby[2]
        period = SAMPLE_RATE / anchor
        # Use enough cycles for separate harmonics and cap the duration for fast gestures.
        width = int(np.clip(round(8 * period / 64) * 64, 384, 960))
        center = frame * HOP - 0.5
        first = _unchirped_window(samples, center, width, rate)
        second = _unchirped_window(samples, center, width - 128, rate)
        if first is None or second is None:
            continue
        cycle_pitch = _pitch_from_cycles(first, anchor)
        if not cycle_pitch:
            continue
        longer = _pitch_in_window(first, cycle_pitch, minimum_partials=2)
        shorter = _pitch_in_window(second, cycle_pitch, minimum_partials=2)
        if longer and shorter and np.ptp(1200 * np.log2([longer, shorter, cycle_pitch])) <= 20:
            recovered[offset] = np.sqrt(longer * shorter)
    return recovered
