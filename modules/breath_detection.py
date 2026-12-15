"""Propose inhalation intervals for review in an unaccompanied lead vocal."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from modules.breath_repair import _breath_features, _resample
from modules.high_f0_repair import HOP, SAMPLE_RATE, _runs


def breath_candidates(wave, sample_rate, *, with_context=False):
    """Return candidate intervals and their acoustic features on the 10 ms grid."""
    from scipy.ndimage import binary_closing

    samples = _resample(np.asarray(wave, dtype=np.float32), sample_rate, SAMPLE_RATE)
    size = len(samples) // HOP
    if size < 16:
        return [], np.empty((0, 0))
    levels, periodicity = _breath_features(samples, 0, size)
    voiced = periodicity >= 0.73
    if np.count_nonzero(voiced) < 12:
        return [], np.empty((0, 0))
    vocal_level = np.percentile(levels[voiced], 65)
    relative = levels - vocal_level
    noisy = (relative >= -47) & (relative < -5) & (levels >= -85) & (periodicity < 0.68)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(samples, 256), 512)[::HOP][:size]
    power = abs(np.fft.rfft(frames * np.hanning(512), axis=1)) ** 2
    totals = np.maximum(power.sum(axis=1), 1e-12)
    bin_edges = np.searchsorted(np.fft.rfftfreq(512, 1 / SAMPLE_RATE), [100, 300, 700, 1400, 2600, 4500, 8000])
    bands = np.stack([10 * np.log10(np.maximum(power[:, a:b].sum(axis=1) / totals, 1e-8))
                      for a, b in zip(bin_edges[:-1], bin_edges[1:])], axis=1)
    flatness = np.mean(np.log(np.maximum(power[:, 8:], 1e-12)), axis=1) - np.log(np.maximum(power[:, 8:].mean(axis=1), 1e-12))
    if with_context:
        cepstrum = _spectral_envelope(power, totals)
    spans, features = [], []
    for first, last in _runs(binary_closing(noisy, structure=np.ones(5, dtype=bool))):
        if not 10 <= last - first <= 120 or np.mean(noisy[first:last]) < 0.65:
            continue
        a, b = max(0, first - 45), min(size, last + 45)
        previous = np.flatnonzero(voiced[a:first])
        following = np.flatnonzero(voiced[last:b])
        if len(previous) + len(following) < 6:
            continue
        region = slice(first, last)
        third = max(1, (last - first) // 3)
        features_row = np.r_[
            np.log(last - first), np.mean(noisy[region]),
            np.percentile(relative[region], [20, 50, 80]), np.percentile(periodicity[region], [50, 90]),
            np.median(bands[region], axis=0), np.std(bands[region], axis=0),
            np.median(flatness[region]), np.std(flatness[region]),
            np.mean(relative[first:first + third]) - np.mean(relative[last - third:last]),
            (first - a - previous[-1]) if len(previous) else 46,
            (following[0] + 1) if len(following) else 46,
        ]
        if with_context:
            features_row = np.r_[features_row, _context_features(first, last, relative, periodicity, bands, cepstrum)]
        features.append(features_row)
        spans.append((first / 100, last / 100))
    return spans, np.asarray(features)


def _spectral_envelope(power, totals):
    from scipy.fft import dct

    frequencies = np.fft.rfftfreq(512, 1 / SAMPLE_RATE)
    mel = np.log1p(frequencies / 700)
    centers = np.linspace(mel[2], mel[-1], 26)
    step = centers[1] - centers[0]
    weights = np.maximum(0, 1 - np.abs(centers[1:-1, None] - mel) / step)
    relative_bands = (power @ weights.T) / totals[:, None]
    return dct(np.log(np.maximum(relative_bands, 1e-8)), axis=1, norm="ortho")[:, 1:10]


def _context_features(start, end, levels, periodicity, bands, cepstrum):
    size = len(levels)
    before = slice(max(0, start - 20), start)
    after = slice(end, min(size, end + 20))
    segment = slice(start, end)
    middle = (start + end) // 2
    lo, hi = slice(start, middle), slice(middle, end)
    features = [
        np.mean(cepstrum[segment], axis=0), np.std(cepstrum[segment], axis=0),
        np.mean(cepstrum[lo], axis=0) - np.mean(cepstrum[hi], axis=0),
        np.median(bands[lo], axis=0) - np.median(bands[hi], axis=0),
        np.percentile(levels[segment], [5, 95]), np.mean(periodicity[segment] > 0.5),
    ]
    edge_level = np.median(levels[segment])
    for side in (before, after):
        energy = levels[side]
        if len(energy):
            features.append(np.r_[np.percentile(energy, [15, 50, 85]) - edge_level,
                                  np.mean(energy < edge_level - 6), np.mean(periodicity[side] >= 0.73)])
        else:
            features.append(np.array([-20, -20, -20, 1, 0]))
    return np.concatenate([np.atleast_1d(part) for part in features])


@lru_cache(maxsize=1)
def _detector():
    return json.loads(Path(__file__).with_name("breath_detector.json").read_text(encoding="utf-8"))


def _candidate_scores(features, model):
    features = np.asarray(features)
    scores = np.full(len(features), model["intercept"], dtype=float)
    for tree in model["trees"]:
        # Whole-recording scans have thousands of frames. Traverse each tree
        # for those frames together, while keeping short event lists inexpensive.
        if len(features) >= 64:
            nodes = np.asarray(tree)
            current = np.zeros(len(features), dtype=int)
            active = np.arange(len(features))
            while len(active):
                branch = nodes[current[active]]
                splitting = branch[:, 2] != 0
                active = active[splitting]
                branch = branch[splitting]
                values = features[active, branch[:, 0].astype(int)]
                current[active] = np.where(values <= branch[:, 1], branch[:, 2], branch[:, 3]).astype(int)
            scores += nodes[current, 4]
            continue
        for i, values in enumerate(features):
            feature, threshold, left, right, value = tree[0]
            while left:
                index = left if values[feature] <= threshold else right
                feature, threshold, left, right, value = tree[index]
            scores[i] += value
    return scores


def suggest_breaths(wave, sample_rate):
    """Return proposed intervals in the project's breath label format."""
    model = _detector()
    spans, features = breath_candidates(wave, sample_rate, with_context=model.get("context_features", False))
    if not spans:
        return []
    scores = _candidate_scores(features, model)
    return [
        {"word": "<AP>", "start_time": start, "end_time": end, "detector_score": round(float(score), 3)}
        for (start, end), score in zip(spans, scores) if score >= model["threshold"]
    ]


def main():
    import soundfile as sf

    parser = argparse.ArgumentParser(description="Propose intervals to review before breath gain recovery")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        wave, rate = sf.read(args.source, dtype="float32", always_2d=True)
        labels = suggest_breaths(wave.mean(axis=1), rate)
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(labels, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(f"{len(labels)} candidate inhalations for review in {args.out}")


if __name__ == "__main__":
    main()
