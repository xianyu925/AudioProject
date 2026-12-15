"""Experimental breath recovery for aligned, unaccompanied SVC recordings."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_closing, uniform_filter1d
from scipy.signal import find_peaks
from scipy.special import expit, logit

from modules.breath_detection import (
    _candidate_scores,
    _detector,
    _spectral_envelope,
    breath_candidates,
)
from modules.breath_repair import _breath_features, _resample, recover_breath_gain
from modules.high_f0_repair import HOP, SAMPLE_RATE, _runs

FRAMES_PER_SECOND = SAMPLE_RATE // HOP
WHISPER_MODEL = "openai/whisper-small"
WHISPER_HOP = 320


def _frames(wave, sample_rate):
    samples = _resample(wave, sample_rate, SAMPLE_RATE)
    count = len(samples) // HOP
    if count < 16:
        return np.empty((0, 76)), np.empty(0)

    levels, periodicity = _breath_features(samples, 0, count)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(samples, 256), 512)[::HOP][:count]
    power = abs(np.fft.rfft(windows * np.hanning(512), axis=1)) ** 2
    total = np.maximum(power.sum(axis=1), 1e-12)
    cepstrum = _spectral_envelope(power, total)
    zcr = np.mean((windows[:, 1:] >= 0) != (windows[:, :-1] >= 0), axis=1)

    voiced = periodicity > .72
    reference = np.median(levels[voiced]) if np.any(voiced) else np.percentile(levels, 85)
    edges = np.searchsorted(
        np.fft.rfftfreq(512, 1 / SAMPLE_RATE), [200, 450, 850, 1200, 1550, 2050, 3000, 4400, 7700]
    )
    bands = np.stack([
        np.log(np.maximum(power[:, left:right].sum(axis=1) / total, 1e-8))
        for left, right in zip(edges[:-1], edges[1:])
    ], axis=1)
    slope = bands[:, :4].mean(axis=1) - bands[:, 5:].mean(axis=1)
    local = np.c_[levels - reference, periodicity, zcr, slope, cepstrum, bands]
    smooth = uniform_filter1d(local, 5, axis=0, mode="nearest")
    context = uniform_filter1d(local, 13, axis=0, mode="nearest")
    delta = np.roll(smooth, -3, axis=0) - np.roll(smooth, 3, axis=0)
    delta[:3], delta[-3:] = 0, 0
    return np.c_[local, smooth, context, delta[:, :13]], smooth[:, 0]


def _refine(spans, probabilities, energy, threshold, valley_depth):
    refined = []
    for start, stop in spans:
        first = max(0, round(start * FRAMES_PER_SECOND))
        last = min(len(probabilities), round(stop * FRAMES_PER_SECOND))
        values = probabilities[first:last]
        if len(values) < 12:
            continue

        valleys = find_peaks(-energy[first:last], prominence=valley_depth, distance=6)[0]
        seeds = values >= threshold
        support = binary_closing(values >= max(.38, threshold - .16), structure=np.ones(3, bool), border_value=1)
        for left, right in _runs(support):
            core = np.flatnonzero(seeds[left:right]) + left
            if len(core) < 6:
                continue
            before = valleys[(valleys >= left) & (valleys < core[0])]
            after = valleys[(valleys > core[-1]) & (valleys < right)]
            begin = int(before[-1]) if len(before) else int(left)
            end = int(after[0]) if len(after) else int(right)
            if end - begin >= 12:
                refined.append(((first + begin) / FRAMES_PER_SECOND, (first + end) / FRAMES_PER_SECOND))
    return refined


def _sequence_regions(scores, cutoff, penalty):
    """Decode inhale and non-inhale states with a cost for each transition."""
    evidence = np.clip(scores, -7, 7) - logit(cutoff)
    onset = np.empty(len(evidence), dtype=bool)
    offset = np.empty(len(evidence), dtype=bool)
    other, breath = 0., -penalty
    for i, value in enumerate(evidence):
        onset[i] = other - penalty > breath
        offset[i] = breath - penalty > other
        other, breath = max(other, breath - penalty), max(breath, other - penalty) + value
        breath -= other
        other = 0.

    selected = np.zeros(len(evidence), dtype=bool)
    state = breath - penalty > other
    for i in range(len(evidence) - 1, -1, -1):
        selected[i] = state
        state = not onset[i] if state else offset[i]
    return [(a / FRAMES_PER_SECOND, b / FRAMES_PER_SECOND) for a, b in _runs(selected) if 12 <= b - a <= 115]


def _embeddings(source, sample_rate, intervals):
    import torch
    from transformers import AutoFeatureExtractor, WhisperModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    cache = Path(__file__).resolve().parents[1] / "checkpoints" / "hf_cache"
    extractor = AutoFeatureExtractor.from_pretrained(WHISPER_MODEL, cache_dir=cache, local_files_only=True)
    encoder = WhisperModel.from_pretrained(
        WHISPER_MODEL, cache_dir=cache, local_files_only=True, torch_dtype=dtype
    ).encoder.to(device).eval()
    source = _resample(source, sample_rate, SAMPLE_RATE)

    chunks = {}
    for start, end in intervals:
        chunk = int((start + end) / 2 // 27)
        chunks.setdefault(chunk, []).append((start, end))
    speech_frames = SAMPLE_RATE // WHISPER_HOP
    results = {}
    with torch.inference_mode():
        for chunk, spans in chunks.items():
            first = max(0, chunk * 1350 - 50)
            piece = source[first * WHISPER_HOP:(first + 1500) * WHISPER_HOP]
            inputs = extractor(piece, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
            hidden = encoder(inputs.to(device=device, dtype=dtype), output_hidden_states=True).hidden_states
            low, mid = (hidden[i][0].float().cpu().numpy() for i in (3, 8))
            last = max(1, len(piece) // WHISPER_HOP)
            for start, end in spans:
                left = max(0, min(last - 1, round(start * speech_frames) - first))
                right = min(last, max(left + 1, round(end * speech_frames) - first))
                before = mid[max(0, left - 9):left].mean(axis=0) if left else mid[0]
                after = mid[right:min(last, right + 9)].mean(axis=0) if right < last else mid[last - 1]
                results[(start, end)] = np.r_[low[left:right].mean(axis=0), mid[left:right].mean(axis=0), after - before]
    return results


def _event_probabilities(vectors, classifier):
    normalized = np.asarray(vectors, dtype=np.float32).copy()
    normalized -= classifier["mean"]
    normalized /= classifier["scale"]
    coefficients = np.asarray(classifier["coef"], dtype=np.float32)
    return expit(normalized @ coefficients + np.float32(classifier["intercept"]))


def find_breaths(source, sample_rate):
    """Return refined baseline candidates and separately discovered candidates."""
    source = np.asarray(source, dtype=np.float32)
    features, energy = _frames(source, sample_rate)
    if not len(features):
        return [], []

    weights = json.loads(Path(__file__).with_name("breath_scan_models.json").read_text(encoding="utf-8"))
    old = _detector()
    potential, old_features = breath_candidates(source, sample_rate)
    coarse = [span for span, score in zip(potential, _candidate_scores(old_features, old)) if score >= old["threshold"]]
    edges = weights["boundary"]
    boundary = _refine(coarse, expit(_candidate_scores(features, edges)), energy, *edges["settings"]) if coarse else []
    scores = _candidate_scores(features, weights["scan"])
    candidates = [
        (start, end) for start, end in _sequence_regions(scores, *weights["scan"]["proposal"])
        if all(end + .025 <= a or b + .025 <= start for a, b in boundary)
    ]
    if not candidates:
        return boundary, []

    context = _embeddings(source, sample_rate, candidates)
    anchors = [
        np.median(features[round(a * FRAMES_PER_SECOND):round(b * FRAMES_PER_SECOND), 4:13], axis=0)
        for a, b in boundary
    ]
    rows = []
    for start, end in candidates:
        first, last = round(start * FRAMES_PER_SECOND), round(end * FRAMES_PER_SECOND)
        inside = features[first:last]
        cepstrum = np.median(inside[:, 4:13], axis=0)
        distance = min((np.mean((cepstrum - ref) ** 2) for ref in anchors), default=12.)
        before = np.mean(features[max(0, first - 28):first, 1] >= .72) if first else 0.
        after = np.mean(features[last:min(len(features), last + 28), 1] >= .72) if last < len(features) else 0.
        rows.append(np.r_[
            context[(start, end)], end - start, np.percentile(scores[first:last], [10, 50, 90]),
            inside.mean(axis=0), inside.std(axis=0), before, after, distance, bool(anchors),
        ])

    vectors = np.stack(rows).astype(np.float32)
    classifier = weights["event"]
    probabilities = _event_probabilities(vectors, classifier)
    accepted = probabilities >= classifier["threshold"]
    complement = weights.get("complement")
    if complement is not None:
        additional = _event_probabilities(vectors, complement)
        accepted |= (probabilities >= complement["old_floor"]) & (additional >= complement["threshold"])
    return boundary, [span for span, keep in zip(candidates, accepted) if keep]


def main():
    import soundfile as sf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Original clean vocal WAV")
    parser.add_argument("--converted", required=True, type=Path, help="Aligned dry conversion WAV")
    parser.add_argument("--out", required=True, type=Path, help="New WAV with experimental breath recovery")
    args = parser.parse_args()

    if args.out.exists():
        parser.error("Choose a new output WAV path")
    try:
        source, original_rate = sf.read(args.source, dtype="float32", always_2d=True)
        converted, rate = sf.read(args.converted, dtype="float32")
        mono = _resample(source.mean(axis=1), original_rate, rate)
        if converted.ndim != 1 or abs(len(mono) - len(converted)) > rate * .10:
            raise ValueError("Use an aligned mono conversion with the same timing as the source")
        boundary, discovered = find_breaths(mono, rate)
        wet, edits = recover_breath_gain(mono, converted, rate, sorted(boundary + discovered))
        subtype = sf.info(args.converted).subtype
        with args.out.open("xb") as stream:
            sf.write(stream, wet, rate, subtype=subtype, format="WAV")
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))

    discovered_edits = [edit for edit in edits if any(a <= edit[0] < edit[1] <= b for a, b in discovered)]
    print(json.dumps(dict(output=str(args.out), candidates=discovered, repaired=edits, newly_repaired=discovered_edits),
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
