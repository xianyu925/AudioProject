"""Conservative gain recovery for annotated inhalations in aligned lead vocals."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from modules.high_f0_repair import HOP, SAMPLE_RATE, _runs


def read_breath_labels(path):
    """Read GTSinger word annotations and return the explicit <AP> intervals."""
    words = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(words, list) or any(not isinstance(word, dict) for word in words):
        raise ValueError("Expected a GTSinger JSON list of word annotations")
    spans = []
    for word in words:
        if word.get("word") != "<AP>":
            continue
        try:
            start, end = float(word["start_time"]), float(word["end_time"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Each <AP> annotation needs numeric start_time and end_time") from error
        if not (0 <= start < end and math.isfinite(end)):
            raise ValueError("Invalid <AP> start_time or end_time")
        spans.append((start, end))
    spans.sort()
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError("Overlapping <AP> intervals")
    return spans


def _resample(wave, source_rate, target_rate):
    if source_rate == target_rate:
        return wave
    from scipy.signal import resample_poly

    factor = math.gcd(source_rate, target_rate)
    return resample_poly(wave, target_rate // factor, source_rate // factor)


def _breath_features(wave, start, end):
    """Measure relative energy and periodicity on a 10 ms grid at 16 kHz."""
    from scipy.signal import sosfilt, butter

    # A high-pass filter keeps DC and low-frequency rumble out of the voicing test.
    half = 256
    excerpt = wave[max(0, start * HOP - half):min(len(wave), end * HOP + half)]
    before = max(0, half - start * HOP)
    length = (end - start - 1) * HOP + 2 * half
    excerpt = np.pad(excerpt, (before, max(0, length - len(excerpt) - before)))
    band = sosfilt(butter(2, 120, fs=SAMPLE_RATE, btype="highpass", output="sos"), excerpt)
    frames = np.lib.stride_tricks.sliding_window_view(band, 2 * half)[::HOP][:end - start]
    powers = np.mean(frames ** 2, axis=1)
    levels = 10 * np.log10(np.maximum(powers, 1e-12))
    spectrum = np.fft.rfft(frames, n=1024, axis=1)
    autocorr = np.fft.irfft(np.abs(spectrum) ** 2, n=1024, axis=1)
    lags = np.arange(20, 214)  # roughly 75–800 Hz
    energy = np.c_[np.zeros(len(frames)), np.cumsum(frames ** 2, axis=1)]
    scale = np.sqrt(energy[:, -1 - lags] * (energy[:, -1:] - energy[:, lags]))
    periodicity = np.max(autocorr[:, lags] / np.maximum(scale, 1e-12), axis=1)
    return levels, periodicity


def _power(wave, left, right, sample_rate):
    excerpt = wave[max(0, round(left * sample_rate)):max(0, round(right * sample_rate))]
    return float(np.mean(excerpt.astype(float) ** 2)) if len(excerpt) else 0.0


def _raw_breath_deficit(source, output, rate, start, end, first, last):
    levels = []
    for wave in (source, output):
        context = max(_power(wave, start - 0.4, start - 0.07, rate), _power(wave, end + 0.07, end + 0.4, rate))
        breath = _power(wave, first, last, rate)
        if min(context, breath) < 1e-10:
            return 0.0
        levels.append(10 * np.log10(breath / context))
    return levels[0] - levels[1]


def _shape_breath_gain(source, dry, steady, ramp, sample_rate, deficit, gain_db):
    """Match the within-breath energy envelope when both measurements improve."""
    kernel = np.array([1, 2, 3, 2, 1]) / 9
    smooth = np.convolve(np.pad(deficit, 2, mode="edge"), kernel, mode="valid")
    local_gain = np.clip(gain_db + smooth - np.median(smooth), max(0, gain_db - 2.5), min(6, gain_db + 2.5))
    hop = sample_rate / 100
    centers = (np.arange(len(local_gain)) + 0.5) * hop
    envelope = np.interp(np.arange(len(dry)), centers, local_gain)
    shaped = dry * 10 ** (envelope * ramp / 20)
    if np.max(np.abs(shaped)) > 1:
        return steady

    # Use the unfiltered audio as a second check, in the same 20 ms blocks.
    edges = np.rint(np.arange(0, len(deficit) + 1, 2) * hop).astype(int)
    if len(edges) < 5:
        return steady
    rms = np.array([[np.mean(wave[a:b] ** 2) for a, b in zip(edges[:-1], edges[1:])]
                    for wave in (source, steady, shaped)])
    levels = 10 * np.log10(np.maximum(rms, 1e-12))
    source_shape = levels[0] - np.mean(levels[0])
    std_error = np.linalg.norm(levels[1] - np.mean(levels[1]) - source_shape)
    new_error = np.linalg.norm(levels[2] - np.mean(levels[2]) - source_shape)
    if std_error - new_error < 0.3 * np.sqrt(len(source_shape)):
        return steady
    if abs(np.mean(levels[2] - levels[1])) > 0.8:
        return steady
    return shaped


def recover_breath_gain(source, converted, sample_rate, spans):
    """Restore weak but present breath energy without adding source samples."""
    if source.ndim != 1 or converted.ndim != 1:
        raise ValueError("Breath recovery expects aligned mono lead vocals")
    if abs(len(source) - len(converted)) > sample_rate * 0.10:
        raise ValueError("Source and conversion must have the same timing for breath recovery")
    if not spans:
        return converted, []
    source_16k = _resample(source, sample_rate, SAMPLE_RATE)
    converted_16k = _resample(converted, sample_rate, SAMPLE_RATE)
    duration = min(len(source), len(converted)) / sample_rate
    corrected = converted.copy()
    kept = []
    for start, end in spans:
        if not (0 <= start < end <= duration and 0.12 <= end - start <= 1.2):
            continue
        first, last = math.ceil(start * 100) + 2, math.floor(end * 100) - 2
        context_start = max(0, first - 45)
        context_end = min(math.floor(duration * 100), last + 45)
        source_levels, source_period = _breath_features(source_16k, context_start, context_end)
        output_levels, output_period = _breath_features(converted_16k, context_start, context_end)
        window = slice(first - context_start, last - context_start)
        neighbors = np.ones(len(source_levels), dtype=bool)
        neighbors[max(0, window.start - 4):window.stop + 4] = False
        source_voiced = neighbors & (source_period >= 0.72)
        output_voiced = neighbors & (output_period >= 0.72)
        if min(np.count_nonzero(source_voiced), np.count_nonzero(output_voiced)) < 5:
            continue
        source_relative = source_levels[window] - np.median(source_levels[source_voiced])
        output_relative = output_levels[window] - np.median(output_levels[output_voiced])
        safe = (source_period[window] < 0.65) & (output_period[window] < 0.65)
        safe &= (source_relative >= -42) & (source_relative <= -7) & (output_levels[window] >= -70)
        safe &= (output_relative >= -52) & (source_relative - output_relative >= 2)
        for left, right in _runs(safe):
            if right - left < 8:
                continue
            begin_s, finish_s = (first + int(left)) / 100, (first + int(right)) / 100
            # Require the deficit in both the filtered and unfiltered measurements.
            raw_deficit = _raw_breath_deficit(source, converted, sample_rate, start, end, begin_s, finish_s)
            local_deficit = _raw_breath_deficit(source, converted, sample_rate, begin_s, finish_s, begin_s, finish_s)
            gain_db = min(6, float(np.median((source_relative - output_relative)[left:right])), raw_deficit, local_deficit)
            if gain_db < 2:
                continue
            begin, finish = round(begin_s * sample_rate), round(finish_s * sample_rate)
            dry = converted[begin:finish]
            ramp = np.ones(len(dry))
            fade = min(round(sample_rate * 0.020), len(dry) // 2)
            edge = np.sin(np.linspace(0, np.pi / 2, fade)) ** 2
            ramp[:fade], ramp[-fade:] = edge, edge[::-1]
            wet = dry * 10 ** (gain_db * ramp / 20)
            if np.max(np.abs(wet)) > 1:
                continue
            wet = _shape_breath_gain(source[begin:finish], dry, wet, ramp, sample_rate,
                                     (source_relative - output_relative)[left:right], gain_db)
            corrected[begin:finish] = wet
            kept.append((begin_s, finish_s, gain_db))
    return (corrected, kept) if kept else (converted, [])


def main():
    import soundfile as sf

    parser = argparse.ArgumentParser(description="Recover weak annotated breaths in an existing SVC WAV")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--converted", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path, help="GTSinger word JSON with <AP> labels")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output WAV path")
    try:
        source, source_rate = sf.read(args.source, dtype="float32", always_2d=True)
        converted, sample_rate = sf.read(args.converted, dtype="float32")
        source = _resample(source.mean(axis=1), source_rate, sample_rate)
        repaired, kept = recover_breath_gain(source, converted, sample_rate, read_breath_labels(args.labels))
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    sf.write(args.out, repaired, sample_rate, subtype=sf.info(args.converted).subtype)
    print(json.dumps({"output": str(args.out), "recovered": kept}, ensure_ascii=False))


if __name__ == "__main__":
    main()
