"""Measure slide timing and vibrato on paired voiced F0 frames."""

import numpy as np


def _rms(values):
    return float(np.sqrt(np.mean(values ** 2)))


def _vibrato(reference, estimate, times):
    if len(times) < 50 or times[-1] - times[0] < 0.49:
        return None
    time = times - times.mean()
    trend, _ = np.linalg.qr(np.column_stack((np.ones(len(time)), time, time ** 2)))
    tracks = np.column_stack((reference, estimate))
    residual = tracks - trend @ (trend.T @ tracks)
    frequencies = np.arange(4.0, 9.01, 0.05)
    angles = 2 * np.pi * frequencies[:, None] * time
    oscillators = np.stack((np.cos(angles), np.sin(angles)), axis=2)
    design = oscillators - trend @ (trend.T @ oscillators)
    coeff = np.linalg.pinv(design) @ residual
    projected = design @ coeff
    energy = np.sum(projected ** 2, axis=1)
    source_peak, output_peak = np.argmax(energy, axis=0)
    source_extent, output_extent = np.linalg.norm(coeff[[source_peak, output_peak], :, [0, 1]], axis=1)
    if source_extent < 20 or energy[source_peak, 0] < 0.55 * np.sum(residual[:, 0] ** 2):
        return None
    result = {
        "vibrato_reference_hz": float(frequencies[source_peak]),
        "vibrato_reference_extent_cents": float(source_extent),
        "vibrato_at_reference_rate_rmse_cents": _rms(projected[source_peak, :, 1] - projected[source_peak, :, 0]),
    }
    if output_extent >= 12 and energy[output_peak, 1] >= 0.40 * np.sum(residual[:, 1] ** 2):
        result.update(vibrato_output_hz=float(frequencies[output_peak]), vibrato_output_extent_cents=float(output_extent))
    at_source_rate = coeff[source_peak]
    if np.linalg.norm(at_source_rate[:, 1]) >= 12 and energy[source_peak, 1] >= 0.35 * np.sum(residual[:, 1] ** 2):
        delta = np.arctan2(at_source_rate[1], at_source_rate[0])
        angle = (delta[1] - delta[0] + np.pi) % (2 * np.pi) - np.pi
        result["vibrato_lag_ms"] = float(1000 * angle / (2 * np.pi * frequencies[source_peak]))
    return result


def _slide(reference, estimate):
    if len(reference) < 16:
        return None
    kernel = np.array([1, 2, 3, 2, 1]) / 9
    ref, test = [np.convolve(track, kernel, mode="valid") for track in (reference, estimate)]
    movement = (ref[2:] - ref[:-2]) / 2
    comparison = (test[2:] - test[:-2]) / 2
    result = {"glide_motion_rmse_cents_per_frame": _rms(comparison - movement)}
    if len(movement) < 17 or np.std(movement[5:-5]) < 3:
        return result
    core = movement[5:-5]
    scores = []
    for lag in range(-5, 6):
        trial = comparison[5 + lag:len(comparison) - 5 + lag]
        scores.append(np.corrcoef(core, trial)[0, 1] if np.std(trial) >= 1 else -1)
    peak = int(np.argmax(scores))
    if 0 < peak < 10 and scores[peak] >= 0.60:
        result["glide_lag_ms"] = 10 * (peak - 5)
    return result


def gesture_metrics(reference, estimate, times, kind):
    """Use the longest jointly voiced run; positive lag means output is late."""
    good = np.isfinite(reference) & np.isfinite(estimate) & (reference > 0) & (estimate > 0)
    edges = np.flatnonzero(np.diff(np.r_[False, good, False])).reshape(-1, 2)
    if not len(edges):
        return None
    first, last = max(edges, key=lambda pair: pair[1] - pair[0])
    if last - first < 0.65 * len(times):
        return None
    a = 1200 * np.log2(reference[first:last])
    b = 1200 * np.log2(estimate[first:last])
    metrics = _vibrato(a, b, times[first:last]) if kind == "vibrato" else _slide(a, b)
    if metrics is None:
        return None
    return {"voiced_frames": int(last - first), **{key: round(value, 3) for key, value in metrics.items()}}
