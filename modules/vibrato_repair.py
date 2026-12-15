"""Correct a sustained, measured vibrato mismatch on a converted waveform."""

from functools import lru_cache

import numpy as np

from modules.high_f0_repair import REGISTER_FADE_FRAMES, _runs, blend_turn_refinements, estimate_local_pyin
from modules.periodic_pitch import _preserves_nearby_voicing, pitch_synchronous_patch
from modules.turn_contour import _cents, _reference_tracks, _trusted_track_errors


_WINDOWS = (60, 80, 100)


@lru_cache(maxsize=len(_WINDOWS))
def _vibrato_bases(length):
    time = (np.arange(length) - (length - 1) / 2) / 100
    trend = np.linalg.qr(np.column_stack((np.ones(length), time, time ** 2)))[0]
    phase = 2 * np.pi * np.arange(4.0, 9.01, 0.2)[:, None] * time
    oscillator = np.stack((np.sin(phase), np.cos(phase)), axis=-1)
    oscillators = np.linalg.qr(oscillator - trend @ (trend.T @ oscillator))[0]
    return trend, oscillators


def _vibrato_candidates(reference, before, allowed):
    source, errors, safe = _trusted_track_errors(reference, before, allowed, 125, source_tolerance=50,
                                                 output_tolerance=65, max_error=140)
    candidates = []
    for left, right in _runs(safe):
        for length in _WINDOWS:
            trend, bases = _vibrato_bases(length)
            for start in range(left + 3, right - length - 2, 5):
                end = start + length
                contour = source[:, start:end].T
                residual = contour - trend @ (trend.T @ contour)
                source_coefficients = bases.transpose(0, 2, 1) @ residual
                power = np.sum(source_coefficients ** 2, axis=1)
                peak = int(np.argmax(power.min(axis=1)))
                if np.any(power[peak] < 0.58 * np.sum(residual ** 2, axis=0)) or power[peak].min() < length * 19 ** 2:
                    continue
                oscillator = bases[peak]
                residual_coefficients = oscillator.T @ errors[:, start:end].T
                rms = np.linalg.norm(residual_coefficients, axis=0) / np.sqrt(length)
                direction = np.dot(*residual_coefficients.T)
                if rms.min() < 8 or direction < 0.70 * np.prod(np.linalg.norm(residual_coefficients, axis=0)):
                    continue
                correction = oscillator @ residual_coefficients.mean(axis=1)
                candidates.append((rms.min(), start, end, correction, oscillator, trend))
    return sorted(candidates, key=lambda candidate: candidate[0], reverse=True)


def _verify_vibrato(wave, mixed, sample_rate, reference, before, after, start, end, oscillator, trend, earlier_contour):
    fade = REGISTER_FADE_FRAMES
    region = slice(start - fade, end + fade)
    if end + fade > after.shape[1] or np.any(after[:, region] <= 0):
        return False
    old_error = (_cents(before[:, region]) - _cents(reference[:, region])).T
    new_error = (_cents(after[:, region]) - _cents(reference[:, region])).T
    if np.any((np.abs(old_error) <= 100) & (np.abs(new_error) > 100)):
        return False
    old_core, new_core = old_error[fade:-fade], new_error[fade:-fade]
    before_band = np.linalg.norm(oscillator.T @ old_core, axis=0)
    after_band = np.linalg.norm(oscillator.T @ new_core, axis=0)
    if np.any(after_band > 0.8 * before_band) or np.any(before_band - after_band < 2.5 * np.sqrt(end - start)):
        return False
    if np.any(np.linalg.norm(trend.T @ new_core, axis=0) - np.linalg.norm(trend.T @ old_core, axis=0) > np.sqrt(end - start)):
        return False
    if np.any(np.sum(new_error ** 2, axis=0) > np.sum(old_error ** 2, axis=0)):
        return False
    overlap = earlier_contour[region]
    if np.any(overlap):
        old_rms = np.sqrt(np.mean(old_error[overlap] ** 2, axis=0))
        new_rms = np.sqrt(np.mean(new_error[overlap] ** 2, axis=0))
        if np.any(new_rms > old_rms + 1):
            return False
    if not _preserves_nearby_voicing(reference, before, after, start, end):
        return False

    edges = np.rint(np.arange(start - fade, end + fade + 1) * sample_rate / 100).astype(int)
    for first, last in zip(edges[:-1], edges[1:]):
        dry, wet = wave[first:last], mixed[first:last]
        level = np.linalg.norm(dry)
        if not 0.707 * level <= np.linalg.norm(wet) <= 1.414 * level:
            return False
        if np.any((np.abs(wet) > 1) & (np.abs(dry) <= 1)):
            return False
    return True


def refine_sustained_vibrato(wave, sample_rate, source, condition, pitch_shift, protected, measure, *,
                             source_pyin=None, earlier_contour=None):
    """Preserve the vibrato's amplitude and phase on verified voiced intervals."""
    limit = min(len(condition), len(protected), len(wave) * 100 // sample_rate)
    condition = condition[:limit]
    allowed = (condition >= 125) & (condition <= 1100) & ~protected[:limit]
    if not any(end - start >= _WINDOWS[0] + 6 and np.ptp(_cents(condition[start:end])) >= 48
               for start, end in _runs(allowed)):
        return wave, []
    samples, pitch = measure(wave)
    size = min(limit, len(pitch))
    reference, before = _reference_tracks(condition[:size], source, pitch_shift, source_pyin, samples, pitch)
    candidates = _vibrato_candidates(reference, before, allowed[:reference.shape[1]])
    if not candidates:
        return wave, []

    checked = np.zeros(reference.shape[1], dtype=bool)
    if earlier_contour is None:
        earlier_contour = np.zeros_like(checked)
    current = wave
    edits = []
    attempts = 0
    anchor = np.sqrt(before[0] * before[1])
    for _, start, end, correction, oscillator, trend in candidates:
        if attempts == 4 or len(edits) == 2:
            break
        neighborhood = slice(max(0, start - 15), end + 15)
        if np.any(checked[neighborhood]):
            continue
        checked[neighborhood] = True
        attempts += 1
        fade = REGISTER_FADE_FRAMES
        taper = np.ones(end - start)
        ramp = np.sin(np.linspace(0, np.pi / 2, 8)) ** 2
        taper[:8], taper[-8:] = ramp, ramp[::-1]
        patch = pitch_synchronous_patch(current, sample_rate, anchor, np.clip(0.85 * correction, -55, 55) * taper,
                                        start, end, margin=fade)
        if patch is None:
            continue
        left, right = round((start - fade) * sample_rate / 100), round((end + fade) * sample_rate / 100)
        proposed = current.copy()
        proposed[left:right] = patch
        mixed = blend_turn_refinements(current, proposed, sample_rate, [(start, end)])
        new_samples, new_pitch = measure(mixed)
        pyin = estimate_local_pyin(new_samples, 0, reference.shape[1])
        size = min(len(new_pitch), len(pyin), reference.shape[1])
        after = np.stack((new_pitch[:size], pyin[:size]))
        if _verify_vibrato(current, mixed, sample_rate, reference, before, after, start, end, oscillator, trend, earlier_contour):
            current = mixed
            edits.append((start, end))
    return current, sorted(edits)
