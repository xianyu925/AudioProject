"""Refine short, reliably voiced pitch gestures in the converted waveform."""

import numpy as np

from modules.high_f0_repair import (
    MAX_CONDITION_HZ, REGISTER_FADE_FRAMES, _rubberband_pitch_shift, _runs,
    blend_turn_refinements, estimate_local_pyin,
)


MIN_CONTOUR_HZ = 190
MIN_LOW_CONTOUR_HZ = 125
CONTOUR_LENGTHS = (10, 14, 18, 24, 30)
BIAS_LENGTHS = (18, 24, 30, 38)
MAX_TIME_OFFSET_SECONDS = 0.005


def _cents(pitch):
    return 1200 * np.log2(np.maximum(pitch, 1))


def _motion_windows(cents, safe, *, step=1, lengths=CONTOUR_LENGTHS, motion=65, below=None,
                    margin=REGISTER_FADE_FRAMES):
    for left, right in _runs(safe):
        if right - left < lengths[0] + 2 * margin:
            continue
        first = int(left) + margin
        core = cents[first:right - margin]
        for length in lengths:
            if length > len(core):
                break
            windows = np.lib.stride_tricks.sliding_window_view(core, length)[::step]
            moving = np.ptp(windows, axis=1) >= motion
            if below is not None:
                moving &= np.count_nonzero(windows < below, axis=1) >= 3
            for offset in np.flatnonzero(moving):
                start = first + int(offset) * step
                yield start, start + length


def _pitch_gain(before_error, after_error):
    old_mae = np.mean(np.abs(before_error), axis=1)
    new_mae = np.mean(np.abs(after_error), axis=1)
    gain = old_mae - new_mae
    if np.all((gain >= 4) & (new_mae <= 0.85 * old_mae)):
        return float(np.min(gain))
    return 0.0


def _trusted_track_errors(reference, measured, safe, minimum_hz, *, source_tolerance=55, output_tolerance=60, max_error=115):
    source_cents = _cents(reference)
    measured_cents = _cents(measured)
    errors = source_cents - measured_cents
    safe = safe & np.all(reference >= minimum_hz, axis=0) & np.all(reference <= MAX_CONDITION_HZ, axis=0)
    safe &= (np.abs(source_cents[0] - source_cents[1]) <= source_tolerance)
    safe &= np.all(measured > 0, axis=0) & (np.abs(measured_cents[0] - measured_cents[1]) <= output_tolerance)
    safe &= np.all(np.abs(errors) <= max_error, axis=0)
    jumps = np.any(np.abs(np.diff(source_cents, axis=1)) >= 150, axis=0)
    safe[:-1] &= ~jumps
    safe[1:] &= ~jumps
    return source_cents, errors, safe


def _separate_spans(options, size):
    selected = []
    occupied = np.zeros(size, dtype=bool)
    margin = REGISTER_FADE_FRAMES
    for _, start, end, change in sorted(options, key=lambda option: (-option[0], option[1])):
        neighborhood = slice(start - margin, end + margin)
        if not np.any(occupied[neighborhood]):
            selected.append((start, end, change))
            occupied[neighborhood] = True
    return sorted(selected, key=lambda option: option[0])


def _select_warps(reference, measured, safe, *, low=False):
    minimum_hz = MIN_LOW_CONTOUR_HZ if low else MIN_CONTOUR_HZ
    source_cents, errors, safe = _trusted_track_errors(reference, measured, safe, minimum_hz)

    # The two independent trackers must support the same pitch movement.
    smooth = np.convolve(np.pad(errors.mean(axis=0), 2, mode="edge"), np.array([1, 2, 3, 2, 1]) / 9, mode="valid")
    taper = {length: np.sin(np.linspace(0, np.pi, length)) ** 2 for length in CONTOUR_LENGTHS}
    options = []
    for start, end in _motion_windows(source_cents[0], safe, step=2, below=_cents(MIN_CONTOUR_HZ) if low else None):
        if low and np.count_nonzero(np.max(reference[:, start:end], axis=0) < MIN_CONTOUR_HZ) < 3:
            continue
        gesture = source_cents[1, start:end]
        if np.ptp(gesture) < 65 or np.count_nonzero(np.abs(np.diff(gesture)) >= 12) < 3:
            continue
        weights = taper[end - start]
        rate = np.exp2(np.clip(smooth[start:end], -65, 65) / 1200) - 1
        # Zero total displacement anchors both ends of the gesture.
        rate = weights * (rate - np.average(rate, weights=weights))
        if np.max(np.abs(np.cumsum(rate))) > MAX_TIME_OFFSET_SECONDS * 100:
            continue
        local_error = errors[:, start:end]
        gain = _pitch_gain(local_error, local_error - 1200 * np.log2(1 + rate))
        if gain:
            options.append((gain, start, end, rate))

    return _separate_spans(options, len(safe))


def _warp(wave, sample_rate, candidates):
    mixed = wave.copy()
    for start, end, rate in candidates:
        left = round(start * sample_rate / 100)
        right = round(end * sample_rate / 100)
        positions = np.arange(left, right, dtype=np.float64)
        rate = np.interp(positions, np.linspace(left, right - 1, len(rate)), rate)
        taper = np.sin(np.linspace(0, np.pi, len(rate))) ** 2
        displacement = np.cumsum(rate - rate.sum() * taper / taper.sum())
        max_offset = np.max(np.abs(displacement))
        displacement *= min(1.0, sample_rate * MAX_TIME_OFFSET_SECONDS / max(max_offset, 1e-8))
        mixed[left:right] = np.interp(positions + displacement, positions, wave[left:right])
    return mixed


def _stable_bias(errors):
    centers = np.median(errors, axis=1)
    if np.min(np.abs(centers)) < 18 or np.ptp(centers) > 20:
        return 0.0
    cents = float(np.clip(centers.mean(), -65, 65))
    return cents if np.all(np.mean(errors * np.sign(cents) >= 8, axis=1) >= 0.8) else 0.0


def _select_bias_shifts(reference, before, safe):
    source, errors, safe = _trusted_track_errors(
        reference, before, safe, MIN_LOW_CONTOUR_HZ, source_tolerance=40, output_tolerance=45,
    )
    options = []
    for start, end in _motion_windows(source[0], safe, step=2, lengths=BIAS_LENGTHS, motion=55):
        gesture = source[1, start:end]
        if np.ptp(gesture) < 55 or np.count_nonzero(np.abs(np.diff(gesture)) >= 10) < 3:
            continue
        local = errors[:, start:end]
        cents = _stable_bias(local)
        if cents:
            gain = _pitch_gain(local, local - cents)
            if gain:
                options.append((gain, start, end, cents))
    return _separate_spans(options, len(safe))


def _shift_bias(wave, sample_rate, candidates):
    alternate = wave.copy()
    completed = []
    margin = REGISTER_FADE_FRAMES
    for start, end, cents in candidates:
        left = max(0, round((start - 25) * sample_rate / 100))
        right = min(len(wave), round((end + 25) * sample_rate / 100))
        patch_start = round((start - margin) * sample_rate / 100)
        patch_end = round((end + margin) * sample_rate / 100)
        shifted_bytes = _rubberband_pitch_shift(wave[left:right], sample_rate, 2 ** (cents / 1200))
        if shifted_bytes is None:
            break
        length = patch_end - left
        if len(shifted_bytes) < 4 * length:
            continue
        patch = np.frombuffer(shifted_bytes, dtype="<f4", count=length)[patch_start - left:]
        if np.isfinite(patch).all():
            alternate[patch_start:patch_end] = patch
            completed.append((start, end, cents))
    spans = [(start, end) for start, end, _ in completed]
    return blend_turn_refinements(wave, alternate, sample_rate, spans), completed


def _verify(wave, mixed, sample_rate, candidates, reference, before, after, *, bias=False):
    margin = REGISTER_FADE_FRAMES
    length = min(reference.shape[1], before.shape[1], after.shape[1])
    old_error = _cents(reference[:, :length]) - _cents(before[:, :length])
    new_error = _cents(reference[:, :length]) - _cents(after[:, :length])
    verified = []
    for start, end, rate in candidates:
        left, right = start - margin, end + margin
        local_pitch = after[:, left:right]
        if right > length or not np.all(np.isfinite(local_pitch) & (local_pitch > 0)):
            continue
        if np.any((np.abs(old_error[:, left:right]) <= 100) & (np.abs(new_error[:, left:right]) > 100)):
            continue
        old_core, new_core = old_error[:, start:end], new_error[:, start:end]
        if not _pitch_gain(old_core, new_core) or np.any(np.mean(new_core ** 2, axis=1) > np.mean(old_core ** 2, axis=1)):
            continue
        if bias and np.any(np.sum(new_error[:, left:right] ** 2, axis=1) > np.sum(old_error[:, left:right] ** 2, axis=1)):
            continue
        edges = np.rint(np.arange(left, right + 1) * sample_rate / 100).astype(int)
        for first, last in zip(edges[:-1], edges[1:]):
            old_frame, new_frame = wave[first:last], mixed[first:last]
            old_level = np.linalg.norm(old_frame)
            new_level = np.linalg.norm(new_frame)
            if not 0.707 * old_level <= new_level <= 1.414 * old_level:
                break
            if bias and np.any((np.abs(new_frame) > 1) & (np.abs(old_frame) <= 1)):
                break
        else:
            verified.append((start, end, rate))
    return verified


def _phase_calibrated_warp(wave, standard, sample_rate, candidates, reference, before, after,
                           standard_samples, measure, evidence):
    """Adjust an accepted warp only when the harmonic evidence supports a stronger fit."""
    from modules.harmonic_pitch import harmonic_pitch

    source, baseline_samples, pitch_shift = evidence
    shift = 2 ** (pitch_shift / 12)
    anchors = np.sqrt(np.maximum(reference[0], 0) * np.maximum(reference[1], 0))
    source_anchors = anchors / shift
    alternatives = []
    checks = []
    for start, end, rate in candidates:
        expected = harmonic_pitch(source, source_anchors, start, end) * shift
        original = harmonic_pitch(baseline_samples, anchors, start, end)
        current = harmonic_pitch(standard_samples, anchors, start, end)
        supported = (expected > 0) & (original > 0) & (current > 0)
        if np.count_nonzero(supported) >= max(8, 0.6 * (end - start)):
            residual = _cents(expected[supported]) - _cents(current[supported])
            response = _cents(current[supported]) - _cents(original[supported])
            adjustment = np.clip(np.dot(residual, response) / max(np.dot(response, response), 1e-8), -0.35, 0.65)
            if np.linalg.norm(residual) - np.linalg.norm(residual - adjustment * response) >= 1.5 * np.sqrt(len(residual)):
                rate = rate * (1 + adjustment)
                checks.append((start, end, expected, current, supported))
        alternatives.append((start, end, rate))
    if not checks:
        return standard, after

    alternate = _warp(wave, sample_rate, alternatives)
    samples, f0 = measure(alternate)
    for start, end, expected, current, supported in checks:
        candidate = harmonic_pitch(samples, anchors, start, end)
        if np.any(candidate[supported] <= 0):
            return standard, after
        old_error = _cents(current[supported]) - _cents(expected[supported])
        new_error = _cents(candidate[supported]) - _cents(expected[supported])
        if np.linalg.norm(old_error) - np.linalg.norm(new_error) < 1.5 * np.sqrt(len(old_error)):
            return standard, after
    pyin = estimate_local_pyin(samples, 0, reference.shape[1])
    length = min(len(f0), len(pyin), after.shape[1])
    pitch = np.stack((f0[:length], pyin[:length]))
    if len(_verify(wave, alternate, sample_rate, alternatives, reference, before, pitch)) != len(alternatives):
        return standard, after
    for start, end, *_ in checks:
        expected = _cents(reference[:, start:end])
        standard_error = _cents(after[:, start:end]) - expected
        candidate_error = _cents(pitch[:, start:end]) - expected
        if np.any(np.sqrt(np.mean(candidate_error ** 2, axis=1)) > np.sqrt(np.mean(standard_error ** 2, axis=1)) + 2):
            return standard, after
    return alternate, pitch


def _apply_verified(wave, sample_rate, candidates, reference, before, measure, *, bias=False, phase_evidence=None):
    for _ in range(2):
        if not candidates:
            break
        if bias:
            mixed, candidates = _shift_bias(wave, sample_rate, candidates)
            if not candidates:
                break
        else:
            mixed = _warp(wave, sample_rate, candidates)
        samples, after_f0 = measure(mixed)
        size = reference.shape[1]
        after_pyin = estimate_local_pyin(samples, 0, size)
        length = min(size, len(after_f0), len(after_pyin))
        after = np.stack((after_f0[:length], after_pyin[:length]))
        verified = _verify(wave, mixed, sample_rate, candidates, reference, before, after, bias=bias)
        if len(verified) == len(candidates):
            if phase_evidence is not None:
                mixed, after = _phase_calibrated_warp(
                    wave, mixed, sample_rate, candidates, reference, before, after, samples, measure, phase_evidence,
                )
            return mixed, [(start, end) for start, end, _ in verified], after
        candidates = verified
    return wave, [], before


def _reference_tracks(condition, source, pitch_shift, source_pyin, samples, measured):
    limit = len(condition)
    if source_pyin is None:
        source_pyin = estimate_local_pyin(source, 0, limit) * 2 ** (pitch_shift / 12)
    before_pyin = estimate_local_pyin(samples, 0, limit)
    size = min(limit, len(source_pyin), len(before_pyin))
    reference = np.stack((condition[:size], source_pyin[:size]))
    before = np.stack((measured[:size], before_pyin[:size]))
    return reference, before


def refine_turn_contour(wave, sample_rate, source, condition, pitch_shift, protected, measure, *, source_pyin=None):
    """Return a same-length waveform and the verified local pitch corrections."""
    limit = min(len(condition), len(protected), len(wave) * 100 // sample_rate)
    condition = condition[:limit]
    safe = (condition >= MIN_CONTOUR_HZ) & (condition <= MAX_CONDITION_HZ) & ~protected[:limit]
    if next(_motion_windows(_cents(condition), safe), None) is None:
        return wave, []

    samples, before_f0 = measure(wave)
    limit = min(limit, len(before_f0))
    condition = condition[:limit]
    output_pitch = before_f0[:limit]
    compatible = (output_pitch > 0) & (np.abs(_cents(condition) - _cents(output_pitch)) <= 115)
    if next(_motion_windows(_cents(condition), safe[:limit] & compatible), None) is None:
        return wave, []
    reference, before = _reference_tracks(condition, source, pitch_shift, source_pyin, samples, output_pitch)
    size = reference.shape[1]
    if size < CONTOUR_LENGTHS[0] + 2 * REGISTER_FADE_FRAMES:
        return wave, []
    candidates = _select_warps(reference, before, safe[:size])
    mixed, spans, _ = _apply_verified(wave, sample_rate, candidates, reference, before, measure,
                                      phase_evidence=(source, samples, pitch_shift))
    return mixed, spans


def refine_turn_extensions(wave, sample_rate, source, condition, pitch_shift, protected, measure, *, source_pyin=None):
    """Try low gestures and persistent pitch bias on the current output."""
    limit = min(len(condition), len(protected), len(wave) * 100 // sample_rate)
    condition = condition[:limit]
    cents = _cents(condition)
    allowed = (condition >= MIN_LOW_CONTOUR_HZ) & (condition <= MAX_CONDITION_HZ) & ~protected[:limit]
    if next(_motion_windows(cents, allowed, lengths=BIAS_LENGTHS, motion=55), None) is None and next(
        _motion_windows(cents, allowed, below=_cents(MIN_CONTOUR_HZ)), None,
    ) is None:
        return wave, [], []

    samples, measured = measure(wave)
    limit = min(limit, len(measured))
    condition, cents, measured, allowed = condition[:limit], cents[:limit], measured[:limit], allowed[:limit]
    error = cents - _cents(measured)
    compatible = allowed & (measured > 0) & (np.abs(error) <= 115)
    low_possible = next(_motion_windows(cents, compatible, below=_cents(MIN_CONTOUR_HZ)), None) is not None
    bias_possible = any(
        _stable_bias(error[None, start:end])
        for start, end in _motion_windows(cents, compatible, lengths=BIAS_LENGTHS, motion=55)
    )
    if not low_possible and not bias_possible:
        return wave, [], []

    reference, before = _reference_tracks(condition, source, pitch_shift, source_pyin, samples, measured)
    size = reference.shape[1]
    if size < CONTOUR_LENGTHS[0] + 2 * REGISTER_FADE_FRAMES:
        return wave, [], []
    allowed = allowed[:size]
    low = _select_warps(reference, before, allowed, low=True) if low_possible else []
    wave, low_spans, before = _apply_verified(wave, sample_rate, low, reference, before, measure,
                                             phase_evidence=(source, samples, pitch_shift))
    margin = 2 * REGISTER_FADE_FRAMES
    for start, end in low_spans:
        allowed[max(0, start - margin):end + margin] = False
    size = before.shape[1]
    reference = reference[:, :size]
    bias = _select_bias_shifts(reference, before, allowed[:size]) if bias_possible else []
    wave, bias_spans, _ = _apply_verified(wave, sample_rate, bias, reference, before, measure, bias=True)
    return wave, low_spans, bias_spans
