"""Local pitch-synchronous waveform overlap-add at fixed duration."""

import numpy as np

from modules.harmonic_pitch import harmonic_pitch, recover_harmonic_pitch
from modules.high_f0_repair import REGISTER_FADE_FRAMES, blend_turn_refinements, estimate_local_pyin
from modules.turn_contour import _cents, _motion_windows, _reference_tracks, _trusted_track_errors, _verify


_GESTURE_LENGTHS = (14, 20, 28, 38)
_VOICING_CONTEXT_FRAMES = 20


def _pitch_marks(wave, pitch, sample_rate):
    middle = len(wave) // 2
    period = sample_rate / pitch[middle]
    offset = round(period / 2)
    seed = middle - offset + int(np.argmax(np.abs(wave[middle - offset:middle + offset + 1])))
    sides = []
    for direction in (-1, 1):
        marks = [seed]
        confidence = []
        while True:
            last = marks[-1]
            period = sample_rate / pitch[last]
            expected = round(last + direction * period)
            search = max(2, round(0.16 * period))
            half = max(4, round(0.45 * period))
            if expected - search - half < 0 or expected + search + half >= len(wave):
                break
            anchor = wave[last - half:last + half + 1].astype(float)
            options = np.lib.stride_tricks.sliding_window_view(
                wave[expected - search - half:expected + search + half + 1], 2 * half + 1,
            ).astype(float)
            anchor -= np.mean(anchor)
            options -= np.mean(options, axis=1, keepdims=True)
            corr = np.sum(options * anchor, axis=1) / np.maximum(np.linalg.norm(options, axis=1) * np.linalg.norm(anchor), 1e-8)
            # The small offset penalty keeps marks on the expected harmonic cycle.
            peak = int(np.argmax(corr - 0.05 * (np.arange(len(corr)) / search - 1) ** 2))
            marks.append(expected - search + peak)
            confidence.append(corr[peak])
        if not confidence or np.mean(np.asarray(confidence) >= 0.60) < 0.80:
            return np.empty(0, dtype=int)
        sides.append(marks[1:])
    return np.asarray(sides[0][::-1] + [seed] + sides[1], dtype=int)


def pitch_synchronous_patch(wave, sample_rate, before_f0, correction_cents, start, end, *, margin=2):
    """Render one local patch; frame indices use the 100 Hz pitch grid."""
    context_start = max(0, start - margin - 5)
    context_end = min(len(before_f0) - 1, end + margin + 5)
    left = round(context_start * sample_rate / 100)
    right = round(context_end * sample_rate / 100)
    patch_left = round((start - margin) * sample_rate / 100) - left
    patch_right = round((end + margin) * sample_rate / 100) - left
    if patch_left < 0 or patch_right > right - left or right > len(wave):
        return None
    excerpt = wave[left:right]
    grid = np.arange(len(excerpt), dtype=float) * 100 / sample_rate + context_start
    voiced = before_f0[context_start:context_end + 1]
    # The caller has confirmed the core. Keep the guard bands within its pitch range.
    edge_pitch = np.pad(before_f0[start:end], (start - context_start, context_end - end + 1), mode="edge")
    pitch = np.interp(grid, np.arange(context_start, context_end + 1), np.where(voiced > 0, voiced, edge_pitch))
    if np.min(pitch) < 100 or np.max(pitch) > 1100:
        return None
    marks = _pitch_marks(excerpt, pitch, sample_rate)
    if len(marks) < 6 or marks[1] > patch_left or marks[-2] < patch_right:
        return None

    phase_grid = np.arange(marks[0], marks[-1] + 1)
    original = np.interp(phase_grid, marks, np.arange(len(marks)))
    change = np.interp(grid[phase_grid], np.arange(start, end), correction_cents, left=0, right=0)
    phase = np.r_[0, np.cumsum(np.diff(original) * np.exp2(change[1:] / 1200))]
    output_marks = np.interp(np.arange(1, int(phase[-1])), phase, phase_grid)
    nearest = np.searchsorted(marks, output_marks).clip(1, len(marks) - 2)
    nearest -= (np.abs(output_marks - marks[nearest - 1]) < np.abs(output_marks - marks[nearest])) & (nearest > 1)
    signal = np.zeros(len(excerpt))
    norm = np.zeros(len(excerpt))
    for pos, index in zip(output_marks, nearest):
        center = marks[index]
        width = min(center - marks[index - 1], marks[index + 1] - center)
        first = max(0, int(np.ceil(pos - width)))
        last = min(len(excerpt), int(np.floor(pos + width)) + 1)
        offset = np.arange(first, last) - pos
        weight = (1 + np.cos(np.pi * offset / width)) / 2
        samples = np.interp(center + offset, np.arange(center - width, center + width + 1),
                            excerpt[center - width:center + width + 1])
        signal[first:last] += weight * samples
        norm[first:last] += weight
    if np.any(norm[patch_left:patch_right] < 0.2):
        return None
    return (signal[patch_left:patch_right] / norm[patch_left:patch_right]).astype(wave.dtype)


def _select_periodic_gestures(reference, before, allowed):
    source_cents, errors, safe = _trusted_track_errors(
        reference, before, allowed, 125, source_tolerance=45, output_tolerance=55, max_error=170,
    )
    choices = []
    for start, end in _motion_windows(source_cents[0], safe, step=3, lengths=_GESTURE_LENGTHS, motion=70, margin=3):
        shape = source_cents[1, start:end]
        if np.ptp(shape) < 70 or np.count_nonzero(np.abs(np.diff(shape)) >= 12) < 3:
            continue
        error = np.min(np.mean(np.abs(errors[:, start:end]), axis=1))
        if error >= 17:
            choices.append((error, start, end))
    occupied = np.zeros(len(allowed), dtype=bool)
    kept = []
    for _, start, end in sorted(choices, reverse=True):
        region = slice(max(0, start - 5), end + 5)
        if np.any(occupied[region]):
            continue
        occupied[region] = True
        kept.append((start, end))
        if len(kept) == 4:
            break
    return sorted(kept)


def _verified_motion(reference, before, after, source_f0, old_f0, new_f0, start, end):
    supported = (source_f0 > 0) & (old_f0 > 0) & (new_f0 > 0)
    if np.count_nonzero(supported) < _minimum_support(start, end):
        return False
    harmonic_ref = _cents(source_f0[supported])
    old_error = _cents(old_f0[supported]) - harmonic_ref
    new_error = _cents(new_f0[supported]) - harmonic_ref
    if np.linalg.norm(old_error) - np.linalg.norm(new_error) < 3 * np.sqrt(len(old_error)):
        return False

    # Compare signed pitch movements over 20 ms as well as absolute F0.
    expected = _cents(reference[:, start:end])
    old_error = _cents(before[:, start:end]) - expected
    new_error = _cents(after[:, start:end]) - expected
    old_motion = np.sqrt(np.mean((old_error[:, 2:] - old_error[:, :-2]) ** 2, axis=1))
    new_motion = np.sqrt(np.mean((new_error[:, 2:] - new_error[:, :-2]) ** 2, axis=1))
    return bool(np.all(new_motion <= old_motion + 2))


def _minimum_support(start, end):
    return max(8, 0.6 * (end - start))


def _preserves_nearby_voicing(reference, before, after, start, end):
    # Pitch trackers use surrounding audio and can change their decisions beyond the fade.
    left = max(0, start - _VOICING_CONTEXT_FRAMES)
    right = min(after.shape[1], end + _VOICING_CONTEXT_FRAMES)
    local = slice(left, right)
    ref = reference[:, local] > 0
    old = before[:, local] > 0
    new = after[:, local] > 0
    reliable = ref[0] == ref[1]
    return not np.any(reliable & (old == ref) & (new != ref))


def refine_periodic_gestures(wave, sample_rate, source, condition, pitch_shift, protected, measure, *, source_pyin=None):
    """Try cycle-aligned reconstruction only where the current gesture still misses pitch."""
    size = min(len(condition), len(protected), len(wave) * 100 // sample_rate)
    condition = condition[:size]
    condition_cents = _cents(condition)
    allowed = (condition >= 125) & (condition <= 1100) & ~protected[:size]
    if next(_motion_windows(condition_cents, allowed, lengths=_GESTURE_LENGTHS, motion=70), None) is None:
        return wave, []
    samples, pitch = measure(wave)
    size = min(size, len(pitch))
    raw_error = np.abs(condition_cents[:size] - _cents(pitch[:size]))
    eligible = allowed[:size] & (pitch[:size] > 0) & (raw_error <= 170)
    if not any(np.mean(raw_error[start:end]) >= 17 for start, end in _motion_windows(
        condition_cents[:size], eligible, lengths=_GESTURE_LENGTHS, motion=70,
    )):
        return wave, []
    reference, before = _reference_tracks(condition[:size], source, pitch_shift, source_pyin, samples, pitch)
    spans = _select_periodic_gestures(reference, before, eligible[:reference.shape[1]])
    if not spans:
        return wave, []

    reference_anchor = np.sqrt(reference[0] * reference[1])
    output_anchor = np.sqrt(before[0] * before[1])
    shift = 2 ** (pitch_shift / 12)
    source_anchor = reference_anchor / shift
    proposed = wave.copy()
    evidence = {}
    margin = REGISTER_FADE_FRAMES
    for start, end in spans:
        source_f0 = harmonic_pitch(source, source_anchor, start, end)
        old_f0 = harmonic_pitch(samples, output_anchor, start, end)
        reliable = (source_f0 > 0) & (old_f0 > 0)
        adaptive = np.count_nonzero(reliable) < _minimum_support(start, end)
        if adaptive:
            source_f0 = recover_harmonic_pitch(source, source_anchor, start, source_f0)
            old_f0 = recover_harmonic_pitch(samples, output_anchor, start, old_f0)
            reliable = (source_f0 > 0) & (old_f0 > 0)
            if np.count_nonzero(reliable) < _minimum_support(start, end):
                continue
        source_f0 *= shift
        residual = (_cents(reference[:, start:end]) - _cents(before[:, start:end])).mean(axis=0)
        residual[reliable] = 0.65 * (_cents(source_f0[reliable]) - _cents(old_f0[reliable])) + 0.35 * residual[reliable]
        residual = np.convolve(np.pad(residual, 2, mode="edge"), np.array([1, 2, 3, 2, 1]) / 9, mode="valid")
        taper = np.ones(end - start)
        ramp = np.sin(np.linspace(0, np.pi / 2, 4)) ** 2
        taper[:4], taper[-4:] = ramp, ramp[::-1]
        patch = pitch_synchronous_patch(wave, sample_rate, output_anchor, np.clip(residual, -95, 95) * taper,
                                        start, end, margin=margin)
        if patch is None:
            continue
        left, right = round((start - margin) * sample_rate / 100), round((end + margin) * sample_rate / 100)
        proposed[left:right] = patch
        evidence[start, end] = source_f0, old_f0, adaptive

    kept = list(evidence)
    for _ in range(2):
        if not kept:
            break
        mixed = blend_turn_refinements(wave, proposed, sample_rate, kept)
        samples, pitch = measure(mixed)
        pyin = estimate_local_pyin(samples, 0, reference.shape[1])
        size = min(len(pitch), len(pyin), reference.shape[1])
        after = np.stack((pitch[:size], pyin[:size]))
        accepted = _verify(wave, mixed, sample_rate, [(a, b, 0) for a, b in kept], reference, before, after, bias=True)
        verified = []
        after_anchor = np.sqrt(after[0] * after[1])
        for start, end, _ in accepted:
            if not _preserves_nearby_voicing(reference, before, after, start, end):
                continue
            source_f0, old_f0, adaptive = evidence[start, end]
            new_f0 = harmonic_pitch(samples, after_anchor, start, end)
            if adaptive:
                new_f0 = recover_harmonic_pitch(samples, after_anchor, start, new_f0)
            if _verified_motion(reference, before, after, source_f0, old_f0, new_f0, start, end):
                verified.append((start, end))
        if verified == kept:
            return mixed, kept
        kept = verified
    return wave, []
