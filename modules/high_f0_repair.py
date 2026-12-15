"""Conservative half-frequency repair for RMVPE on 16 kHz lead vocals."""

import numpy as np


SAMPLE_RATE = 16000
HOP = 160
WINDOW = 768
FFT_SIZE = 4096
OCTAVE_TOLERANCE = 240
MIN_RUN = 3
MAX_RUN = 35
ANCHOR_FRAMES = 3
EDGE_ANCHOR_FRAMES = 6
MAX_EDGE_FRAMES = 12
EDGE_TOLERANCE = 120
EDGE_HARMONICS_DB = 2.5
MIN_ANALYSIS_HZ = 65
MAX_CONDITION_HZ = 1100
OUTPUT_TOLERANCE = 180
CONTEXT_FRAMES = 10
MIN_REGISTER_HZ = 400
MIN_EXTENDED_REGISTER_HZ = 330
MIN_REGISTER_RUN = 2
MIN_REGISTER_GUIDANCE_RUN = 5
SHORT_REGISTER_WINDOW = 384
REGISTER_FADE_FRAMES = 2
MIN_REGISTER_SHIFT_RUN = 20
REGISTER_SHIFT_CONTEXT = 20


def _pitch_distance(first, second):
    return np.abs(1200 * np.log2(first / second))


def _octave_jumps(pitch):
    voiced = (pitch[:-1] > 0) & (pitch[1:] > 0)
    jumps = np.zeros(len(pitch) - 1)
    jumps[voiced] = 1200 * np.log2(pitch[1:][voiced] / pitch[:-1][voiced])
    starts = np.flatnonzero(np.abs(jumps + 1200) <= OCTAVE_TOLERANCE) + 1
    ends = np.flatnonzero(np.abs(jumps - 1200) <= OCTAVE_TOLERANCE) + 1
    return starts, ends


def _half_frequency_runs(pitch, starts, ends):
    """Find brief voiced drops bracketed by two upper-octave anchors."""
    for start in starts:
        possible_end = np.searchsorted(ends, start, side="right")
        if possible_end == len(ends):
            break
        end = ends[possible_end]
        if not MIN_RUN <= end - start <= MAX_RUN:
            continue
        if start < ANCHOR_FRAMES or end + ANCHOR_FRAMES > len(pitch):
            continue
        before = pitch[start - ANCHOR_FRAMES:start]
        after = pitch[end:end + ANCHOR_FRAMES]
        low = pitch[start:end]
        if np.any(before <= 0) or np.any(after <= 0) or np.any(low < MIN_ANALYSIS_HZ):
            continue
        proposed = 2 * low
        if np.any(proposed > MAX_CONDITION_HZ):
            continue
        if _pitch_distance(np.median(before), proposed[0]) > OCTAVE_TOLERANCE:
            continue
        if _pitch_distance(np.median(after), proposed[-1]) > OCTAVE_TOLERANCE:
            continue
        if np.any(_pitch_distance(proposed, np.median(proposed)) > OCTAVE_TOLERANCE):
            continue
        yield start, end


def _even_harmonic_ratio(samples, low_pitch, start, end, *, window=WINDOW, pad_edges=False):
    """Return dB of even to odd harmonics on a candidate lower octave grid."""
    centers = np.arange(start, end) * HOP
    half_window = window // 2
    if not len(samples) or centers[0] < 0 or centers[-1] > len(samples):
        return None
    indices = centers[:, None] + np.arange(-half_window, half_window)
    if centers[0] < half_window or centers[-1] + half_window > len(samples):
        if not pad_edges:
            return None
        inside = (indices >= 0) & (indices < len(samples))
        frames = np.zeros(indices.shape)
        frames[inside] = samples[indices[inside]]
    else:
        frames = samples[indices].astype(float)
    frames -= frames.mean(axis=1, keepdims=True)
    if np.median(np.mean(frames ** 2, axis=1)) < 1e-6:
        return None
    power = np.abs(np.fft.rfft(frames * np.hanning(window), n=FFT_SIZE, axis=1)) ** 2
    low = low_pitch[:, None]
    harmonics = low * np.arange(1, 13)
    width = np.minimum(low * 0.25, np.maximum(18, harmonics * 0.025))
    frequencies = np.fft.rfftfreq(FFT_SIZE, d=1 / SAMPLE_RATE)
    peaks = np.empty_like(harmonics)
    for harmonic in range(harmonics.shape[1]):
        band = np.abs(frequencies[None, :] - harmonics[:, harmonic, None]) <= width[:, harmonic, None]
        peaks[:, harmonic] = np.where(band, power, 0).max(axis=1)
    odd = peaks[:, 0::2].sum(axis=1)
    even = peaks[:, 1::2].sum(axis=1)
    return 10 * np.log10((even + 1e-12) / (odd + 1e-12))


def _supports_upper_octave(ratio_db):
    return ratio_db is not None and np.median(ratio_db) >= 4.5 and np.mean(ratio_db >= 2) >= 0.7


def _note_edge_runs(samples, pitch, starts, ends, *, onset):
    """Check a quiet attack or release against the stable part of the note."""
    order = -1 if onset else 1
    for edge in ends if onset else starts:
        if onset:
            anchor_start, anchor_end = edge, edge + EDGE_ANCHOR_FRAMES
            low_start, low_end = max(0, edge - MAX_EDGE_FRAMES - 1), edge
            other = np.searchsorted(starts, edge) - 1
            paired = other >= 0 and edge - starts[other] <= MAX_RUN
        else:
            anchor_start, anchor_end = edge - EDGE_ANCHOR_FRAMES, edge
            low_start, low_end = edge, min(len(pitch), edge + MAX_EDGE_FRAMES + 1)
            other = np.searchsorted(ends, edge, side="right")
            paired = other < len(ends) and ends[other] - edge <= MAX_RUN
        if paired or anchor_start < 0 or anchor_end > len(pitch):
            continue

        low = pitch[low_start:low_end][::order]
        nearest = low[0]
        if nearest < MIN_ANALYSIS_HZ:
            continue
        anchor = pitch[anchor_start:anchor_end]
        if np.any(anchor <= 0) or np.any(_pitch_distance(anchor, 2 * nearest) > EDGE_TOLERANCE):
            continue
        anchor_ratio = _even_harmonic_ratio(samples, anchor / 2, anchor_start, anchor_end)
        if anchor_ratio is None or np.median(anchor_ratio) < 6:
            continue

        stable = ((low >= MIN_ANALYSIS_HZ) & (2 * low <= MAX_CONDITION_HZ)
                  & (_pitch_distance(np.maximum(low, 1), nearest) <= EDGE_TOLERANCE))
        limit = np.count_nonzero(np.logical_and.accumulate(stable))
        if limit < MIN_RUN:
            continue
        start, end = (edge - limit, edge) if onset else (edge, edge + limit)
        ratio = _even_harmonic_ratio(samples, pitch[start:end], start, end)
        if ratio is None:
            continue
        length = np.count_nonzero(np.logical_and.accumulate(ratio[::order] >= EDGE_HARMONICS_DB))
        if not MIN_RUN <= length <= MAX_EDGE_FRAMES:
            continue

        start, end = (edge - length, edge) if onset else (edge, edge + length)
        anchor_power = np.mean(samples[anchor_start * HOP:anchor_end * HOP] ** 2)
        edge_power = np.mean(samples[start * HOP:end * HOP] ** 2)
        if edge_power <= 0.5 * anchor_power:
            yield start, end


def repair_high_f0(samples, pitch):
    """Propose doubled F0 for source-side half-frequency runs on a 10 ms grid."""
    fixed = pitch.copy()
    if len(pitch) < 2:
        return fixed
    starts, ends = _octave_jumps(pitch)
    for start, end in _half_frequency_runs(pitch, starts, ends):
        if _supports_upper_octave(_even_harmonic_ratio(samples, pitch[start:end], start, end)):
            fixed[start:end] *= 2
    for onset in (False, True):
        for start, end in _note_edge_runs(samples, pitch, starts, ends, onset=onset):
            if np.all(fixed[start:end] == pitch[start:end]):
                fixed[start:end] = 2 * pitch[start:end]
    return fixed


def _runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _matches(measured, expected):
    voiced = measured > 0
    matches = np.zeros(len(measured), dtype=bool)
    matches[voiced] = _pitch_distance(measured[voiced], expected[voiced]) <= OUTPUT_TOLERANCE
    return matches


def select_output_repairs(samples, output_f0, original, proposed):
    """Keep source proposals only where the baseline WAV also went low."""
    accepted = original.copy()
    for start, end in _runs(proposed != original):
        low = original[start:end]
        if (
            end > len(output_f0)
            or np.any(low < MIN_ANALYSIS_HZ)
            or np.any(proposed[start:end] > MAX_CONDITION_HZ)
        ):
            continue
        measured = output_f0[start:end]
        matches = _matches(measured, low)
        if np.count_nonzero(matches) * 2 < end - start:
            continue
        ratio = _even_harmonic_ratio(samples, np.where(matches, measured, low), start, end)
        if ratio is not None and np.median(ratio) < 4.5:
            accepted[start:end] = proposed[start:end]
    return accepted


def verify_output_repair(samples, baseline_f0, repaired_f0, original, accepted):
    """Require the higher octave in the repaired WAV and screen for spillover."""
    spans = _runs(accepted != original)
    if not len(spans):
        return False
    for start, end in spans:
        if end > len(repaired_f0):
            return False
        high = accepted[start:end]
        measured = repaired_f0[start:end]
        matches = _matches(measured, high)
        previous = _matches(baseline_f0[start:end], high)
        count = np.count_nonzero(matches)
        if count * 3 < 2 * (end - start) or count - np.count_nonzero(previous) < 2:
            return False
        ratio = _even_harmonic_ratio(samples, np.where(matches, measured, high) / 2, start, end)
        if not _supports_upper_octave(ratio):
            return False

    length = min(len(baseline_f0), len(repaired_f0))
    before, after = baseline_f0[:length], repaired_f0[:length]
    outside = (before > 0) & (after > 0)
    for start, end in spans:
        outside[max(0, start - CONTEXT_FRAMES):end + CONTEXT_FRAMES] = False
    jumps = np.zeros(length, dtype=bool)
    jumps[outside] = np.abs(_pitch_distance(before[outside], after[outside]) - 1200) <= OUTPUT_TOLERANCE
    return not any(end - start >= 5 for start, end in _runs(jumps))


def register_mask(source, condition, *, minimum_hz=MIN_REGISTER_HZ):
    # The converted note can enter the high register after transposition.
    return ((source >= 2 * MIN_ANALYSIS_HZ) & (source <= MAX_CONDITION_HZ)
            & (condition >= minimum_hz) & (condition <= MAX_CONDITION_HZ))


def estimate_local_pyin(samples, start, end):
    """Measure a short interval on the 10 ms grid with surrounding audio."""
    import librosa

    first = max(0, start - 25)
    last = min(len(samples), (end + 25) * HOP)
    pitch, voiced, _ = librosa.pyin(
        samples[first * HOP:last], sr=SAMPLE_RATE, fmin=65, fmax=MAX_CONDITION_HZ,
        frame_length=WINDOW, hop_length=HOP, center=True, fill_na=0.0,
    )
    return np.where(voiced, pitch, 0.0)[start - first:end - first]


def _register_harmonics(samples, low_pitch, start, end):
    window = SHORT_REGISTER_WINDOW if end - start < MIN_REGISTER_GUIDANCE_RUN else WINDOW
    return _even_harmonic_ratio(samples, low_pitch, start, end, window=window, pad_edges=True)


def _pyin_confirms(samples, expected, start, end):
    pitch = estimate_local_pyin(samples, start, end)
    return len(pitch) == len(expected) and np.mean(_matches(pitch, expected)) >= 2 / 3


def fast_high_pitch_frames(pitch):
    if not len(pitch):
        return np.zeros(0, dtype=bool)
    high = (pitch >= MIN_REGISTER_HZ) & (pitch <= MAX_CONDITION_HZ)
    movement = _pitch_distance(np.maximum(pitch[1:], 1), np.maximum(pitch[:-1], 1))
    return np.r_[False, high[1:] & high[:-1] & (movement >= 18) & (movement < 200)]


def measure_alignment_pyin(source_samples, condition, pitch_shift, before, after):
    before_samples, before_f0 = before
    after_samples, after_f0 = after
    return (
        estimate_local_pyin(source_samples, 0, len(condition)) * 2 ** (pitch_shift / 12),
        estimate_local_pyin(before_samples, 0, len(before_f0)),
        estimate_local_pyin(after_samples, 0, len(after_f0)),
    )


def prefer_aligned_pitch(source_samples, condition, pitch_shift, before, after, *, pyin=None):
    """Choose the aligned render only on a measured gain without new gross errors."""
    before_f0, after_f0 = before[1], after[1]
    if pyin is None:
        pyin = measure_alignment_pyin(source_samples, condition, pitch_shift, before, after)
    source, old, new = pyin
    size = min(map(len, (source, condition, old, new, before_f0, after_f0)))
    if size < 8:
        return False
    source, condition, old, new, before_f0, after_f0 = (
        x[:size] for x in (source, condition, old, new, before_f0, after_f0)
    )
    ref = np.maximum(source, 1)
    voiced = (source > 0) & (condition > 0) & (_pitch_distance(np.maximum(condition, 1), ref) <= 75)
    old_error, new_error = _pitch_distance(np.maximum(old, 1), ref), _pitch_distance(np.maximum(new, 1), ref)
    old_rmvpe = _pitch_distance(np.maximum(before_f0, 1), ref)
    new_rmvpe = _pitch_distance(np.maximum(after_f0, 1), ref)
    previously_correct = voiced & (old > 0) & (before_f0 > 0) & (old_error <= 100) & (old_rmvpe <= 100)
    lost_voice = (new <= 0) & (after_f0 <= 0)
    new_gross_error = (new > 0) & (after_f0 > 0) & (new_error > 200) & (new_rmvpe > 200)
    if np.any(previously_correct & (lost_voice | new_gross_error)):
        return False

    fast = fast_high_pitch_frames(source) & voiced & np.r_[False, voiced[:-1]]
    old_agrees = (old > 0) & (before_f0 > 0) & (_pitch_distance(np.maximum(old, 1), np.maximum(before_f0, 1)) <= 100)
    new_agrees = (new > 0) & (after_f0 > 0) & (_pitch_distance(np.maximum(new, 1), np.maximum(after_f0, 1)) <= 100)
    paired = fast & old_agrees & new_agrees
    count = np.count_nonzero(paired)
    if count < 8 or count < 0.75 * np.count_nonzero(fast & old_agrees):
        return False
    gain = np.minimum(old_error[paired], 200) - np.minimum(new_error[paired], 200)
    return np.mean(gain) >= 1.5


def _turn_pitch_gain(reference, before_f0, before_pyin, after_f0, after_pyin, start, end, *, refined=False):
    left = max(0, start - REGISTER_FADE_FRAMES)
    right = min(len(reference), end + REGISTER_FADE_FRAMES)
    region = slice(left, right)
    expected = reference[region]
    old, new = before_pyin[region], after_pyin[region]
    old_f0, new_f0 = before_f0[region], after_f0[region]

    def distance(a, b):
        return _pitch_distance(np.maximum(a, 1), np.maximum(b, 1))

    old_error, new_error = distance(old, expected), distance(new, expected)
    new_rmvpe_error = distance(new_f0, expected)
    voiced = expected >= MIN_REGISTER_HZ
    old_valid = voiced & (old > 0) & (old_f0 > 0) & (distance(old, old_f0) <= 100)
    new_valid = voiced & (new > 0) & (new_f0 > 0) & (distance(new, new_f0) <= 100)
    regressed = ~new_valid | (new_error > 120) | (new_rmvpe_error > 120)
    if np.any(old_valid & (old_error <= 100) & regressed):
        return 0.0
    core = slice(start - left, end - left)
    paired = (old_valid & new_valid)[core]
    if np.count_nonzero(paired) < max(6, 0.8 * (end - start)):
        return 0.0
    near_target = new_valid & (new_error <= 100) & (new_rmvpe_error <= 120)
    if np.count_nonzero(near_target[core]) < 0.8 * (end - start):
        return 0.0
    old_mae = np.mean(old_error[core][paired])
    new_mae = np.mean(new_error[core][paired])
    gain = old_mae - new_mae
    if gain < 4 or new_mae > 0.85 * old_mae:
        return 0.0
    if refined:
        if np.any(old_valid & ~new_valid):
            return 0.0
        old_rmvpe_error = distance(old_f0, expected)
        if np.mean((old_rmvpe_error - new_rmvpe_error)[core][paired]) < 3:
            return 0.0
    return gain


def select_turn_repairs(source, condition, before_f0, before_pyin, after_f0, after_pyin, protected):
    """Find continuous pitch gestures where the other render follows the source better."""
    size = min(map(len, (source, condition, before_f0, before_pyin, after_f0, after_pyin, protected)))
    if size < 7:
        return np.empty(0), []
    reference = source[:size].copy()
    agreement = _pitch_distance(np.maximum(reference, 1), np.maximum(condition[:size], 1)) <= 75
    reference[~agreement | (condition[:size] < MIN_REGISTER_HZ)] = 0
    fast = fast_high_pitch_frames(reference)
    # Include the nearby extrema, where pitch speed briefly drops to zero.
    movement = np.convolve(np.pad(fast, 2), np.ones(5), mode="valid") > 0
    voiced = (reference >= MIN_REGISTER_HZ) & (reference <= MAX_CONDITION_HZ)
    unsafe = ~voiced | protected[:size]
    jumps = _pitch_distance(np.maximum(reference[1:], 1), np.maximum(reference[:-1], 1)) >= 200
    unsafe[:-1] |= jumps
    unsafe[1:] |= jumps
    guard = REGISTER_FADE_FRAMES
    unsafe = np.convolve(np.pad(unsafe, guard, constant_values=True), np.ones(2 * guard + 1), mode="valid") > 0
    spans = [
        (start, end) for start, end in _runs(movement & ~unsafe)
        if end - start >= 7 and np.count_nonzero(fast[start:end]) >= 3
        and _turn_pitch_gain(reference, before_f0, before_pyin, after_f0, after_pyin, start, end)
    ]
    return reference, spans


def select_turn_refinements(reference, before_f0, before_pyin, after_f0, after_pyin, protected):
    """Find shorter stretches of a slide with gains confirmed by both trackers."""
    size = min(map(len, (reference, before_f0, before_pyin, after_f0, after_pyin, protected)))
    reference = reference[:size]
    if size < 11:
        return []
    cents = 1200 * np.log2(np.maximum(reference, 1))
    safe = (reference >= MIN_REGISTER_HZ) & (reference <= MAX_CONDITION_HZ) & ~protected[:size]
    jumps = np.abs(np.diff(cents)) >= 200
    safe[:-1] &= ~jumps
    safe[1:] &= ~jumps
    expected = np.maximum(reference, 1)
    old_error = _pitch_distance(np.maximum(before_pyin[:size], 1), expected)
    new_error = _pitch_distance(np.maximum(after_pyin[:size], 1), expected)
    # Even if every worsening frame is ignored, there must be enough gain to pass review.
    possible_gain = np.maximum(old_error - new_error, 0)
    gain_prefix = np.r_[0, np.cumsum(np.where(np.isfinite(possible_gain), possible_gain, 0), dtype=np.float64)]
    guard = REGISTER_FADE_FRAMES
    candidates = []
    for left, right in _runs(safe):
        if right - left < 7 + 2 * guard:
            continue
        core = cents[left + guard:right - guard]
        for length in range(7, min(18, len(core)) + 1):
            starts = np.arange(left + guard, right - guard - length + 1)
            upper_bound = gain_prefix[starts + length] - gain_prefix[starts]
            promising = np.flatnonzero(upper_bound >= 3.9 * max(6, 0.8 * length))
            if not len(promising):
                continue
            windows = np.lib.stride_tricks.sliding_window_view(core, length)
            moving = np.ptp(windows[promising], axis=1) >= 65
            for start in starts[promising[moving]].tolist():
                end = start + length
                gain = _turn_pitch_gain(reference, before_f0, before_pyin, after_f0, after_pyin, start, end, refined=True)
                if gain:
                    candidates.append((gain, start, end))

    spans = []
    occupied = np.zeros(size, dtype=bool)
    for _, start, end in sorted(candidates, reverse=True):
        fade = slice(start - guard, end + guard)
        if not np.any(occupied[fade]):
            spans.append((start, end))
            occupied[fade] = True
    return sorted(spans)


def blend_turn_refinements(before, alternate, sample_rate, spans):
    """Match the existing amplitude envelope before crossfading into a slide."""
    matched = alternate.copy()
    guard = REGISTER_FADE_FRAMES
    for start, end in spans:
        edges = np.rint(np.arange(start - guard, end + guard + 1) * sample_rate / 100).astype(int)
        gains = []
        for left, right in zip(edges[:-1], edges[1:]):
            old_level = np.linalg.norm(before[left:right])
            new_level = np.linalg.norm(alternate[left:right])
            gains.append(np.clip(old_level / max(new_level, 1e-8), 0.5, 2.0))
        indexes = np.arange(edges[0], min(edges[-1], len(alternate)))
        centers = (edges[:-1] + edges[1:]) / 2
        matched[indexes] *= np.interp(indexes, centers, gains)
    return blend_register_repairs(before, matched, sample_rate, spans)


def verify_turn_repairs(reference, before, mixed, before_f0, before_pyin, measurement, sample_rate, spans, *, refined=False):
    """Recheck the blended audio, including loudness through both fades."""
    mixed_samples, after_pitch = measurement
    after_pyin = estimate_local_pyin(mixed_samples, 0, len(reference))
    size = min(len(reference), len(after_pitch), len(after_pyin))
    verified = []
    for start, end in spans:
        if end + REGISTER_FADE_FRAMES > size or not _turn_pitch_gain(
            reference[:size], before_f0, before_pyin, after_pitch, after_pyin, start, end, refined=refined,
        ):
            continue
        for frame in range(start - REGISTER_FADE_FRAMES, end + REGISTER_FADE_FRAMES):
            left = round(frame * sample_rate / 100)
            right = round((frame + 1) * sample_rate / 100)
            if right > len(before):
                break
            old_power = np.mean(before[left:right] ** 2)
            new_power = np.mean(mixed[left:right] ** 2)
            if not 0.25 * old_power <= new_power <= 4 * old_power:
                break
            if refined and np.max(np.abs(mixed[left:right])) > max(1.0, np.max(np.abs(before[left:right]))):
                break
        else:
            verified.append((start, end))
    return verified


def select_register_repairs(source_wave, output_wave, source, condition, output_f0):
    """Find output octave drops when the source pitch is already right."""
    size = min(len(source), len(output_f0))
    source, condition, measured = source[:size], condition[:size], output_f0[:size]
    half = _matches(measured, np.maximum(condition, 1) / 2)
    high = register_mask(source, condition)
    lower_band = register_mask(source, condition, minimum_hz=MIN_EXTENDED_REGISTER_HZ) & ~high
    runs = [(s, e, False) for s, e in _runs(high & half)]
    runs.extend((s, e, True) for s, e in _runs(lower_band & half))
    spans = []
    for start, end, extended in runs:
        if end - start < MIN_REGISTER_RUN:
            continue
        two_frames = end - start == 2
        short = end - start < MIN_REGISTER_GUIDANCE_RUN
        if extended and short:
            continue
        source_ratio = _register_harmonics(source_wave, source[start:end] / 2, start, end)
        if source_ratio is None:
            continue
        if not extended and (np.median(source_ratio) < 12 or np.mean(source_ratio >= 8) < 0.8):
            continue
        if two_frames and (np.min(source_ratio) < 18 or not _pyin_confirms(source_wave, source[start:end], start, end)):
            continue
        output_ratio = _register_harmonics(output_wave, measured[start:end], start, end)
        if output_ratio is None:
            continue
        median_ratio = np.median(output_ratio)
        if extended:
            source_pyin = estimate_local_pyin(source_wave, start, end)
            output_pyin = estimate_local_pyin(output_wave, start, end)
            if len(source_pyin) == len(output_pyin) == end - start:
                confirmed = ((source_ratio >= 12) & (output_ratio < 13)
                             & _matches(source_pyin, source[start:end])
                             & _matches(output_pyin, condition[start:end] / 2))
                spans.extend((start + a, start + b) for a, b in _runs(confirmed)
                             if b - a >= MIN_REGISTER_GUIDANCE_RUN)
            continue
        if two_frames:
            # Both trackers must agree on both frames when harmonics of the
            # upper octave are still prominent in the baseline waveform.
            if np.max(output_ratio) >= 13:
                continue
        elif median_ratio >= (10 if short else 13):
            if not short:
                expected_low = condition[start:end] / 2
                independent = estimate_local_pyin(output_wave, start, end)
                if len(independent) == len(expected_low):
                    confirmed = ((source_ratio >= 12) & (output_ratio < 10)
                                 & _matches(independent, expected_low))
                    spans.extend((start + a, start + b) for a, b in _runs(confirmed)
                                 if b - a >= MIN_REGISTER_GUIDANCE_RUN)
            continue
        # A longer span with prominent upper harmonics is ambiguous without
        # an independent tracker placing it in the lower octave as well.
        if (short or median_ratio >= 10) and not _pyin_confirms(
            output_wave, condition[start:end] / 2, start, end,
        ):
            continue
        spans.append((start, end))
    return sorted(spans)


def verify_register_repairs(samples, measured, condition, spans, *, require_pyin=False):
    """Keep only spans that returned to a clear upper octave in the actual WAV."""
    verified = []
    for start, end in spans:
        if end > len(measured):
            continue
        expected = condition[start:end]
        pitch = measured[start:end]
        matches = _matches(pitch, expected)
        if np.mean(matches) < 0.8:
            continue
        ratio = _register_harmonics(samples, np.where(matches, pitch, expected) / 2, start, end)
        if ratio is None or np.median(ratio) < 12 or np.mean(ratio >= 8) < 0.8:
            continue
        independent = require_pyin or end - start < MIN_REGISTER_GUIDANCE_RUN or np.any(expected < MIN_REGISTER_HZ)
        if independent and not _pyin_confirms(samples, expected, start, end):
            continue
        verified.append((start, end))
    return verified


def blend_register_repairs(original, repaired, sample_rate, spans):
    """Replace verified regions with 20 ms fades into the surrounding audio."""
    weights = np.zeros(len(original), dtype=np.float32)
    for start, end in spans:
        left = round((start - REGISTER_FADE_FRAMES) * sample_rate / 100)
        right = round((end + REGISTER_FADE_FRAMES) * sample_rate / 100)
        first, last = max(left, 0), min(right, len(original))
        frame_times = np.arange(first, last) * (100 / sample_rate)
        edge = np.minimum(frame_times - start, end - frame_times)
        ramp = np.clip(1 + edge / REGISTER_FADE_FRAMES, 0, 1)
        weights[first:last] = np.maximum(weights[first:last], 0.5 - 0.5 * np.cos(np.pi * ramp))
    return original + weights * (repaired - original)


def suppress_lower_octave(samples, pitch, sample_rate, spans):
    """Average neighboring upper-octave cycles to attenuate the subharmonic."""
    repaired = samples.copy()
    samples_per_frame = sample_rate / 100
    margin = REGISTER_FADE_FRAMES + 1
    for start, end in spans:
        left = max(0, round((start - margin) * samples_per_frame))
        right = min(len(samples), round((end + margin) * samples_per_frame))
        positions = np.arange(left, right)
        high = np.interp(positions, np.arange(start, end) * samples_per_frame, 2 * pitch[start:end])
        phase = np.cumsum(high) / sample_rate
        original = samples[left:right]
        averaged = 0.5 * original + 0.25 * (
            np.interp(phase - 1, phase, original) + np.interp(phase + 1, phase, original)
        )
        core = slice(round(start * samples_per_frame) - left, round(end * samples_per_frame) - left)
        gain = np.linalg.norm(original[core]) / (np.linalg.norm(averaged[core]) + 1e-8)
        if gain <= 2:
            repaired[left:right] = averaged * min(gain, 1.5)
    return repaired


def _rubberband_pitch_shift(samples, sample_rate, ratio):
    """Return raw float32 audio, or None when the optional filter is unavailable."""
    import subprocess

    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "f32le",
        "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0", "-af",
        f"rubberband=pitch={ratio:.8g}:formant=preserved:window=short:pitchq=quality", "-f", "f32le", "pipe:1",
    ]
    try:
        result = subprocess.run(cmd, input=samples.astype("<f4", copy=False).tobytes(),
                                capture_output=True, check=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout


def _short_window_pitch(samples, start, end, window):
    import librosa

    first = max(0, start - 4)
    last = min(len(samples), (end + 4) * HOP)
    pitch = librosa.yin(samples[first * HOP:last], sr=SAMPLE_RATE, fmin=110,
                        fmax=MAX_CONDITION_HZ, frame_length=window, hop_length=HOP)
    return pitch[start - first:end - first]


def _shift_octave_patch(wave, sample_rate, start, end, *, padding=5, maximum_gain=1.5, ratio=2):
    left = max(0, round((start - padding) * sample_rate / 100))
    right = min(len(wave), round((end + padding) * sample_rate / 100))
    fade = REGISTER_FADE_FRAMES
    first, last = round((start - fade) * sample_rate / 100), round((end + fade) * sample_rate / 100)
    if first < left or last > right:
        return None
    shifted_bytes = _rubberband_pitch_shift(wave[left:right], sample_rate, ratio)
    if shifted_bytes is None or len(shifted_bytes) < 4 * (last - left):
        return None
    shifted = np.frombuffer(shifted_bytes, dtype="<f4", count=last - left)[first - left:]
    gain = np.linalg.norm(wave[first:last]) / max(np.linalg.norm(shifted), 1e-8)
    if not 0.67 <= gain <= maximum_gain or not np.all(np.abs(shifted * gain) <= 1):
        return None
    proposal = wave.copy()
    proposal[first:last] = shifted * gain
    return blend_register_repairs(wave, proposal, sample_rate, [(start, end)])


def _recover_untracked_release(wave, samples, pitch, sample_rate, source, source_pitch, reference,
                               protected, start, end, measure):
    expected = reference[start:end]
    if np.any(protected[start:end]) or not np.all(_matches(pitch[start - 3:start], reference[start - 3:start])):
        return None
    windows = (384, 512)
    tracks = np.stack([_short_window_pitch(samples, start, end, width) for width in windows])
    half = np.all(_pitch_distance(tracks, expected / 2) <= 220, axis=0)
    missing = half & (pitch[start:end] <= 0)
    if np.count_nonzero(half) < 3 or not np.any(missing):
        return None
    leading = int(np.argmax(half))
    if leading:
        start += leading
        expected, tracks = expected[leading:], tracks[:, leading:]
        half, missing = half[leading:], missing[leading:]
    source_ratio = _even_harmonic_ratio(source, source_pitch[start:end] / 2, start, end, window=384)
    old_ratio = _even_harmonic_ratio(samples, expected / 2, start, end, window=384)
    if source_ratio is None or old_ratio is None or np.median(old_ratio[half]) >= 6:
        return None
    if np.median(source_ratio[half]) < 14:
        source_voiced = estimate_local_pyin(source, start, end)
        if not np.all(_matches(source_voiced, source_pitch[start:end])[missing]) or np.min(source_ratio[missing]) <= 0:
            return None

    ratio = float(np.clip(np.percentile(expected[missing] / tracks[:, missing], 75), 1.80, 2.25))
    choices = [(2, 5)]
    if abs(ratio - 2) >= 0.07:
        choices.extend(((0.5 * (2 + ratio), 4), (ratio, 6)))
    for ratio, padding in choices:
        mixed = _shift_octave_patch(wave, sample_rate, start, end, padding=padding, maximum_gain=2.15, ratio=ratio)
        if mixed is None:
            continue
        result, after = measure(mixed)
        if len(after) < end or not np.all(_matches(after[start:end][half], expected[half])):
            continue
        right = min(len(pitch), len(after), end + 5)
        if np.any((pitch[end:right] <= 0) & (after[end:right] > 0)):
            continue
        after_tracks = np.stack([_short_window_pitch(result, start, end, width) for width in windows])
        if np.any(_pitch_distance(after_tracks[:, missing], expected[missing]) > 135):
            continue
        upper = _even_harmonic_ratio(result, expected / 2, start, end, window=384)
        if upper is None or np.min(upper[missing]) < 3 or np.min((upper - old_ratio)[missing]) < 12:
            continue
        if np.min(upper[missing]) < 8:
            verified = estimate_local_pyin(result, start, end)
            if not np.all(_matches(verified, expected)[missing]):
                continue
        guard = slice(start - 5, start)
        stable = _matches(after[guard], np.maximum(pitch[guard], 1)) | ((pitch[guard] <= 0) & (after[guard] <= 0))
        if np.all(stable):
            return mixed, result, after[:len(pitch)], start
    return None


def refine_short_octave_releases(wave, sample_rate, source, source_pitch, condition, protected, measure):
    """Repair a brief, verified octave drop at the release of a high note."""
    limit = min(len(source_pitch), len(condition), len(protected), len(wave) * 100 // sample_rate)
    source_pitch, condition = source_pitch[:limit], condition[:limit]
    high_notes = register_mask(source_pitch, condition)
    usable = high_notes & ~protected[:limit]
    if not any(end - start >= 8 and end + 2 < limit and np.all(source_pitch[end:end + 2] == 0)
               for start, end in _runs(high_notes)):
        return wave, []
    samples, pitch = measure(wave)
    limit = min(limit, len(pitch))
    pitch = pitch[:limit]
    reference = condition[:limit]
    half = _matches(pitch, np.maximum(reference, 1) / 2)
    edits = []
    for start, end in _runs(usable[:limit] & half):
        if not 3 <= end - start <= 6 or start < 5 or end + 2 >= limit:
            continue
        if np.any(source_pitch[end:end + 2] > 0) or not np.all(_matches(pitch[start - 5:start], reference[start - 5:start])):
            continue
        if np.any(protected[start - REGISTER_FADE_FRAMES:end + REGISTER_FADE_FRAMES]):
            continue
        expected = reference[start:end]
        source_ratio = _even_harmonic_ratio(source, source_pitch[start:end] / 2, start, end, window=384)
        output_ratio = _even_harmonic_ratio(samples, pitch[start:end], start, end, window=384)
        if source_ratio is None or output_ratio is None or np.median(source_ratio) < 14 or np.median(output_ratio) >= 6:
            continue
        checks = (384, 512)
        if not all(np.mean(_matches(_short_window_pitch(samples, start, end, width), expected / 2)) >= 0.75
                   for width in checks):
            continue
        mixed = _shift_octave_patch(wave, sample_rate, start, end)
        if mixed is None:
            continue
        result, after = measure(mixed)
        if not np.all(_matches(after[start:end], expected)) or not np.all(_matches(after[start - 5:start], pitch[start - 5:start])):
            continue
        right_guard = min(limit, len(after), end + 8)
        following = slice(end, right_guard)
        confirmed = (source_pitch[following] > 0) & _matches(pitch[following], np.maximum(reference[following], 1))
        if np.any(confirmed & ~_matches(after[following], np.maximum(reference[following], 1))):
            continue
        upper = _even_harmonic_ratio(result, expected / 2, start, end, window=384)
        if upper is None or np.mean(upper >= 8) < 0.75 or np.median(upper) < 14:
            continue
        if not all(np.all(_matches(_short_window_pitch(result, start, end, width), expected)) for width in checks):
            continue
        wave, samples, pitch = mixed, result, after[:limit]
        edits.append((start, end))
    for first, end in _runs(high_notes[:limit]):
        start = end - 4
        if end - first < 8 or start < 5 or end + 2 >= limit or np.any(source_pitch[end:end + 2] > 0):
            continue
        if np.all(pitch[start:end] > 0) or any(a < end + 2 and b > start - 2 for a, b in edits):
            continue
        recovered = _recover_untracked_release(wave, samples, pitch, sample_rate, source, source_pitch,
                                                reference, protected, start, end, measure)
        if recovered is not None:
            wave, samples, pitch, start = recovered
            edits.append((start, end))
    return wave, edits


def shift_sustained_register_octaves(samples, analysis_samples, condition, sample_rate, spans):
    """Try a formant-preserving octave shift on sustained low notes."""
    repaired = samples.copy()
    shifted_spans = []
    samples_per_frame = sample_rate / 100
    for start, end in spans:
        if end - start < MIN_REGISTER_SHIFT_RUN or not _pyin_confirms(
            analysis_samples, condition[start:end] / 2, start, end,
        ):
            continue
        left = max(0, round((start - REGISTER_SHIFT_CONTEXT) * samples_per_frame))
        right = min(len(samples), round((end + REGISTER_SHIFT_CONTEXT) * samples_per_frame))
        patch_start = max(0, round((start - REGISTER_FADE_FRAMES) * samples_per_frame))
        patch_end = min(len(samples), round((end + REGISTER_FADE_FRAMES) * samples_per_frame))
        excerpt = samples[left:right].astype("<f4", copy=False)
        shifted_bytes = _rubberband_pitch_shift(excerpt, sample_rate, 2)
        if shifted_bytes is None:
            break
        length = patch_end - left
        if len(shifted_bytes) < 4 * length:
            continue
        shifted = np.frombuffer(shifted_bytes, dtype="<f4", count=length)
        if not np.isfinite(shifted).all():
            continue
        core = slice(round(start * samples_per_frame) - left, round(end * samples_per_frame) - left)
        gain = np.linalg.norm(excerpt[core]) / (np.linalg.norm(shifted[core]) + 1e-8)
        if not 0.5 <= gain <= 2:
            continue
        patch = shifted[patch_start - left:]
        gain = min(gain, 1.5, 0.999 / max(float(np.max(np.abs(patch))), 1e-8))
        repaired[patch_start:patch_end] = patch * gain
        shifted_spans.append((start, end))
    return repaired, shifted_spans
