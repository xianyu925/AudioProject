"""纯数值评分：固定时间轴、显式分母、每个配对只允许记录中的全局移调。"""

from collections import defaultdict

import numpy as np


HOP_SECONDS = 0.01
TOLERANCE_CENTS = 50.0
PRIMARY_METRICS = ("acc50", "f0_mae_cents", "voiced_coverage", "voicing_false_alarm")


def validate_track(track: dict, allow_empty: bool = False) -> tuple[np.ndarray, np.ndarray, float]:
    times = np.asarray(track["time_s"], dtype=np.float64)
    f0 = np.asarray(track["f0_hz"], dtype=np.float64)
    duration = float(track["metadata"]["duration_s"])
    if (
        times.ndim != 1 or times.shape != f0.shape
        or not np.isfinite(times).all() or not np.isfinite(f0).all()
        or not np.isfinite(duration) or duration < 0 or np.any(f0 < 0)
        or (not allow_empty and (duration == 0 or times.size == 0))
    ):
        raise ValueError("F0、时间轴或时长无效")
    expected_frames = max(0, int(np.ceil(duration / HOP_SECONDS - 1e-9)))
    if (
        times.size != expected_frames
        or not np.allclose(times, np.arange(times.size) * HOP_SECONDS, atol=1e-9, rtol=0)
        or np.any(times >= duration)
    ):
        raise ValueError("F0 必须覆盖从零开始的完整 10 ms 时间网格")
    return times, f0, duration


def aligned_curves(source: dict, output: dict, shift: int):
    if shift not in (-12, 0, 12):
        raise ValueError("必须使用记录中的 -12、0 或 +12 半音移调量")
    source_time, source_f0, source_duration = validate_track(source)
    output_time, output_f0, output_duration = validate_track(output, allow_empty=True)
    reference = source_f0 * 2.0 ** (shift / 12.0)
    aligned = np.zeros(reference.size, dtype=np.float64)
    common = min(reference.size, output_f0.size)
    aligned[:common] = output_f0[:common]
    return source_time, reference, aligned, source_duration, output_duration


def score_tracks(source: dict, output: dict, shift: int) -> dict:
    _, reference, aligned, source_duration, output_duration = aligned_curves(source, output, shift)
    reference_voiced = reference > 0
    output_voiced = aligned > 0
    both = reference_voiced & output_voiced
    error = 1200.0 * np.log2(aligned[both] / reference[both])
    absolute_error = np.abs(error)
    n_voiced = int(reference_voiced.sum())
    n_unvoiced = int((~reference_voiced).sum())
    n_both = int(both.sum())
    n_correct = int((absolute_error < TOLERANCE_CENTS).sum())
    n_false_voiced = int((~reference_voiced & output_voiced).sum())
    return {
        "acc50": n_correct / n_voiced if n_voiced else None,
        "f0_mae_cents": float(absolute_error.mean()) if n_both else None,
        "voiced_coverage": n_both / n_voiced if n_voiced else None,
        "voicing_false_alarm": n_false_voiced / n_unvoiced if n_unvoiced else None,
        "median_abs_cents": float(np.median(absolute_error)) if n_both else None,
        "p95_abs_cents": float(np.quantile(absolute_error, 0.95)) if n_both else None,
        "bias_cents": float(error.mean()) if n_both else None,
        "rca50": int((np.abs((error + 600) % 1200 - 600) < TOLERANCE_CENTS).sum()) / n_voiced if n_voiced else None,
        "n_reference_voiced": n_voiced,
        "n_reference_unvoiced": n_unvoiced,
        "n_joint_voiced": n_both,
        "n_pitch_correct": n_correct,
        "n_false_voiced": n_false_voiced,
        "absolute_error_sum_cents": float(absolute_error.sum()),
        "source_duration_s": source_duration,
        "output_duration_s": output_duration,
        "duration_difference_s": output_duration - source_duration,
        "missing_duration_s": max(0.0, source_duration - output_duration),
        "extra_duration_s": max(0.0, output_duration - source_duration),
    }


def defined_mean(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def singer_macro(rows: list[dict]) -> tuple[dict, list[dict]]:
    grouped = defaultdict(list)
    for row in rows:
        if row["status"] == "scored":
            grouped[row["source_singer"]].append(row)
    per_singer = []
    for singer, group in sorted(grouped.items()):
        per_singer.append({
            "source_singer": singer, "n_pairs": len(group),
            **{metric: defined_mean([row[metric] for row in group]) for metric in PRIMARY_METRICS},
            **{f"n_defined_{metric}": sum(row[metric] is not None for row in group) for metric in PRIMARY_METRICS},
        })
    overall = {
        metric: defined_mean([row[metric] for row in per_singer])
        for metric in PRIMARY_METRICS
    }
    return overall, per_singer


def grouped_metrics(rows: list[dict], field: str) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    result = []
    for value, group in sorted(groups.items(), key=lambda item: str(item[0])):
        metrics, singers = singer_macro(group)
        result.append({
            field: value, "n_pairs": len(group),
            "n_scored": sum(row["status"] == "scored" for row in group),
            "n_source_singers": len(singers), **metrics,
        })
    return result


def summarize_scores(rows: list[dict], samples: int = 2000, seed: int = 2026) -> dict:
    scored = [row for row in rows if row["status"] == "scored"]
    macro, per_singer = singer_macro(rows)
    rng = np.random.default_rng(seed)
    confidence = {}
    for metric in PRIMARY_METRICS:
        values = np.array([row[metric] for row in per_singer if row[metric] is not None])
        if values.size < 2 or samples == 0:
            confidence[metric] = None
        else:
            bootstrap = rng.choice(values, size=(samples, values.size), replace=True).mean(axis=1)
            confidence[metric] = [float(value) for value in np.quantile(bootstrap, [0.025, 0.975])]
    totals = {
        field: sum(row[field] for row in scored)
        for field in ("n_reference_voiced", "n_reference_unvoiced", "n_joint_voiced", "n_pitch_correct", "n_false_voiced", "absolute_error_sum_cents")
    }

    def ratio(numerator, denominator):
        return totals[numerator] / totals[denominator] if totals[denominator] else None

    return {
        "planned_pairs": len(rows), "scored_pairs": len(scored),
        "failed_pairs": len(rows) - len(scored),
        "complete": len(scored) == len(rows) and bool(rows),
        "primary_singer_macro": macro,
        "source_singer_bootstrap_95ci": confidence,
        "bootstrap_samples": samples, "bootstrap_seed": seed,
        "per_source_singer": per_singer,
        "by_target": grouped_metrics(rows, "target_singer"),
        "by_shift": grouped_metrics(rows, "shift_semitones"),
        "secondary_frame_micro": {
            "acc50": ratio("n_pitch_correct", "n_reference_voiced"),
            "f0_mae_cents": ratio("absolute_error_sum_cents", "n_joint_voiced"),
            "voiced_coverage": ratio("n_joint_voiced", "n_reference_voiced"),
            "voicing_false_alarm": ratio("n_false_voiced", "n_reference_unvoiced"),
        },
        "undefined_pair_metric_counts": {
            metric: sum(row[metric] is None for row in scored) for metric in PRIMARY_METRICS
        },
        "frame_totals": totals,
    }


def run_self_tests() -> list[str]:
    """已知答案的独立评分样例，覆盖移调、缺失帧及分母。"""
    checks = []

    def track(values):
        values = np.asarray(values, dtype=np.float64)
        return {"time_s": np.arange(values.size) * HOP_SECONDS, "f0_hz": values,
                "metadata": {"duration_s": values.size * HOP_SECONDS}}

    source = track([100, 0, 200, 0])
    for shift in (-12, 0, 12):
        result = score_tracks(source, track(source["f0_hz"] * 2 ** (shift / 12)), shift)
        assert result["acc50"] == 1 and result["f0_mae_cents"] == 0
        assert result["voiced_coverage"] == 1 and result["voicing_false_alarm"] == 0
    checks.append("Recorded -12/0/+12 shifts yield perfect scores when followed exactly")
    result = score_tracks(source, track(source["f0_hz"] * 2), 0)
    assert result["acc50"] == 0 and result["f0_mae_cents"] == 1200
    assert result["rca50"] == 1
    checks.append("An additional, unrequested octave remains an error in the primary metric")
    result = score_tracks(source, track([0, 0, 0, 0]), 0)
    assert result["acc50"] == 0 and result["voiced_coverage"] == 0 and result["f0_mae_cents"] is None
    checks.append("All-unvoiced output receives zero accuracy and undefined, not zero, MAE")
    result = score_tracks(source, track([100, 100, 0, 0]), 0)
    assert result["acc50"] == 0.5 and result["voiced_coverage"] == 0.5
    assert result["voicing_false_alarm"] == 0.5 and result["f0_mae_cents"] == 0
    checks.append("Pitch accuracy, voicing recall, and false alarms use their explicit denominators")
    result = score_tracks(source, track([100, 0]), 0)
    assert result["acc50"] == 0.5 and result["missing_duration_s"] == 0.02
    result = score_tracks(source, track([]), 0)
    assert result["acc50"] == 0 and result["voiced_coverage"] == 0
    checks.append("Truncated or absent output is padded as unvoiced, never removed from the reference denominator")
    result = score_tracks(track([200, 200]), track([200 * 2 ** (49 / 1200), 200 * 2 ** (51 / 1200)]), 0)
    assert result["acc50"] == 0.5 and np.isclose(result["f0_mae_cents"], 50)
    checks.append("49-cent errors pass and 51-cent errors fail the 50-cent criterion")
    result = score_tracks(track([0, 0]), track([100, 0]), 0)
    assert result["acc50"] is None and result["voiced_coverage"] is None and result["voicing_false_alarm"] == 0.5
    checks.append("Undefined reference denominators remain null")
    shifted_time = track([100, 200])
    shifted_time["time_s"] += 0.005
    try:
        score_tracks(track([100, 200]), shifted_time, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("A shifted time grid was silently aligned")
    checks.append("Unsupported time offsets are rejected rather than fitted")
    fixture = [dict(status="scored", source_singer="A", **{metric: 1.0 for metric in PRIMARY_METRICS})]
    fixture += [dict(status="scored", source_singer="B", **{metric: 0.0 for metric in PRIMARY_METRICS}) for _ in range(3)]
    macro, _ = singer_macro(fixture)
    assert all(value == 0.5 for value in macro.values())
    checks.append("Source singers receive equal weight despite unequal numbers of pairs")
    return checks
