"""检查已提取的 F0，并生成供人工核验的统计表和曲线。"""

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from extract_f0 import DEFAULT_PAIRS_CSV, load_audio_jobs, load_f0_cache, sha256_file


AUDIT_FIELDS = [
    "role", "audio_id", "status", "duration_s", "n_frames", "voiced_fraction",
    "f0_min_hz", "f0_p05_hz", "f0_median_hz", "f0_p95_hz", "f0_max_hz",
    "octave_jump_candidates", "review_status", "wav_path", "f0_path", "error",
]


def octave_jump_candidates(f0: np.ndarray) -> np.ndarray:
    """相邻有声帧的 1000–1400 cent 跳变，仅提示复核，不判定为错误。"""
    adjacent = np.flatnonzero((f0[:-1] > 0) & (f0[1:] > 0))
    steps = np.abs(1200 * np.log2(f0[adjacent + 1] / f0[adjacent]))
    return adjacent[(steps >= 1000) & (steps <= 1400)] + 1


def track_statistics(result: dict) -> dict:
    f0 = result["f0_hz"]
    voiced_f0 = f0[result["voiced"]]
    values = np.quantile(voiced_f0, [0, 0.05, 0.5, 0.95, 1]) if voiced_f0.size else [None] * 5
    return {
        "duration_s": result["metadata"]["duration_s"],
        "n_frames": int(f0.size),
        "voiced_fraction": float(result["voiced"].mean()),
        **{
            field: float(value) if value is not None else None
            for field, value in zip(
                ("f0_min_hz", "f0_p05_hz", "f0_median_hz", "f0_p95_hz", "f0_max_hz"), values,
            )
        },
        "octave_jump_candidates": int(octave_jump_candidates(f0).size),
        "review_status": result["metadata"].get("review_status", "unknown"),
    }


def choose_plots(tracks: list[tuple[dict, dict]], count: int) -> list[tuple[dict, dict]]:
    """优先选两条参考、低/高音源和跳变候选最多的源，再固定种子补充。"""
    if count <= 0:
        return []
    chosen = []
    seen = set()

    def add(track):
        key = (track[0]["role"], track[0]["audio_id"])
        if key not in seen and len(chosen) < count:
            chosen.append(track)
            seen.add(key)

    for track in tracks:
        if track[0]["role"] == "reference":
            add(track)
    sources = [track for track in tracks if track[0]["role"] == "source"]
    pitched = [track for track in sources if track[0]["f0_median_hz"] is not None]
    if pitched:
        add(min(pitched, key=lambda track: track[0]["f0_median_hz"]))
        add(max(pitched, key=lambda track: track[0]["f0_median_hz"]))
    if sources:
        add(max(sources, key=lambda track: track[0]["octave_jump_candidates"]))
    for index in np.random.default_rng(2026).permutation(len(tracks)):
        add(tracks[index])
    return chosen


def plot_track(row: dict, result: dict, destination: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    time_s, f0 = result["time_s"], result["f0_hz"]
    visible = np.where(result["voiced"], f0, np.nan)
    jumps = octave_jump_candidates(f0)
    duration = result["metadata"]["duration_s"]
    voiced_indices = np.flatnonzero(result["voiced"])
    focus = time_s[jumps[0]] if jumps.size else (time_s[voiced_indices[0]] if voiced_indices.size else 0)
    start = float(np.clip(focus - 2, 0, max(0, duration - 12)))
    end = min(duration, start + 12)

    fig, axes = plt.subplots(2, 1, figsize=(13, 6), constrained_layout=True)
    for axis in axes:
        # NaN 保留清音间隙，避免连线跨越静音造成误导。
        axis.plot(time_s, visible, linewidth=0.7, color="#2563eb")
        if jumps.size:
            axis.scatter(time_s[jumps], f0[jumps], s=12, color="#dc2626", zorder=3)
        axis.set_yscale("log", base=2)
        axis.set_ylabel("Estimated F0 (Hz)")
        axis.grid(alpha=0.25)
        positive = f0[f0 > 0]
        low = max(20, float(positive.min()) / 1.15) if positive.size else 50
        high = max(low * 2, float(positive.max()) * 1.15) if positive.size else 1000
        axis.set_ylim(low, high)
        ticks = [value for value in (32.7, 55, 110, 220, 440, 880, 1760, 3520) if low <= value <= high]
        if ticks:
            axis.set_yticks(ticks, labels=[f"{value:g}" for value in ticks])
    axes[0].set_xlim(0, duration)
    axes[0].set_title(
        f"{row['role']}/{row['audio_id']} | voiced {row['voiced_fraction']:.1%} | automatic, unreviewed"
    )
    axes[1].set_xlim(start, end)
    axes[1].set_title("Detail: red markers are octave-jump candidates, not confirmed errors")
    axes[1].set_xlabel("Time (s)")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def run_check(cache_dir: Path, output_dir: Path, plot_count: int) -> int:
    extraction_summary = json.loads((cache_dir / "summary.json").read_text(encoding="utf-8"))
    pairs_csv = Path(extraction_summary["pairs_csv"])
    if sha256_file(pairs_csv) != extraction_summary["pairs_sha256"]:
        raise ValueError("配对清单在提取后发生变化，请检查实验数据版本")
    jobs = load_audio_jobs(pairs_csv)
    with (cache_dir / "index.csv").open(encoding="utf-8-sig", newline="") as file:
        index_rows = list(csv.DictReader(file))
    index = {(row["role"], row["audio_id"]): row for row in index_rows}
    expected_keys = {(job["role"], job["audio_id"]) for job in jobs}
    if len(index) != len(index_rows) or set(index) != expected_keys:
        raise ValueError("提取索引与配对清单的音频任务不一致")

    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / ".matplotlib"))
    rows, tracks = [], []
    for number, job in enumerate(jobs, start=1):
        entry = index[(job["role"], job["audio_id"])]
        row = {field: "" for field in AUDIT_FIELDS}
        row.update(
            role=job["role"], audio_id=job["audio_id"], wav_path=job["wav_path"],
            f0_path=entry["f0_path"], status="invalid",
        )
        try:
            if entry["status"] not in ("cached", "success"):
                raise ValueError(f"提取状态为 {entry['status']}：{entry['error']}")
            expected = {
                **extraction_summary["settings"],
                "role": job["role"], "audio_id": job["audio_id"],
                "wav_path": job["wav_path"], "max_seconds": job["max_seconds"],
                "audio_sha256": sha256_file(Path(job["wav_path"])),
            }
            result = load_f0_cache(Path(entry["f0_path"]), expected)
            if int(entry["n_frames"]) != result["f0_hz"].size:
                raise ValueError("索引帧数与缓存帧数不一致")
            if not np.isclose(float(entry["duration_s"]), result["metadata"]["duration_s"], rtol=0, atol=1e-9):
                raise ValueError("索引时长与缓存时长不一致")
            row.update(track_statistics(result), status="valid")
            tracks.append((row, result))
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
        print(f"[{number}/{len(jobs)}] {row['status']}: {job['role']}/{job['audio_id']}", flush=True)

    with (output_dir / "statistics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=AUDIT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    # 人工记录单独保存；重复自动检查不会覆盖已经填写的核验记录。
    review_path = output_dir / "review_notes.csv"
    if not review_path.exists():
        with review_path.open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["role", "audio_id", "decision", "reviewer", "notes"])
            writer.writeheader()
            writer.writerows({
                "role": row["role"], "audio_id": row["audio_id"],
                "decision": "pending", "reviewer": "", "notes": "",
            } for row in rows)

    plots = []
    for row, result in choose_plots(tracks, plot_count):
        destination = output_dir / "plots" / row["role"] / f"{row['audio_id']}.png"
        plot_track(row, result, destination)
        plots.append(str(destination))

    report = {
        "cache_dir": str(cache_dir), "pairs_sha256": extraction_summary["pairs_sha256"],
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "structurally_complete": all(row["status"] == "valid" for row in rows),
        "source_audio_hashes_checked": True,
        "zero_voiced_tracks": [f"{row['role']}/{row['audio_id']}" for row in rows if row["status"] == "valid" and row["voiced_fraction"] == 0],
        "plots": plots,
        "notes": [
            "Valid indicates matching provenance and structurally valid arrays, not correct pitch ground truth.",
            "Octave-jump candidates are adjacent voiced frames differing by 1000-1400 cents; real note jumps may trigger them.",
            "Plots prioritize references, source median-F0 extremes, and jump candidates, then use a fixed random seed.",
            "Plot generation does not mark a track as human-reviewed. Audio and harmonic structure are needed to adjudicate pitch.",
        ],
    }
    (output_dir / "check_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(f"\n检查结果：{report['status_counts']}；生成 {len(plots)} 张曲线", flush=True)
    print(f"统计与核验目录：{output_dir}", flush=True)
    return 0 if report["structurally_complete"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="检查 RMVPE 缓存并生成音高曲线，不加载模型")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_PAIRS_CSV.parent / "f0" / "rmvpe")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--plot-count", type=int, default=8, help="生成曲线数量；0 表示只检查统计")
    args = parser.parse_args(argv)
    if args.plot_count < 0:
        parser.error("--plot-count 不能小于零")
    cache_dir = args.cache_dir.expanduser().resolve()
    output_dir = (args.output_dir or cache_dir / "audit").expanduser().resolve()
    try:
        return run_check(cache_dir, output_dir, args.plot_count)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(status=1, message=f"错误：{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
