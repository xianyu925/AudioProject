"""根据已记录的全局移调量评分；读取缓存，不加载或运行生成模型。"""

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from extract_f0 import load_f0_cache, sha256_file
from extract_output_f0 import DEFAULT_CONVERSION_DIR, DEFAULT_SOURCE_F0_DIR, load_context, read_csv
from pitch_metrics import (
    HOP_SECONDS, PRIMARY_METRICS, TOLERANCE_CENTS, aligned_curves,
    run_self_tests, score_tracks, summarize_scores,
)


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(field for row in rows for field in row))
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def plot_summary(summary: dict, destination: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    singers = summary["per_source_singer"]
    if not singers:
        return
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), constrained_layout=True)
    for axis, metric in zip(axes.flat, PRIMARY_METRICS):
        scale = 1 if metric == "f0_mae_cents" else 100
        values = [row[metric] * scale if row[metric] is not None else np.nan for row in singers]
        axis.bar([row["source_singer"] for row in singers], values, color="#2563eb")
        axis.set_title(metric)
        axis.set_ylabel("cents" if scale == 1 else "%")
        if scale == 100:
            axis.set_ylim(0, 100)
        axis.tick_params(axis="x", rotation=45)
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("Pitch following after recorded global octave shift | RMVPE reference")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def plot_pair(row: dict, source: dict, output: dict, destination: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times, reference, aligned, source_duration, output_duration = aligned_curves(source, output, row["shift_semitones"])
    both = (reference > 0) & (aligned > 0)
    cost = np.where((reference > 0) != (aligned > 0), TOLERANCE_CENTS, 0.0)
    cost[both] = np.abs(1200 * np.log2(aligned[both] / reference[both]))
    width = min(len(times), int(12 / HOP_SECONDS))
    cumulative = np.r_[0.0, np.cumsum(cost)]
    start_index = int(np.argmax(cumulative[width:] - cumulative[:-width]))
    start, end = float(times[start_index]), min(source_duration, float(times[start_index]) + 12)
    fig, axes = plt.subplots(2, 1, figsize=(13, 6), constrained_layout=True)
    for axis in axes:
        axis.plot(times, np.where(reference > 0, reference, np.nan), label="Reference after recorded shift", linewidth=1.1, color="#2563eb")
        axis.plot(output["time_s"], np.where(output["f0_hz"] > 0, output["f0_hz"], np.nan), label="Converted", linewidth=0.7, alpha=0.8, color="#ea580c")
        axis.set_yscale("log", base=2)
        positive = np.r_[reference[reference > 0], output["f0_hz"][output["f0_hz"] > 0]]
        low = max(20, float(positive.min()) / 1.2) if positive.size else 50
        high = max(low * 2, float(positive.max()) * 1.2) if positive.size else 1000
        axis.set_ylim(low, high)
        ticks = [value for value in (32.7, 55, 110, 220, 440, 880, 1760, 3520) if low <= value <= high]
        if ticks:
            axis.set_yticks(ticks, labels=[f"{value:g}" for value in ticks])
        axis.set_ylabel("F0 (Hz)")
        axis.grid(alpha=0.25)
    axes[0].set_xlim(0, max(source_duration, output_duration))
    accuracy = f"{row['acc50']:.1%}" if row["acc50"] is not None else "NA"
    mae = f"{row['f0_mae_cents']:.1f}" if row["f0_mae_cents"] is not None else "NA"
    axes[0].set_title(f"{row['pair_id']} | k={row['shift_semitones']:+d} st | Acc@50={accuracy} | MAE={mae} cents")
    axes[0].legend(loc="upper right")
    axes[1].set_xlim(start, end)
    axes[1].set_title("Highest-error 12 s window (diagnostic selection; no fitted alignment)")
    axes[1].set_xlabel("Time (s)")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def select_plot_rows(rows: list[dict], count: int) -> list[dict]:
    scored = [row for row in rows if row["status"] == "scored"]
    selected, seen = [], set()

    def add(row):
        if row["pair_id"] not in seen and len(selected) < count:
            selected.append(row)
            seen.add(row["pair_id"])

    if not scored or count <= 0:
        return []
    add(scored[0])
    defined = [row for row in scored if row["acc50"] is not None]
    if defined:
        add(min(defined, key=lambda row: row["acc50"]))
    defined = [row for row in scored if row["f0_mae_cents"] is not None]
    if defined:
        add(max(defined, key=lambda row: row["f0_mae_cents"]))
    for shift in sorted({row["shift_semitones"] for row in scored}):
        add(next(row for row in scored if row["shift_semitones"] == shift))
    for row in scored:
        add(row)
    return selected


def run_scoring(args, self_tests: list[str]) -> int:
    jobs, context = load_context(args.conversion_dir, args.source_f0_dir)
    output_summary_path = args.output_f0_dir / "summary.json"
    output_summary = json.loads(output_summary_path.read_text(encoding="utf-8"))
    if not output_summary["complete"] or output_summary.get("stage") != "output_f0":
        raise ValueError("输出 F0 尚未全部提取完成")
    if output_summary["pairs_sha256"] != context["pairs_sha256"] or output_summary["conversion_fingerprint"] != context["conversion_fingerprint"]:
        raise ValueError("输出 F0 不属于当前数据或转换实验")
    for key, value in context["source_settings"].items():
        if output_summary["settings"].get(key) != value:
            raise ValueError(f"源与输出 F0 的提取设置不一致：{key}")
    entries = read_csv(args.output_f0_dir / "index.csv")
    output_map = {row["audio_id"]: row for row in entries}
    if len(output_map) != len(entries) or set(output_map) != {job["audio_id"] for job in jobs}:
        raise ValueError("输出 F0 索引与转换配对不一致")

    output_dir = (args.output_dir or args.conversion_dir / "scores" / "rmvpe_v1").expanduser().resolve()
    if output_dir in (args.conversion_dir, args.source_f0_dir, args.output_f0_dir):
        raise ValueError("评分结果必须使用独立目录")
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / ".matplotlib"))
    source_cache, cache_hashes, rows, traces = {}, {}, [], {}

    for number, job in enumerate(jobs, start=1):
        pair_id = job["audio_id"]
        entry = output_map[pair_id]
        row = {
            "pair_id": pair_id, "source_singer": job["source_singer"],
            "source_song": job["source_song"], "target_singer": job["target_singer"],
            "shift_semitones": job["shift_semitones"], "seed": job["seed"],
            "status": "failed", "source_wav": job["source_wav"], "output_wav": job["wav_path"],
            "source_f0_path": job["source_f0_path"], "output_f0_path": entry["f0_path"], "error": "",
        }
        try:
            if entry["role"] != "output" or entry["status"] not in ("success", "cached"):
                raise ValueError(f"输出 F0 状态异常：{entry['status']}")
            if str(Path(entry["wav_path"]).resolve()) != job["wav_path"]:
                raise ValueError("输出 F0 索引的音频路径不一致")
            source_path = Path(job["source_f0_path"])
            if job["source_wav"] not in source_cache:
                if sha256_file(Path(job["source_wav"])) != job["source_audio_sha256"]:
                    raise ValueError("源音频在实验后被修改")
                expected = {
                    **context["source_settings"], "role": "source",
                    "audio_id": f"{job['source_singer']}_{job['source_song']}",
                    "wav_path": job["source_wav"], "max_seconds": None,
                    "audio_sha256": job["source_audio_sha256"],
                }
                source_cache[job["source_wav"]] = load_f0_cache(source_path, expected)
                cache_hashes[str(source_path)] = sha256_file(source_path)
            source = source_cache[job["source_wav"]]
            if sha256_file(Path(job["wav_path"])) != job["expected_audio_sha256"]:
                raise ValueError("转换音频在提取 F0 后被修改")
            expected = {
                **output_summary["settings"],
                **{key: value for key, value in job.items() if key != "expected_audio_sha256"},
                "audio_sha256": job["expected_audio_sha256"],
            }
            output_path = Path(entry["f0_path"])
            output = load_f0_cache(output_path, expected)
            cache_hashes[str(output_path)] = sha256_file(output_path)
            row.update(score_tracks(source, output, job["shift_semitones"]), status="scored")
            row["source_review_status"] = source["metadata"].get("review_status", "unknown")
            traces[pair_id] = (source, output)
            accuracy = f"{row['acc50']:.2%}" if row["acc50"] is not None else "NA"
            print(f"[{number}/{len(jobs)}] scored: {pair_id}；Acc@50={accuracy}", flush=True)
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            print(f"[{number}/{len(jobs)}] failed: {pair_id} — {row['error']}", flush=True)
        rows.append(row)

    summary = summarize_scores(rows, samples=args.bootstrap_samples, seed=args.bootstrap_seed)
    protocol = {
        "version": 1, "tolerance_cents": TOLERANCE_CENTS, "hop_seconds": HOP_SECONDS,
        "reference_rule": "source_f0 * 2 ** (recorded_global_shift_semitones / 12)",
        "alignment": "original 10 ms grid, no DTW, no fitted delay, no post-hoc octave correction",
        "scored_region": "source audio timeline; missing output frames are unvoiced",
        "extra_output": "duration is recorded separately; outside the four primary metrics",
        "acc50": "correct jointly-voiced frames with absolute error < 50 cents / reference voiced frames",
        "f0_mae_cents": "mean absolute cents error over jointly voiced frames only",
        "voiced_coverage": "jointly voiced frames / reference voiced frames",
        "voicing_false_alarm": "output voiced, reference unvoiced frames / reference unvoiced frames",
        "aggregation": "mean pairs within each source singer, then mean source singers",
        "undefined_values": "null in JSON and empty in CSV; never imputed as zero",
        "uncertainty_exclusion": "none; automatic unreviewed RMVPE references",
        "rate_units": "fractions in CSV/JSON; percentages in terminal and plots",
        "pairs_sha256": context["pairs_sha256"], "conversion_fingerprint": context["conversion_fingerprint"],
        "source_f0_settings": context["source_settings"],
        "f0_cache_sha256": cache_hashes,
        "score_code_sha256": sha256_file(Path(__file__).resolve()),
        "metric_code_sha256": sha256_file(SCRIPT_DIR / "pitch_metrics.py"),
        "numpy_version": str(np.__version__),
    }
    summary["notes"] = [
        "These are RMVPE-based consistency measurements, not manually verified pitch ground truth.",
        "Incomplete runs are provisional; failed pairs remain in per_pair.csv and are not silently removed.",
        "MAE is conditional on joint voicing; always interpret it with accuracy and coverage.",
        "Bootstrap intervals condition on the two fixed target singers and one generation seed.",
        "Only ten source-singer clusters are available; shared songs can introduce additional dependence.",
        "RCA50 is diagnostic only and does not replace the octave-sensitive primary accuracy.",
    ]
    summary["paths"] = {"conversion_dir": str(args.conversion_dir), "source_f0_dir": str(args.source_f0_dir), "output_f0_dir": str(args.output_f0_dir)}
    save_csv(output_dir / "per_pair.csv", rows)
    save_csv(output_dir / "by_source_singer.csv", summary["per_source_singer"])
    save_csv(output_dir / "by_target.csv", summary["by_target"])
    save_csv(output_dir / "by_shift.csv", summary["by_shift"])
    save_json(output_dir / "protocol.json", protocol)
    save_json(output_dir / "self_tests.json", {"passed": len(self_tests), "checks": self_tests})
    summary["plots"] = []
    if args.plot_count:
        chart = output_dir / "plots" / "by_source_singer.png"
        plot_summary(summary, chart)
        if summary["per_source_singer"]:
            summary["plots"].append(str(chart))
        for row in select_plot_rows(rows, args.plot_count):
            destination = output_dir / "plots" / "pairs" / f"{row['pair_id']}.png"
            plot_pair(row, *traces[row["pair_id"]], destination)
            summary["plots"].append(str(destination))
    save_json(output_dir / "summary.json", summary)
    print(f"\n评分完成：{summary['scored_pairs']}/{summary['planned_pairs']}；失败 {summary['failed_pairs']}")
    print("主结果：按源歌手等权平均")
    for metric, value in summary["primary_singer_macro"].items():
        rendered = "NA" if value is None else (f"{value:.2f} cents" if metric == "f0_mae_cents" else f"{value:.2%}")
        print(f"  {metric}: {rendered}")
    print(f"评分目录：{output_dir}")
    return 0 if summary["complete"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="计算允许已记录八度移调的音高跟随指标")
    parser.add_argument("--conversion-dir", type=Path, default=DEFAULT_CONVERSION_DIR)
    parser.add_argument("--source-f0-dir", type=Path, default=DEFAULT_SOURCE_F0_DIR)
    parser.add_argument("--output-f0-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=2026)
    parser.add_argument("--plot-count", type=int, default=4)
    parser.add_argument("--self-test", action="store_true", help="仅运行已知答案的评分器自检")
    args = parser.parse_args(argv)
    if args.bootstrap_samples < 0 or args.plot_count < 0 or args.bootstrap_seed < 0:
        parser.error("bootstrap-samples、bootstrap-seed 和 plot-count 必须非负")
    args.conversion_dir = args.conversion_dir.expanduser().resolve()
    args.source_f0_dir = args.source_f0_dir.expanduser().resolve()
    args.output_f0_dir = (args.output_f0_dir or args.conversion_dir / "f0" / "rmvpe").expanduser().resolve()
    tests = run_self_tests()
    print(f"评分器自检：{len(tests)} 项通过。", flush=True)
    if args.self_test:
        for check in tests:
            print(f"  PASS: {check}")
        return 0
    try:
        return run_scoring(args, tests)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(status=1, message=f"错误：{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
