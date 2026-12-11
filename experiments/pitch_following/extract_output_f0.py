"""读取真实转换记录，沿用源 F0 的 RMVPE 权重和设置提取输出 F0。"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import librosa
import numpy as np
import torch
import torchaudio


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from extract_f0 import (
    DEFAULT_PAIRS_CSV, F0_HOP_LENGTH, F0_SAMPLE_RATE, MODEL_SAMPLE_RATE,
    extract_one_f0, load_f0_cache, load_rmvpe, save_f0_cache, save_progress, sha256_file,
)


DEFAULT_CONVERSION_DIR = DEFAULT_PAIRS_CSV.parent / "conversion" / "seed_2026"
DEFAULT_SOURCE_F0_DIR = DEFAULT_PAIRS_CSV.parent / "f0" / "rmvpe"


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def load_context(conversion_dir: Path, source_f0_dir: Path) -> tuple[list[dict], dict]:
    source_summary = json.loads((source_f0_dir / "summary.json").read_text(encoding="utf-8"))
    conversion_summary = json.loads((conversion_dir / "summary.json").read_text(encoding="utf-8"))
    run_config = json.loads((conversion_dir / "run_config.json").read_text(encoding="utf-8"))
    if not source_summary["complete"] or not conversion_summary["complete"]:
        raise ValueError("请先完成全部源 F0 提取和转换；本阶段不会跳过未完成的配对")
    pairs_path = Path(source_summary["pairs_csv"])
    pairs_sha = sha256_file(pairs_path)
    if pairs_sha != source_summary["pairs_sha256"] or pairs_sha != run_config["specification"]["pairs_sha256"]:
        raise ValueError("源 F0、转换结果与配对清单不是同一数据版本")

    pairs = read_csv(pairs_path)
    results = read_csv(conversion_dir / "results.csv")
    pair_map = {pair["pair_id"]: pair for pair in pairs}
    result_map = {row["pair_id"]: row for row in results}
    if len(pair_map) != len(pairs) or len(result_map) != len(results) or set(pair_map) != set(result_map):
        raise ValueError("转换结果与配对清单的 pair_id 不一致或存在重复")
    if len(pairs) != conversion_summary["planned_pairs"]:
        raise ValueError("转换汇总中的配对数量与清单不一致")

    settings = source_summary["settings"]
    source_entries = [row for row in read_csv(source_f0_dir / "index.csv") if row["role"] == "source"]
    source_map = {str(Path(row["wav_path"]).resolve()): row for row in source_entries}
    if len(source_map) != len(source_entries):
        raise ValueError("源 F0 索引存在重复音频")

    # 每份源缓存只校验一次，并与转换时冻结的源音频指纹核对。
    source_paths = {}
    for source_wav in sorted({pair["source_wav"] for pair in pairs}):
        canonical = str(Path(source_wav).resolve())
        entry = source_map[canonical]
        if entry["status"] not in ("success", "cached"):
            raise ValueError(f"源 F0 尚未成功提取：{source_wav}")
        expected = {
            **settings, "role": "source", "audio_id": entry["audio_id"],
            "wav_path": canonical, "max_seconds": None,
            "audio_sha256": run_config["specification"]["input_sha256"][canonical],
        }
        cache_path = Path(entry["f0_path"]).resolve()
        load_f0_cache(cache_path, expected)
        source_paths[canonical] = str(cache_path)

    jobs = []
    for pair_id, pair in sorted(pair_map.items()):
        if Path(pair_id).name != pair_id or pair_id in ("", ".", ".."):
            raise ValueError(f"无效的 pair_id：{pair_id}")
        row = result_map[pair_id]
        record = json.loads((conversion_dir / "records" / f"{pair_id}.json").read_text(encoding="utf-8"))
        if row["status"] not in ("success", "cached") or record["status"] not in ("success", "cached"):
            raise ValueError(f"转换配对尚未成功：{pair_id}")
        if record["fingerprint"] != run_config["fingerprint"] or record["pair_id"] != pair_id:
            raise ValueError(f"转换记录不属于本实验：{pair_id}")
        for field in ("source_wav", "reference_wav", "source_singer", "source_song", "target_singer"):
            if record[field] != pair[field] or row[field] != pair[field]:
                raise ValueError(f"配对字段 {field} 在各阶段不一致：{pair_id}")
        shift = record["shift_semitones"]
        if shift not in (-12, 0, 12) or float(row["shift_semitones"]) != shift:
            raise ValueError(f"实际移调记录不一致：{pair_id}")
        if not record["output_wav"] or Path(row["output_wav"]).resolve() != Path(record["output_wav"]).resolve():
            raise ValueError(f"输出路径记录不一致：{pair_id}")
        source_wav = str(Path(pair["source_wav"]).resolve())
        jobs.append({
            "role": "output", "audio_id": pair_id,
            "wav_path": str(Path(record["output_wav"]).resolve()), "max_seconds": None,
            "expected_audio_sha256": record["output_sha256"],
            "source_singer": pair["source_singer"], "source_song": pair["source_song"],
            "target_singer": pair["target_singer"], "source_wav": source_wav,
            "source_audio_sha256": run_config["specification"]["input_sha256"][source_wav],
            "source_f0_path": source_paths[source_wav],
            "shift_semitones": int(shift), "seed": record["seed"],
        })
    context = {
        "pairs_csv": str(pairs_path), "pairs_sha256": pairs_sha,
        "conversion_fingerprint": run_config["fingerprint"],
        "source_settings": settings, "source_checkpoint": source_summary["checkpoint"],
    }
    return jobs, context


def matching_settings(context: dict, checkpoint: Path, device: str) -> dict:
    """确保输出 F0 沿用源 F0 的完整提取协议。"""
    source = context["source_settings"]
    actual = {
        "cache_version": 1,
        "checkpoint_sha256": sha256_file(checkpoint),
        "extraction_code_sha256": sha256_file(SCRIPT_DIR / "extract_f0.py"),
        "rmvpe_code_sha256": sha256_file(SCRIPT_DIR.parent.parent / "modules" / "rmvpe.py"),
        "waveform_sample_rate": MODEL_SAMPLE_RATE, "f0_sample_rate": F0_SAMPLE_RATE,
        "hop_length": F0_HOP_LENGTH, "threshold": source["threshold"], "is_half": False,
        "device": str(torch.device(device)), "torch_version": str(torch.__version__),
        "torchaudio_version": str(torchaudio.__version__), "librosa_version": str(librosa.__version__),
        "numpy_version": str(np.__version__),
    }
    for key, value in actual.items():
        if source.get(key) != value:
            raise ValueError(f"输出与源 F0 的提取设置不一致：{key}；源={source.get(key)!r}，当前={value!r}")
    actual["output_extraction_code_sha256"] = sha256_file(Path(__file__).resolve())
    actual["conversion_fingerprint"] = context["conversion_fingerprint"]
    return actual


def run_extraction(args) -> int:
    jobs, context = load_context(args.conversion_dir, args.source_f0_dir)
    selected = jobs[:args.limit] if args.limit is not None else jobs
    if not selected:
        raise ValueError("没有输出音频任务")
    print(f"转换输出：{len(jobs)} 条；本次选择：{len(selected)} 条", flush=True)
    if args.dry_run:
        for job in selected:
            print(f"  {job['audio_id']}；k={job['shift_semitones']}；{job['wav_path']}")
        return 0

    # 直接使用源 F0 已记录的本地权重，避免再次访问 Hugging Face。
    checkpoint = (args.checkpoint or Path(context["source_checkpoint"])).expanduser().resolve()
    device = args.device or context["source_settings"]["device"]
    settings = matching_settings(context, checkpoint, device)
    output_dir = (args.output_dir or args.conversion_dir / "f0" / "rmvpe").expanduser().resolve()
    if output_dir == args.source_f0_dir:
        raise ValueError("输出 F0 目录不能与原始源 F0 目录相同")
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_ids = {job["audio_id"] for job in selected}
    rows = [{
        "role": "output", "audio_id": job["audio_id"], "wav_path": job["wav_path"],
        "f0_path": str(output_dir / "output" / f"{job['audio_id']}.npz"),
        "status": "pending" if job["audio_id"] in selected_ids else "not_selected",
        "duration_s": "", "n_frames": "", "voiced_fraction": "", "error": "",
    } for job in jobs]
    row_map = {row["audio_id"]: row for row in rows}
    summary = {
        "stage": "output_f0", "conversion_dir": str(args.conversion_dir),
        "source_f0_dir": str(args.source_f0_dir), "pairs_csv": context["pairs_csv"],
        "pairs_sha256": context["pairs_sha256"],
        "conversion_fingerprint": context["conversion_fingerprint"],
        "checkpoint": str(checkpoint), "settings": settings,
        "total_jobs": len(jobs), "selected_jobs": len(selected), "complete": False,
        "note": "缓存为完整输出的原始 F0，尚未做移调校正；实际 k 来自生成前的转换记录。",
    }

    def progress():
        summary["status_counts"] = dict(Counter(row["status"] for row in rows))
        summary["complete"] = all(row["status"] in ("success", "cached") for row in rows)
        save_progress(output_dir, rows, summary)

    extractor = None
    progress()
    for number, job in enumerate(selected, start=1):
        row = row_map[job["audio_id"]]
        cache = Path(row["f0_path"])
        try:
            output_sha = sha256_file(Path(job["wav_path"]))
            if output_sha != job["expected_audio_sha256"]:
                raise ValueError("转换音频内容与转换记录中的校验值不一致")
            expected = {
                **settings,
                **{key: value for key, value in job.items() if key != "expected_audio_sha256"},
                "audio_sha256": output_sha,
            }
            if cache.exists() and not args.overwrite:
                result = load_f0_cache(cache, expected)
                row["status"] = "cached"
            else:
                if extractor is None:
                    extractor, _ = load_rmvpe(checkpoint, device)
                result = extract_one_f0(job, extractor, threshold=settings["threshold"])
                result["metadata"].update(expected)
                result["metadata"]["checkpoint"] = str(checkpoint)
                save_f0_cache(cache, result)
                row["status"] = "success"
            row.update(duration_s=result["metadata"]["duration_s"], n_frames=int(result["f0_hz"].size),
                       voiced_fraction=float(result["voiced"].mean()))
            print(f"[{number}/{len(selected)}] {row['status']}: {job['audio_id']}", flush=True)
        except Exception as exc:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            print(f"[{number}/{len(selected)}] failed: {job['audio_id']} — {row['error']}", flush=True)
        progress()
    print(f"\n状态汇总：{summary['status_counts']}\n输出 F0 目录：{output_dir}", flush=True)
    return 1 if summary["status_counts"].get("failed", 0) else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="提取转换输出 F0，严格沿用源 F0 的 RMVPE 设置")
    parser.add_argument("--conversion-dir", type=Path, default=DEFAULT_CONVERSION_DIR)
    parser.add_argument("--source-f0-dir", type=Path, default=DEFAULT_SOURCE_F0_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None, help="默认使用源 F0 记录的本地 RMVPE 权重")
    parser.add_argument("--device", default=None, help="默认与源 F0 提取设备一致")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="只核对来源和列出任务，不加载模型")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    args.conversion_dir = args.conversion_dir.expanduser().resolve()
    args.source_f0_dir = args.source_f0_dir.expanduser().resolve()
    if args.limit is not None and args.limit <= 0:
        parser.error("limit 必须大于零")
    try:
        return run_extraction(args)
    except KeyboardInterrupt:
        print("\n已中断，完成的缓存已保留。", file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(status=1, message=f"错误：{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
