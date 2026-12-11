"""仅计算词级 WER；复用冻结的 ASR 转写，不运行识别模型。"""

import argparse
import csv
import importlib.metadata
import json
from pathlib import Path
import sys

import jiwer
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from evaluate_lyrics import DEFAULT_CONVERSION_DIR, DEFAULT_MODEL_DIR, aggregate, fingerprint, make_jobs, normalizer
from extract_f0 import sha256_file
from score_pitch import save_csv, save_json


def word_errors(reference, hypothesis):
    if not reference.strip():
        raise ValueError("参考文本为空，WER 未定义")
    result = jiwer.process_words(reference, hypothesis)
    return {"wer": float(result.wer), "n_reference_words": len(reference.split()),
            "hits": int(result.hits), "substitutions": int(result.substitutions),
            "deletions": int(result.deletions), "insertions": int(result.insertions)}


def run(args):
    jobs, pairs, context = make_jobs(args.conversion_dir)
    config = json.loads((args.asr_dir / "run_config.json").read_text())
    progress = json.loads((args.asr_dir / "transcription_summary.json").read_text())
    if not progress["complete"] or progress["fingerprint"] != config["fingerprint"]:
        raise ValueError("需要完整且一致的 ASR 转写缓存")
    if fingerprint(config["settings"]) != config["fingerprint"]:
        raise ValueError("ASR 配置指纹无效")
    settings = config["settings"]
    if settings["conversion_fingerprint"] != context["conversion_fingerprint"] or settings["pairs_sha256"] != context["pairs_sha256"]:
        raise ValueError("ASR 转写与当前转换配对不一致")
    normalizer_path = args.model_dir / "normalizer.json"
    if sha256_file(normalizer_path) != settings["model"]["files"]["normalizer.json"]["sha256"]:
        raise ValueError("文本规范化文件与识别时不一致")
    normalize = normalizer(args.model_dir)
    records, hashes = {}, {}
    for job in jobs:
        path = args.asr_dir / "transcripts" / job["role"] / f"{job['audio_id']}.json"
        record = json.loads(path.read_text())
        if record["fingerprint"] != config["fingerprint"] or record["job"] != job or record["status"] != "success":
            raise ValueError(f"ASR 缓存不一致：{job['audio_id']}")
        if sha256_file(Path(job["wav_path"])) != job["audio_sha256"]:
            raise ValueError(f"音频已变化：{job['audio_id']}")
        if normalize(record["text"]) != record["normalized_text"]:
            raise ValueError(f"规范化文本不一致：{job['audio_id']}")
        records[(job["role"], job["audio_id"])] = record["normalized_text"]
        hashes[str(path)] = sha256_file(path)

    references = None
    if args.references_csv:
        with args.references_csv.open(encoding="utf-8-sig", newline="") as file:
            reference_rows = list(csv.DictReader(file))
        references = {row["audio_id"]: row for row in reference_rows}
        sources = [job for job in jobs if job["role"] == "source"]
        if len(references) != len(reference_rows) or set(references) != {job["audio_id"] for job in sources}:
            raise ValueError("人工歌词必须与全部源录音一一对应")
        for job in sources:
            reference = references[job["audio_id"]]
            if (reference["review_status"] != "approved" or not reference["reviewer"].strip()
                    or not normalize(reference["reference_text"])):
                raise ValueError(f"参考歌词尚未核验：{job['audio_id']}")
            if reference["audio_sha256"] != job["audio_sha256"]:
                raise ValueError(f"参考歌词对应的音频不一致：{job['audio_id']}")

    mode = "verified_reference_wer_only" if references is not None else "asr_consistency_wer"
    destination = args.output_dir or args.asr_dir / "scores" / mode
    if destination.resolve() in (args.asr_dir.resolve(), args.conversion_dir.resolve(), args.model_dir.resolve()):
        raise ValueError("评分结果必须使用独立目录")
    destination.mkdir(parents=True, exist_ok=True)
    metrics = ("source_wer", "output_wer", "delta_wer") if references is not None else ("asr_disagreement_wer",)
    rows = []
    for pair in pairs:
        source_id = f"{pair['source_singer']}_{pair['source_song']}"
        source, output = records[("source", source_id)], records[("output", pair["audio_id"])]
        row = {"pair_id": pair["audio_id"], "source_singer": pair["source_singer"],
               "source_song": pair["source_song"], "target_singer": pair["target_singer"],
               "shift_semitones": pair["shift_semitones"], "status": "failed", "error": ""}
        try:
            if references is None:
                errors = word_errors(source, output)
                row.update(asr_disagreement_wer=errors.pop("wer"), **errors)
            else:
                reference = normalize(references[source_id]["reference_text"])
                source_errors, output_errors = word_errors(reference, source), word_errors(reference, output)
                row.update(source_wer=source_errors["wer"], output_wer=output_errors["wer"],
                           delta_wer=output_errors["wer"] - source_errors["wer"])
                row.update({f"source_{key}": value for key, value in source_errors.items() if key != "wer"})
                row.update({f"output_{key}": value for key, value in output_errors.items() if key != "wer"})
            row["status"] = "scored"
        except ValueError as exc:
            row["error"] = str(exc)
        rows.append(row)

    macro, singers = aggregate(rows, metrics)
    rng = np.random.default_rng(2026)
    intervals = {}
    for metric in metrics:
        values = np.array([row[metric] for row in singers])
        intervals[metric] = [float(value) for value in np.quantile(
            rng.choice(values, size=(2000, len(values))).mean(axis=1), [0.025, 0.975]
        )] if len(values) >= 2 else None
    groups = {}
    for field in ("target_singer", "shift_semitones"):
        groups[field] = []
        for value in sorted({row[field] for row in rows}, key=str):
            subset = [row for row in rows if row[field] == value]
            scores, _ = aggregate(subset, metrics)
            groups[field].append({field: value, "n_pairs": len(subset),
                                  "n_scored": sum(row["status"] == "scored" for row in subset), **scores})
    summary = {"mode": mode, "metrics": list(metrics), "planned_pairs": len(pairs),
               "scored_pairs": sum(row["status"] == "scored" for row in rows),
               "complete": all(row["status"] == "scored" for row in rows),
               "primary_singer_macro": macro, "source_singer_bootstrap_95ci": intervals,
               "bootstrap_samples": 2000, "bootstrap_seed": 2026, "by_group": groups,
               "verified_lyric_wer_available": references is not None,
               "human_intelligibility_measured": False,
               "reference": "human verified lyrics" if references is not None else "automatic unreviewed source ASR"}
    protocol = {"version": 2, "metrics": list(metrics), "asr_fingerprint": config["fingerprint"],
                "word_error_formula": "(substitutions + deletions + insertions) / reference words; no clipping",
                "aggregation": "mean pairs within source singer, then equal mean of source singers",
                "normalization": "original frozen Whisper EnglishTextNormalizer output",
                "reference": summary["reference"],
                "references_sha256": sha256_file(args.references_csv) if references is not None else None,
                "transcript_sha256": hashes, "score_code_sha256": sha256_file(Path(__file__)),
                "jiwer_version": importlib.metadata.version("jiwer")}
    save_csv(destination / "per_pair.csv", rows)
    save_csv(destination / "by_source_singer.csv", singers)
    for field, values in groups.items():
        save_csv(destination / f"by_{field}.csv", values)
    save_json(destination / "protocol.json", protocol)
    save_json(destination / "summary.json", summary)
    print(f"WER 评分完成：{summary['scored_pairs']}/{len(pairs)}")
    for metric in metrics:
        if macro[metric] is not None:
            low, high = intervals[metric] or (None, None)
            print(f"{metric}: {macro[metric]:.2%}" + (f"；95% CI {low:.2%}–{high:.2%}" if low is not None else ""))
    print(f"评分目录：{destination}")
    return 0 if summary["complete"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conversion-dir", type=Path, default=DEFAULT_CONVERSION_DIR)
    parser.add_argument("--asr-dir", type=Path)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--references-csv", type=Path)
    args = parser.parse_args()
    args.conversion_dir = args.conversion_dir.expanduser().resolve()
    args.asr_dir = (args.asr_dir or args.conversion_dir / "lyrics/whisper_large_v3_turbo_v1").expanduser().resolve()
    args.model_dir = args.model_dir.expanduser().resolve()
    return run(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        raise SystemExit(1)
