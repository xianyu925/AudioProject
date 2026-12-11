"""完整录音 ASR 与歌词评分；没有人工歌词时只报告自动转写差异。"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/ymsvc-lyrics-numba-cache")
sys.path.insert(0, str(SCRIPT_DIR))
from extract_f0 import sha256_file
from extract_output_f0 import DEFAULT_CONVERSION_DIR, DEFAULT_SOURCE_F0_DIR, load_context
from score_pitch import save_csv, save_json

DEFAULT_MODEL_DIR = SCRIPT_DIR.parents[1] / "checkpoints" / "lyrics_asr" / "whisper-large-v3-turbo"
GENERATION = {
    "language": "english", "task": "transcribe", "num_beams": 1,
    "do_sample": False, "temperature": 0.0, "max_new_tokens": 440,
    "condition_on_prev_tokens": False, "return_timestamps": True,
    "compression_ratio_threshold": 2.4, "logprob_threshold": -1.0,
    "no_speech_threshold": 0.6,
}


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def make_jobs(conversion_dir):
    pairs, context = load_context(conversion_dir, DEFAULT_SOURCE_F0_DIR)
    jobs, sources = [], set()
    for pair in pairs:
        source_id = f"{pair['source_singer']}_{pair['source_song']}"
        if source_id not in sources:
            sources.add(source_id)
            jobs.append({"role": "source", "audio_id": source_id,
                         "wav_path": pair["source_wav"], "audio_sha256": pair["source_audio_sha256"]})
        jobs.append({"role": "output", "audio_id": pair["audio_id"],
                     "wav_path": pair["wav_path"], "audio_sha256": pair["expected_audio_sha256"]})
    return jobs, pairs, context


def model_manifest(directory):
    manifest = json.loads((directory / "download_manifest.json").read_text())
    if manifest["model_id"] != "openai/whisper-large-v3-turbo":
        raise ValueError("模型标识不符")
    for name, expected in manifest["files"].items():
        path = directory / name
        if path.stat().st_size != expected["bytes"] or sha256_file(path) != expected["sha256"]:
            raise ValueError(f"模型文件校验失败：{name}")
    return manifest


def normalizer(directory):
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
    return EnglishTextNormalizer(json.loads((directory / "normalizer.json").read_text()))


def word_errors(reference, hypothesis):
    import jiwer
    if not reference.strip():
        raise ValueError("归一化参考为空，不能计算有意义的 WER")
    words = jiwer.process_words(reference, hypothesis)
    chars = jiwer.process_characters(reference.replace(" ", ""), hypothesis.replace(" ", ""))
    return {
        "wer": float(words.wer), "cer": float(chars.cer), "n_reference_words": len(reference.split()),
        "hits": words.hits, "substitutions": words.substitutions,
        "deletions": words.deletions, "insertions": words.insertions,
    }


def self_test():
    tests = [("a b c", "a b c", 0), ("a b c", "a x c", 1 / 3),
             ("a b c", "a c", 1 / 3), ("a b c", "a b c d", 1 / 3),
             ("a b c", "", 1), ("a", "a b c", 2)]
    for reference, hypothesis, expected in tests:
        result = word_errors(reference, hypothesis)
        assert np.isclose(result["wer"], expected)
        assert result["hits"] + result["substitutions"] + result["deletions"] == result["n_reference_words"]
    try:
        word_errors("", "a")
    except ValueError:
        pass
    else:
        raise AssertionError("空参考未被拒绝")
    return len(tests) + 1


def transcribe(args, jobs, context):
    import librosa
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    manifest = model_manifest(args.model_dir)
    settings = {
        "version": 1, "conversion_fingerprint": context["conversion_fingerprint"],
        "pairs_sha256": context["pairs_sha256"], "model": manifest,
        "generation": GENERATION, "sample_rate": 16000,
        "audio_loading": "librosa mono resample directly to 16000; full recording; no VAD or external crop",
        "long_form": "native sequential timestamp decoding, truncation=False; no lyric prompt",
        "normalization": "Whisper EnglishTextNormalizer; CER excludes spaces",
        "device": args.device, "dtype": "float16" if args.device.startswith("cuda") else "float32",
        "seed": 2026, "code_sha256": sha256_file(Path(__file__)),
        "versions": {package: importlib.metadata.version(package) for package in
                     ("torch", "transformers", "librosa", "numpy", "jiwer")},
    }
    digest = fingerprint(settings)
    config = args.output_dir / "run_config.json"
    if config.exists() and json.loads(config.read_text())["fingerprint"] != digest:
        raise ValueError("ASR 配置已变化，请指定新的 --output-dir，避免混用转写")
    save_json(config, {"fingerprint": digest, "settings": settings})
    selected = jobs[:args.limit] if args.limit else jobs
    selected_ids = {(job["role"], job["audio_id"]) for job in selected}
    rows = [{**job, "status": "pending" if (job["role"], job["audio_id"]) in selected_ids else "not_selected",
             "record_path": str(args.output_dir / "transcripts" / job["role"] / f"{job['audio_id']}.json"),
             "elapsed_s": "", "error": ""} for job in jobs]
    row_map = {(row["role"], row["audio_id"]): row for row in rows}

    def progress():
        save_csv(args.output_dir / "index.csv", rows)
        save_json(args.output_dir / "transcription_summary.json", {
            "fingerprint": digest, "total_jobs": len(jobs), "selected_jobs": len(selected),
            "status_counts": dict(Counter(row["status"] for row in rows)),
            "complete": all(row["status"] in ("success", "cached") for row in rows),
        })

    model = processor = None
    normalize = normalizer(args.model_dir)
    progress()
    for number, job in enumerate(selected, 1):
        row = row_map[(job["role"], job["audio_id"])]
        path = Path(row["record_path"])
        started = time.monotonic()
        try:
            if sha256_file(Path(job["wav_path"])) != job["audio_sha256"]:
                raise ValueError("音频内容与生成阶段记录不一致")
            if path.exists():
                record = json.loads(path.read_text())
                if record["fingerprint"] != digest or record["job"] != job or record["status"] != "success":
                    raise ValueError("已有转写缓存与当前任务不一致")
                if record["normalized_text"] != normalize(record["text"]):
                    raise ValueError("已有转写文本或归一化结果被修改")
                row["status"] = "cached"
            else:
                if model is None:
                    torch.set_num_threads(8)
                    torch.manual_seed(2026)
                    if args.device.startswith("cuda") and not torch.cuda.is_available():
                        raise RuntimeError("GPU 不可用；请在允许访问 GPU 的环境运行")
                    dtype = torch.float16 if args.device.startswith("cuda") else torch.float32
                    processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True)
                    model = AutoModelForSpeechSeq2Seq.from_pretrained(
                        args.model_dir, torch_dtype=dtype, low_cpu_mem_usage=True,
                        use_safetensors=True, local_files_only=True, attn_implementation="sdpa",
                    ).to(args.device).eval()
                    model.generation_config.forced_decoder_ids = None
                    print("完整 ASR 模型加载完成", flush=True)
                audio, sample_rate = librosa.load(job["wav_path"], sr=16000, mono=True)
                if not audio.size or not np.isfinite(audio).all():
                    raise ValueError("音频为空或包含非有限数值")
                inputs = processor(audio, sampling_rate=sample_rate, return_tensors="pt",
                                   truncation=False, padding="longest", return_attention_mask=True)
                inputs = inputs.to(args.device, dtype=model.dtype)
                with torch.inference_mode():
                    tokens = model.generate(**inputs, **GENERATION)
                text = processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
                record = {"fingerprint": digest, "job": job, "status": "success",
                          "duration_s": len(audio) / sample_rate,
                          "text": text, "normalized_text": normalize(text),
                          "text_with_timestamps": processor.batch_decode(tokens, skip_special_tokens=True, decode_with_timestamps=True)[0],
                          "reference_status": "automatic_unreviewed",
                          "elapsed_s": time.monotonic() - started}
                save_json(path, record)
                row["status"] = "success"
            row["elapsed_s"] = time.monotonic() - started
            print(f"[{number}/{len(selected)}] {row['status']}: {job['role']}/{job['audio_id']}", flush=True)
        except Exception as exc:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            print(f"[{number}/{len(selected)}] failed: {job['audio_id']} — {row['error']}", flush=True)
        progress()
    print(f"转写状态：{dict(Counter(row['status'] for row in rows))}", flush=True)
    return all(row["status"] in ("success", "cached") for row in rows)


def aggregate(rows, metrics):
    groups = defaultdict(list)
    for row in rows:
        if row["status"] == "scored":
            groups[row["source_singer"]].append(row)
    singers = [{"source_singer": singer, "n_pairs": len(group),
                **{metric: float(np.mean([row[metric] for row in group])) for metric in metrics}}
               for singer, group in sorted(groups.items())]
    macro = {metric: float(np.mean([row[metric] for row in singers])) if singers else None for metric in metrics}
    return macro, singers


def score(args, jobs, pairs, context):
    summary = json.loads((args.output_dir / "transcription_summary.json").read_text())
    if not summary["complete"]:
        raise ValueError("请先完成全部 120 条转写；当前结果不能作为完整实验")
    config = json.loads((args.output_dir / "run_config.json").read_text())
    if config["settings"]["conversion_fingerprint"] != context["conversion_fingerprint"] or summary["fingerprint"] != config["fingerprint"]:
        raise ValueError("ASR 转写不属于当前转换实验")
    records, record_hashes = {}, {}
    for job in jobs:
        path = args.output_dir / "transcripts" / job["role"] / f"{job['audio_id']}.json"
        record = json.loads(path.read_text())
        if record["fingerprint"] != config["fingerprint"] or record["job"] != job or record["status"] != "success":
            raise ValueError(f"转写缓存不一致：{job['audio_id']}")
        if sha256_file(Path(job["wav_path"])) != job["audio_sha256"]:
            raise ValueError(f"音频已被修改：{job['audio_id']}")
        records[(job["role"], job["audio_id"])] = record
        record_hashes[str(path)] = sha256_file(path)
    normalize = normalizer(args.model_dir)
    for record in records.values():
        if record["normalized_text"] != normalize(record["text"]):
            raise ValueError("转写文本与冻结的归一化规则不一致")
    source_jobs = [job for job in jobs if job["role"] == "source"]
    review_path = args.output_dir / "reference_review.csv"
    if not review_path.exists():
        save_csv(review_path, [{"audio_id": job["audio_id"], "source_wav": job["wav_path"],
                               "audio_sha256": job["audio_sha256"],
                               "draft_text": records[("source", job["audio_id"])]["text"],
                               "reference_text": "", "review_status": "pending", "reviewer": "", "notes": ""}
                              for job in source_jobs])
    references = None
    if args.references_csv:
        with args.references_csv.open(encoding="utf-8-sig", newline="") as file:
            reference_rows = list(csv.DictReader(file))
        references = {row["audio_id"]: row for row in reference_rows}
        if len(references) != len(reference_rows) or set(references) != {job["audio_id"] for job in source_jobs}:
            raise ValueError("人工歌词必须与 40 条源录音一一对应")
        for job in source_jobs:
            row = references[job["audio_id"]]
            if row["review_status"] != "approved" or not row["reviewer"].strip() or not normalize(row["reference_text"]):
                raise ValueError(f"歌词尚未核验：{job['audio_id']}")
            if row["audio_sha256"] != job["audio_sha256"]:
                raise ValueError(f"人工歌词对应的源音频不一致：{job['audio_id']}")
    mode = "verified_reference_wer" if references is not None else "asr_consistency_only"
    destination = args.output_dir / "scores" / mode
    destination.mkdir(parents=True, exist_ok=True)
    metrics = ("source_wer", "output_wer", "delta_wer", "output_cer") if references is not None else ("asr_disagreement_wer", "asr_disagreement_cer")
    rows = []
    for pair in pairs:
        source_id = f"{pair['source_singer']}_{pair['source_song']}"
        source = records[("source", source_id)]["normalized_text"]
        output = records[("output", pair["audio_id"])]["normalized_text"]
        row = {"pair_id": pair["audio_id"], "source_singer": pair["source_singer"],
               "target_singer": pair["target_singer"], "source_song": pair["source_song"],
               "shift_semitones": pair["shift_semitones"], "status": "failed", "error": ""}
        try:
            if references is None:
                errors = word_errors(source, output)
                row.update({"asr_disagreement_wer": errors.pop("wer"), "asr_disagreement_cer": errors.pop("cer"), **errors})
            else:
                reference = normalize(references[source_id]["reference_text"])
                source_errors, output_errors = word_errors(reference, source), word_errors(reference, output)
                row.update(source_wer=source_errors["wer"], output_wer=output_errors["wer"],
                           delta_wer=output_errors["wer"] - source_errors["wer"], output_cer=output_errors["cer"])
                row.update({f"source_{k}": v for k, v in source_errors.items() if k not in ("wer", "cer")})
                row.update({f"output_{k}": v for k, v in output_errors.items() if k not in ("wer", "cer")})
            row["status"] = "scored"
        except ValueError as exc:
            row["error"] = str(exc)
        rows.append(row)
    macro, singers = aggregate(rows, metrics)
    rng = np.random.default_rng(2026)
    intervals = {}
    for metric in metrics:
        values = np.array([row[metric] for row in singers])
        intervals[metric] = list(np.quantile(rng.choice(values, size=(2000, values.size)).mean(axis=1), [0.025, 0.975])) if values.size >= 2 else None
    by_group = {}
    for field in ("target_singer", "shift_semitones"):
        by_group[field] = []
        for group in sorted({row[field] for row in rows}, key=str):
            subset = [row for row in rows if row[field] == group]
            result, _ = aggregate(subset, metrics)
            by_group[field].append({field: group, "n_pairs": len(subset), **result})
    result = {"mode": mode, "planned_pairs": len(pairs), "scored_pairs": sum(row["status"] == "scored" for row in rows),
              "complete": all(row["status"] == "scored" for row in rows), "primary_singer_macro": macro,
              "source_singer_bootstrap_95ci": intervals, "by_group": by_group,
              "bootstrap_samples": 2000, "bootstrap_seed": 2026,
              "verified_lyric_wer_available": references is not None,
              "human_intelligibility_measured": False,
              "note": "Without verified references, WER here is source-ASR/output-ASR disagreement only; source errors can be shared or corrected. It is not lyric ground-truth WER or human intelligibility.",
              "reference_review_csv": str(review_path)}
    protocol = {"mode": mode, "asr_fingerprint": config["fingerprint"],
                "aggregation": "mean pairs within source singer, then equal mean of source singers",
                "normalization": "Whisper EnglishTextNormalizer; CER removes spaces",
                "reference": "human verified reference_text" if references is not None else "automatic unreviewed source ASR",
                "references_sha256": sha256_file(args.references_csv) if references is not None else None,
                "transcript_sha256": record_hashes, "metric_code_sha256": sha256_file(Path(__file__)),
                "word_error_formula": "(substitutions + deletions + insertions) / reference words; not clipped at 1",
                "failed_pairs": "retained; empty normalized references are undefined, not zero error"}
    save_csv(destination / "per_pair.csv", rows)
    save_csv(destination / "by_source_singer.csv", singers)
    for field, values in by_group.items():
        save_csv(destination / f"by_{field}.csv", values)
    save_json(destination / "protocol.json", protocol)
    save_json(destination / "summary.json", result)
    save_json(destination / "self_tests.json", {"passed": self_test()})
    save_csv(args.output_dir / "transcripts.csv", [{"role": job["role"], "audio_id": job["audio_id"],
              "wav_path": job["wav_path"], "text": records[(job["role"], job["audio_id"])]["text"],
              "normalized_text": records[(job["role"], job["audio_id"])]["normalized_text"]} for job in jobs])
    print(json.dumps({"mode": mode, "scored_pairs": result["scored_pairs"], "primary": macro, "directory": str(destination)}, ensure_ascii=False, indent=2))
    return result["complete"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "transcribe", "score"), default="all")
    parser.add_argument("--conversion-dir", type=Path, default=DEFAULT_CONVERSION_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--references-csv", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    print(f"歌词评分器自检：{self_test()} 项通过", flush=True)
    if args.self_test:
        return 0
    args.model_dir = args.model_dir.expanduser().resolve()
    args.conversion_dir = args.conversion_dir.expanduser().resolve()
    args.output_dir = (args.output_dir or args.conversion_dir / "lyrics" / "whisper_large_v3_turbo_v1").expanduser().resolve()
    if args.output_dir in (args.conversion_dir, args.model_dir):
        parser.error("请为转写及评分使用独立输出目录")
    if args.limit is not None and args.limit <= 0:
        parser.error("limit 必须大于零")
    jobs, pairs, context = make_jobs(args.conversion_dir)
    print(f"识别任务：{len(jobs)} 条（40 条源录音 + 80 条输出）", flush=True)
    if args.dry_run:
        for job in jobs[:args.limit] if args.limit else jobs:
            print(f"{job['role']}/{job['audio_id']}：{job['wav_path']}")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "transcribe"):
        complete = transcribe(args, jobs, context)
        if not complete:
            return 1 if not args.limit else 0
    if args.stage in ("all", "score"):
        return 0 if score(args, jobs, pairs, context) else 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        raise SystemExit(1)
