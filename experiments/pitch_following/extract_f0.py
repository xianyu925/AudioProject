import argparse
import csv
import hashlib
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
import librosa
import numpy as np
import torch
import torchaudio
from huggingface_hub import hf_hub_download

SCRIPT_DIR = Path(__file__).expanduser().resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.rmvpe import RMVPE

DEFAULT_PAIRS_CSV = SCRIPT_DIR/"outputs/nus48e_full/pairs.csv"

MODEL_SAMPLE_RATE = 44100
F0_SAMPLE_RATE = 16000
F0_HOP_LENGTH = 160
REFERENCE_MAX_SECONDS = 25.0


def load_audio_jobs(pairs_csv: Path) -> list[dict]:
    """读取配对清单"""
    pairs_csv = pairs_csv.expanduser().resolve()
    if not pairs_csv.is_file():
        raise FileNotFoundError(f"配对清单不存在：{pairs_csv}")

    jobs = {}
    pair_ids = set()

    with pairs_csv.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required_fields = {
            "pair_id", "source_singer", "source_song", "source_wav",
            "target_singer", "reference_song", "reference_wav",
        }
        missing = required_fields - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"配对清单缺少字段：{sorted(missing)}")

        for line_number, row in enumerate(reader, start=2):
            if any(not (row.get(field) or "").strip() for field in required_fields):
                raise ValueError(f"配对清单第 {line_number} 行存在空字段")
            pair_id = row["pair_id"].strip()
            if pair_id in pair_ids:
                raise ValueError(f"重复配对：{pair_id}")
            pair_ids.add(pair_id)

            specifications = [(
                "source", 
                f"{row['source_singer']}_{row['source_song']}",
                row['source_wav'],
                None,   # 完整源录音
            ), (
                "reference",
                f"{row['target_singer']}_{row['reference_song']}",
                row['reference_wav'],
                REFERENCE_MAX_SECONDS,
            )]

            for role, audio_id, wav_name, max_seconds in specifications:
                wav_path = Path(wav_name.strip()).expanduser()
                if not wav_path.is_absolute():
                    wav_path = PROJECT_ROOT / wav_path
                wav_path = wav_path.resolve()
                if not wav_path.is_file():
                    raise FileNotFoundError(f"{pair_id} 的音频不存在：{wav_path}")

                key = (role, str(wav_path))
                if key in jobs and jobs[key]["audio_id"] != audio_id:
                    raise ValueError(f"同一音频被赋予不同 ID：{wav_path}")
                jobs[key] = {
                    "role": role,
                    "audio_id": audio_id,
                    "wav_path": str(wav_path),
                    "max_seconds": max_seconds,
                }

    result = list(jobs.values())
    identifiers = [(job['role'], job['audio_id']) for job in result]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("不同音频使用了相同的角色与 audio_id")
    result.sort(key=lambda job: (job['role'] != "source", job['audio_id']))
    return result


def load_rmvpe(
    checkpoint_path: Path | None = None,
    device: str = "cuda:0",
) -> tuple[RMVPE, Path]:
    """加载一次 RMVPE，供全部音频复用。"""
    torch_device = torch.device(device)

    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请检查环境或显式选择 CPU。")

    if checkpoint_path is None:
        checkpoint_path = Path(
            hf_hub_download(
                repo_id="lj1995/VoiceConversionWebUI",
                filename="rmvpe.pt",
                cache_dir=str(PROJECT_ROOT / "checkpoints"),
            )
        )

    checkpoint_path = checkpoint_path.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"RMVPE checkpoint 不存在：{checkpoint_path}"
        )

    extractor = RMVPE(
        str(checkpoint_path),
        is_half=False,
        device=torch_device,
    )
    return extractor, checkpoint_path


@torch.inference_mode()
def extract_one_f0(
    job: dict,
    extractor: RMVPE,
    threshold: float = 0.03,
) -> dict:
    """完整提取源录音；目标参考只处理指定的前缀。"""
    wav_path = Path(job["wav_path"]).expanduser().resolve()

    if not 0 <= threshold <= 1:
        raise ValueError(f"无效的 RMVPE 阈值：{threshold}")

    # 与 YingMusic-SVC 的音频读取及重采样方式一致。
    audio, sample_rate = librosa.load(
        str(wav_path),
        sr=MODEL_SAMPLE_RATE,
        mono=True,
        dtype=np.float32,
    )

    max_seconds = job["max_seconds"]
    if max_seconds is not None:
        if max_seconds <= 0:
            raise ValueError(f"无效的音频时长限制：{max_seconds}")
        audio = audio[:int(max_seconds * sample_rate)]

    if audio.size == 0:
        raise ValueError(f"音频为空：{wav_path}")
    if not np.isfinite(audio).all():
        raise ValueError(f"音频包含非有限数值：{wav_path}")

    duration_s = audio.size / sample_rate
    waveform = torch.from_numpy(audio).unsqueeze(0)
    waveform = waveform.to(extractor.device)
    waveform_16k = torchaudio.functional.resample(
        waveform,
        orig_freq=int(sample_rate),
        new_freq=F0_SAMPLE_RATE,
    )[0]

    f0_hz = np.asarray(
        extractor.infer_from_audio(waveform_16k, thred=threshold),
        dtype=np.float32,
    )
    if (
        f0_hz.ndim != 1
        or f0_hz.size == 0
        or f0_hz.size != waveform_16k.numel() // F0_HOP_LENGTH + 1
        or not np.isfinite(f0_hz).all()
        or np.any(f0_hz < 0)
    ):
        raise ValueError(f"RMVPE 返回了无效 F0：{wav_path}")

    time_s = (
        np.arange(f0_hz.size, dtype=np.float64)
        * F0_HOP_LENGTH
        / F0_SAMPLE_RATE
    )

    # 排除中心时间落在实际音频时长之外的补齐帧。
    in_audio = time_s < duration_s
    time_s = time_s[in_audio]
    f0_hz = f0_hz[in_audio]

    return {
        "time_s": time_s,
        "f0_hz": f0_hz,
        "voiced": f0_hz > 0,
        "metadata": {
            "role": job["role"],
            "audio_id": job["audio_id"],
            "wav_path": str(wav_path),
            "duration_s": float(duration_s),
            "max_seconds": max_seconds,
            "waveform_sample_rate": MODEL_SAMPLE_RATE,
            "f0_sample_rate": F0_SAMPLE_RATE,
            "hop_length": F0_HOP_LENGTH,
            "threshold": float(threshold),
            "extractor": "rmvpe",
            "is_half": False,
            "review_status": "automatic_unreviewed",
        },
    }


def sha256_file(path: Path) -> str:
    """计算输入或模型指纹，避免误用旧缓存。"""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_f0_cache(path: Path, result: dict) -> None:
    """原子保存数值数组和 JSON 元数据；读取时无需启用 pickle。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.stem}-",
            suffix=".npz", delete=False,
        ) as file:
            temporary_path = Path(file.name)
            np.savez_compressed(
                file,
                time_s=result["time_s"],
                f0_hz=result["f0_hz"],
                voiced=result["voiced"],
                metadata_json=np.array(json.dumps(
                    result["metadata"], ensure_ascii=False,
                    sort_keys=True, allow_nan=False,
                )),
            )
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_f0_cache(path: Path, expected_metadata: dict) -> dict:
    """只复用输入、权重、代码和提取设置一致的缓存。"""
    with np.load(path, allow_pickle=False) as archive:
        result = {
            "time_s": archive["time_s"].copy(),
            "f0_hz": archive["f0_hz"].copy(),
            "voiced": archive["voiced"].copy(),
            "metadata": json.loads(str(archive["metadata_json"].item())),
        }

    for key, expected in expected_metadata.items():
        if result["metadata"].get(key) != expected:
            raise ValueError(
                f"缓存的 {key} 与当前设置不一致：{path}。"
                "请换输出目录，或使用 --overwrite 重新提取。"
            )

    times, f0, voiced = result["time_s"], result["f0_hz"], result["voiced"]
    if (
        times.ndim != 1 or times.size == 0
        or times.shape != f0.shape or times.shape != voiced.shape
        or not np.isfinite(times).all() or not np.isfinite(f0).all()
        or np.any(f0 < 0) or np.any(times < 0)
        or not np.array_equal(voiced, f0 > 0)
    ):
        raise ValueError(f"F0 缓存数组无效：{path}")
    duration = result["metadata"]["duration_s"]
    expected_times = np.arange(times.size) * F0_HOP_LENGTH / F0_SAMPLE_RATE
    if (
        not np.isfinite(duration) or duration <= 0
        or not np.allclose(times, expected_times, atol=1e-9, rtol=0)
        or np.any(times >= duration)
    ):
        raise ValueError(f"F0 缓存时间轴无效：{path}")
    expected_frames = int(np.ceil(duration * F0_SAMPLE_RATE / F0_HOP_LENGTH - 1e-9))
    if times.size != expected_frames:
        raise ValueError(f"F0 缓存未覆盖完整音频：{path}")
    return result


INDEX_FIELDS = [
    "role", "audio_id", "wav_path", "f0_path", "status",
    "duration_s", "n_frames", "voiced_fraction", "error",
]


def save_progress(output_dir: Path, rows: list[dict], summary: dict) -> None:
    """每处理完一条音频就更新进度；中断后仍保留已完成的缓存。"""
    for filename in ("index.csv", "summary.json"):
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", dir=output_dir,
                prefix=".progress-", delete=False,
            ) as file:
                temporary_path = Path(file.name)
                if filename.endswith(".csv"):
                    writer = csv.DictWriter(file, fieldnames=INDEX_FIELDS)
                    writer.writeheader()
                    writer.writerows(rows)
                else:
                    json.dump(summary, file, ensure_ascii=False, indent=2, allow_nan=False)
                    file.write("\n")
            temporary_path.replace(output_dir / filename)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)


def run_extraction(args: argparse.Namespace) -> int:
    jobs = load_audio_jobs(args.pairs_csv)
    if not jobs:
        raise ValueError("配对清单中没有音频任务")
    selected = [job for job in jobs if args.role == "all" or job["role"] == args.role]
    if args.limit is not None:
        selected = selected[:args.limit]
    if not selected:
        raise ValueError("没有符合筛选条件的音频任务")
    selected_keys = {(job["role"], job["audio_id"]) for job in selected}

    counts = Counter(job["role"] for job in jobs)
    print(f"清单去重：{counts['source']} 条源录音，{counts['reference']} 条参考", flush=True)
    print(f"本次选中：{len(selected)} / {len(jobs)} 条", flush=True)
    if args.dry_run:
        for job in selected:
            scope = "完整录音" if job["max_seconds"] is None else f"前 {job['max_seconds']:g} 秒"
            print(f"  {job['role']}/{job['audio_id']} [{scope}] {job['wav_path']}")
        return 0

    output_dir = (args.output_dir or args.pairs_csv.resolve().parent / "f0" / "rmvpe")
    output_dir = output_dir.expanduser().resolve()
    extractor, checkpoint_path = load_rmvpe(args.checkpoint, args.device)
    settings = {
        "cache_version": 1,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "extraction_code_sha256": sha256_file(Path(__file__).resolve()),
        "rmvpe_code_sha256": sha256_file(PROJECT_ROOT / "modules" / "rmvpe.py"),
        "waveform_sample_rate": MODEL_SAMPLE_RATE,
        "f0_sample_rate": F0_SAMPLE_RATE,
        "hop_length": F0_HOP_LENGTH,
        "threshold": args.threshold,
        "is_half": False,
        "device": str(extractor.device),
        "torch_version": str(torch.__version__),
        "torchaudio_version": str(torchaudio.__version__),
        "librosa_version": str(librosa.__version__),
        "numpy_version": str(np.__version__),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for job in jobs:
        if Path(job["audio_id"]).name != job["audio_id"] or job["audio_id"] in ("", ".", ".."):
            raise ValueError(f"无效的 audio_id：{job['audio_id']}")
        rows.append({
            "role": job["role"], "audio_id": job["audio_id"],
            "wav_path": job["wav_path"],
            "f0_path": str(output_dir / job["role"] / f"{job['audio_id']}.npz"),
            "status": "pending" if (job["role"], job["audio_id"]) in selected_keys else "not_selected",
            "duration_s": "", "n_frames": "",
            "voiced_fraction": "", "error": "",
        })
    row_lookup = {(row["role"], row["audio_id"]): row for row in rows}
    summary = {
        "pairs_csv": str(args.pairs_csv.expanduser().resolve()),
        "pairs_sha256": sha256_file(args.pairs_csv.expanduser().resolve()),
        "checkpoint": str(checkpoint_path), "settings": settings,
        "total_jobs": len(jobs), "selected_jobs": len(selected),
        "complete": False,
        "note": "本次未选任务标记 not_selected；既有 NPZ 不会因此被删除。参考 F0 尚未人工核验。",
    }

    def update_progress():
        summary["status_counts"] = dict(Counter(row["status"] for row in rows))
        summary["complete"] = all(row["status"] in ("success", "cached") for row in rows)
        save_progress(output_dir, rows, summary)

    update_progress()
    for number, job in enumerate(selected, start=1):
        row = row_lookup[(job["role"], job["audio_id"])]
        cache_path = Path(row["f0_path"])
        try:
            expected = {
                **settings,
                "role": job["role"], "audio_id": job["audio_id"],
                "wav_path": job["wav_path"], "max_seconds": job["max_seconds"],
                "audio_sha256": sha256_file(Path(job["wav_path"])),
            }
            if cache_path.exists() and not args.overwrite:
                result = load_f0_cache(cache_path, expected)
                row["status"] = "cached"
            else:
                result = extract_one_f0(job, extractor, threshold=args.threshold)
                result["metadata"].update(expected)
                result["metadata"]["checkpoint"] = str(checkpoint_path)
                save_f0_cache(cache_path, result)
                row["status"] = "success"
            row.update(
                duration_s=result["metadata"]["duration_s"],
                n_frames=int(result["f0_hz"].size),
                voiced_fraction=float(result["voiced"].mean()),
            )
            print(f"[{number}/{len(selected)}] {row['status']}: {job['role']}/{job['audio_id']}", flush=True)
        except Exception as exc:
            row["status"] = "failed"
            row["error"] = f"{type(exc).__name__}: {exc}"
            print(f"[{number}/{len(selected)}] failed: {job['audio_id']} — {row['error']}", flush=True)
        update_progress()

    print(f"\n状态汇总：{summary['status_counts']}", flush=True)
    print(f"缓存与进度：{output_dir}", flush=True)
    return 1 if summary["status_counts"].get("failed", 0) else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="根据配对清单批量提取 RMVPE F0")
    parser.add_argument("--pairs-csv", type=Path, default=DEFAULT_PAIRS_CSV)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None, help="本地 rmvpe.pt；省略时按项目设置下载")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threshold", type=float, default=0.03)
    parser.add_argument("--role", choices=("all", "source", "reference"), default="all")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 条去重任务，用于试跑")
    parser.add_argument("--dry-run", action="store_true", help="仅检查和列出任务，不下载或加载模型")
    parser.add_argument("--overwrite", action="store_true", help="重新提取并替换本次选中任务的缓存")
    args = parser.parse_args(argv)
    args.pairs_csv = args.pairs_csv.expanduser().resolve()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold 必须在 0 到 1 之间")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit 必须大于零")
    try:
        return run_extraction(args)
    except KeyboardInterrupt:
        print("\n提取已中断，已完成的缓存和进度已保留。", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(status=1, message=f"错误：{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
