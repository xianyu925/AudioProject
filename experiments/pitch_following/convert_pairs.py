"""按固定清单转换完整源录音，并记录实际自动移调量。"""

import argparse
from collections import Counter
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from importlib import metadata
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
os.environ.setdefault("HF_HUB_CACHE", str(PROJECT_ROOT / "checkpoints" / "hf_cache"))
for directory in (PROJECT_ROOT, SCRIPT_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import numpy as np
import soundfile as sf
import torch
import yaml

from extract_f0 import DEFAULT_PAIRS_CSV, load_audio_jobs, sha256_file


DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "YingMusic-SVC" / "YingMusic-SVC-full.pt"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "YingMusic-SVC.yml"
RESULT_FIELDS = [
    "pair_id", "source_singer", "source_song", "target_singer", "status",
    "shift_semitones", "seed", "source_wav", "reference_wav", "output_wav",
    "source_duration_s", "output_duration_s", "elapsed_s", "error",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class Tee:
    def __init__(self, terminal, file):
        self.terminal, self.file = terminal, file

    def write(self, value):
        self.file.write(value)
        return self.terminal.write(value)

    def flush(self):
        self.file.flush()
        self.terminal.flush()

    def isatty(self):
        return False

    @property
    def encoding(self):
        return self.terminal.encoding


@contextmanager
def capture_log(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", buffering=1) as file:
        file.write(f"\n=== {utc_now()} ===\n")
        with redirect_stdout(Tee(sys.stdout, file)), redirect_stderr(Tee(sys.stderr, file)):
            yield


@contextmanager
def project_directory():
    previous = Path.cwd()
    os.chdir(PROJECT_ROOT)
    try:
        yield
    finally:
        os.chdir(previous)


def load_pairs(path: Path) -> list[dict]:
    # 复用已有清单的字段、文件路径和去重检查。
    load_audio_jobs(path)
    with path.open(encoding="utf-8-sig", newline="") as file:
        pairs = list(csv.DictReader(file))
    for pair in pairs:
        pair_id = pair["pair_id"]
        if Path(pair_id).name != pair_id or pair_id in ("", ".", ".."):
            raise ValueError(f"无效的 pair_id：{pair_id}")
        for field in ("source_wav", "reference_wav"):
            wav = Path(pair[field]).expanduser()
            if not wav.is_absolute():
                wav = PROJECT_ROOT / wav
            pair[field] = str(wav.resolve())
    if not pairs:
        raise ValueError("配对清单为空")
    return pairs


def inference_arguments(args, pair: dict, run_dir: Path) -> SimpleNamespace:
    return SimpleNamespace(
        checkpoint=str(args.checkpoint), config=str(args.config),
        source=pair["source_wav"], target=pair["reference_wav"],
        diffusion_steps=args.steps, inference_cfg_rate=args.cfg_rate,
        fp16=not args.fp32, length_adjust=1.0, f0_condition=True,
        semi_tone_shift=None, accompany=None,
        output=str(run_dir / "audio"), expname=pair["pair_id"], uuid=pair["pair_id"],
    )


def validate_model_weights(model, checkpoint_path: Path) -> None:
    """原加载器较宽松；这里要求所有实际模型参数名称和形状匹配。"""
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    errors = []
    for module, network in model.items():
        parameters = {
            name.removeprefix("module."): value
            for name, value in state["net"][module].items()
        }
        for name, parameter in network.named_parameters():
            if name not in parameters or parameters[name].shape != parameter.shape:
                errors.append(f"{module}.{name}")
    if errors:
        raise ValueError(f"checkpoint 存在缺失或形状不匹配的模型参数：{errors[:10]}")
    print("主模型全部参数名称与形状校验通过。", flush=True)


def load_backend(inference_args, device):
    with project_directory():
        from my_inference import load_models_api, run_inference
        bundle = load_models_api(inference_args, device=device)
    validate_model_weights(bundle[0], Path(inference_args.checkpoint))
    return bundle, run_inference


def auxiliary_revisions() -> dict:
    """记录辅助模型在本地 HF 缓存中的仓库版本，不发起下载。"""
    from huggingface_hub.constants import HF_HUB_CACHE
    roots = [PROJECT_ROOT / "checkpoints", Path(HF_HUB_CACHE)]
    revisions = {}
    for repo in (
        "lj1995/VoiceConversionWebUI", "funasr/campplus",
        "nvidia/bigvgan_v2_44khz_128band_512x", "openai/whisper-small",
    ):
        values = set()
        for root in roots:
            ref = root / f"models--{repo.replace('/', '--')}" / "refs" / "main"
            if ref.is_file():
                values.add(ref.read_text().strip())
        revisions[repo] = sorted(values)
    return revisions


def build_specification(args, pairs: list[dict]) -> dict:
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["preprocess_params"]["sr"] != 44100:
        raise ValueError("本实验使用 44.1 kHz 的 YingMusic-SVC 配置")
    inputs = sorted({pair[field] for pair in pairs for field in ("source_wav", "reference_wav")})
    code_files = [PROJECT_ROOT / name for name in ("my_inference.py", "mm4.py", "hf_utils.py")]
    code_files += sorted((PROJECT_ROOT / "modules").rglob("*.py"))
    code_files.append(Path(__file__).resolve())
    packages = {}
    for package in ("torch", "torchaudio", "transformers", "huggingface-hub", "librosa", "numpy"):
        packages[package] = metadata.version(package)
    return {
        "protocol_version": 1,
        "pairs_sha256": sha256_file(args.pairs_csv),
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256_file(args.checkpoint),
        "config": str(args.config), "config_sha256": sha256_file(args.config),
        "code_sha256": {str(path.relative_to(PROJECT_ROOT)): sha256_file(path) for path in code_files},
        "input_sha256": {path: sha256_file(Path(path)) for path in inputs},
        "steps": args.steps, "cfg_rate": args.cfg_rate, "fp16": not args.fp32,
        "seed": args.seed, "device": str(torch.device(args.device)),
        "length_adjust": 1.0, "shift_mode": "project_auto", "reference_max_seconds": 25,
        "packages": packages,
    }


def save_progress(run_dir: Path, records: dict, selected_count: int) -> dict:
    rows = list(records.values())
    summary = {
        "planned_pairs": len(rows), "selected_pairs": selected_count,
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "complete": all(row["status"] in ("success", "cached") for row in rows),
    }
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=run_dir, delete=False) as file:
            temporary = Path(file.name)
            writer = csv.DictWriter(file, fieldnames=RESULT_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(run_dir / "results.csv")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    save_json(run_dir / "summary.json", summary)
    return summary


def run_conversion(args) -> int:
    pairs = load_pairs(args.pairs_csv)
    selected = pairs[:args.limit] if args.limit is not None else pairs
    print(f"配对总数：{len(pairs)}；本次选择：{len(selected)}", flush=True)
    if args.dry_run:
        for pair in selected:
            print(f"  {pair['pair_id']}：完整源录音 → {pair['target_singer']}")
        return 0
    for path in (args.checkpoint, args.config):
        if not path.is_file():
            raise FileNotFoundError(path)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用")

    run_dir = (args.run_dir or args.pairs_csv.parent / "conversion" / f"seed_{args.seed}").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(run_dir / ".matplotlib"))
    print("校验模型、配置和输入文件指纹……", flush=True)
    specification = build_specification(args, pairs)
    fingerprint = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()
    config_path = run_dir / "run_config.json"
    if config_path.exists():
        run_config = json.loads(config_path.read_text(encoding="utf-8"))
        if run_config["fingerprint"] != fingerprint:
            raise ValueError("模型、数据、代码或参数发生变化，请通过 --run-dir 使用新的实验目录")
    else:
        run_config = {"fingerprint": fingerprint, "specification": specification, "created_at": utc_now()}
        save_json(config_path, run_config)

    records = {}
    for pair in pairs:
        path = run_dir / "records" / f"{pair['pair_id']}.json"
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["fingerprint"] != fingerprint:
                raise ValueError(f"配对记录属于不同实验：{path}")
        else:
            record = {
                **pair, "fingerprint": fingerprint, "seed": args.seed,
                "status": "pending", "shift_semitones": None, "output_wav": "",
                "source_duration_s": sf.info(pair["source_wav"]).duration,
                "output_duration_s": None, "elapsed_s": None, "error": "", "attempt": 0,
            }
        if record["status"] in ("success", "cached"):
            output = Path(record["output_wav"])
            if not output.is_file() or sha256_file(output) != record.get("output_sha256"):
                record.update(status="invalid_output", error="已有输出缺失或内容发生变化，使用 --overwrite 重跑")
        records[pair["pair_id"]] = record
    save_progress(run_dir, records, len(selected))

    needed = [pair for pair in selected if args.overwrite or records[pair["pair_id"]]["status"] not in ("success", "cached", "invalid_output")]
    if needed:
        print(f"加载模型；日志：{run_dir / 'logs' / 'model_load.log'}", flush=True)
        with capture_log(run_dir / "logs" / "model_load.log"):
            try:
                bundle, convert = load_backend(inference_arguments(args, needed[0], run_dir), device)
            except Exception:
                traceback.print_exc()
                raise
        revisions = auxiliary_revisions()
        if "auxiliary_revisions" in run_config and run_config["auxiliary_revisions"] != revisions:
            raise ValueError("辅助模型缓存版本发生变化，请使用新的实验目录")
        run_config["auxiliary_revisions"] = revisions
        run_config["gpu_name"] = torch.cuda.get_device_name(device) if device.type == "cuda" else None
        save_json(config_path, run_config)

    for number, pair in enumerate(selected, start=1):
        record = records[pair["pair_id"]]
        record_path = run_dir / "records" / f"{pair['pair_id']}.json"
        if record["status"] in ("success", "cached") and not args.overwrite:
            record["status"] = "cached"
            save_json(record_path, record)
            print(f"[{number}/{len(selected)}] cached: {pair['pair_id']}", flush=True)
            continue
        if record["status"] == "invalid_output" and not args.overwrite:
            print(f"[{number}/{len(selected)}] invalid_output: {pair['pair_id']}", flush=True)
            continue

        record.update(
            status="running", stage="preprocessing", shift_semitones=None,
            output_wav="", output_duration_s=None, elapsed_s=None, error="",
            attempt=record.get("attempt", 0) + 1, started_at=utc_now(),
        )
        record.pop("output_sha256", None)
        record.pop("shift_selected_at", None)
        record.pop("finished_at", None)
        save_json(record_path, record)

        def record_shift(shift):
            if shift not in (-12, 0, 12):
                raise ValueError(f"实际移调量不是预期的整八度：{shift}")
            if record["shift_semitones"] is not None and record["shift_semitones"] != shift:
                raise ValueError("同一个配对内出现多个不同的全局移调量")
            record.update(shift_semitones=int(shift), stage="shift_selected", shift_selected_at=utc_now())
            # 回调由原推理函数在生成前触发，不根据输出估计或修正 k。
            save_json(record_path, record)

        started = time.monotonic()
        with capture_log(run_dir / "logs" / f"{pair['pair_id']}.log"):
            try:
                random.seed(args.seed)
                np.random.seed(args.seed)
                torch.manual_seed(args.seed)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(args.seed)
                    torch.backends.cudnn.benchmark = False
                with project_directory():
                    output = Path(convert(
                        inference_arguments(args, pair, run_dir), bundle, device=device,
                        pitch_shift_callback=record_shift,
                    )).resolve()
                if record["shift_semitones"] is None:
                    raise RuntimeError("未记录实际移调量，不能将该输出用于评分")
                info = sf.info(str(output))
                if info.frames <= 0 or info.samplerate != 44100 or info.channels != 1:
                    raise ValueError(f"转换输出格式不符合预期：{output}")
                record.update(
                    status="success", stage="finished", output_wav=str(output),
                    output_duration_s=info.duration, output_sha256=sha256_file(output),
                )
            except KeyboardInterrupt:
                record.update(status="interrupted", error="用户中断")
                raise
            except Exception as exc:
                record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                traceback.print_exc()
            finally:
                record.update(elapsed_s=time.monotonic() - started, finished_at=utc_now())
                save_json(record_path, record)
                save_progress(run_dir, records, len(selected))
        print(f"[{number}/{len(selected)}] {record['status']}: {pair['pair_id']}；k={record['shift_semitones']}", flush=True)
    summary = save_progress(run_dir, records, len(selected))
    print(f"\n状态汇总：{summary['status_counts']}\n实验目录：{run_dir}", flush=True)
    return 1 if any(records[pair["pair_id"]]["status"] not in ("success", "cached") for pair in selected) else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="按清单转换完整歌声，保留自动移调并记录实际 k")
    parser.add_argument("--pairs-csv", type=Path, default=DEFAULT_PAIRS_CSV)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--cfg-rate", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--fp32", action="store_true", help="关闭默认的 FP16 推理")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="只检查和列出配对，不加载模型")
    parser.add_argument("--overwrite", action="store_true", help="重跑选中配对；模型或参数变化仍需新目录")
    args = parser.parse_args(argv)
    for field in ("pairs_csv", "checkpoint", "config"):
        setattr(args, field, getattr(args, field).expanduser().resolve())
    if args.run_dir is not None:
        args.run_dir = args.run_dir.expanduser().resolve()
    if args.steps <= 0 or not np.isfinite(args.cfg_rate) or args.cfg_rate < 0:
        parser.error("steps 必须大于零，cfg-rate 必须是非负有限数值")
    if not 0 <= args.seed < 2 ** 32:
        parser.error("seed 必须在 [0, 2**32) 范围内")
    if args.limit is not None and args.limit <= 0:
        parser.error("limit 必须大于零")
    try:
        return run_conversion(args)
    except KeyboardInterrupt:
        print("\n已中断，已保存完成的结果和配对状态。", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
        parser.exit(status=1, message=f"错误：{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
