"""Generate a local frame-by-frame F0 and listening report for YingMusic-SVC."""

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parent
SAMPLE_RATE = 16000
HOP = 160
FRAME_SECONDS = HOP / SAMPLE_RATE
TRACKER_DIFFERENCE_CENTS = 50
KINDS = {
    "octave": "八度错误",
    "high": "高音",
    "glide": "滑音",
    "vibrato": "颤音",
    "breath": "吸气",
    "other": "自定义",
}


@dataclass(frozen=True)
class Region:
    kind: str
    start: float
    end: float

    def mask(self, times):
        return (times >= self.start) & (times < self.end)


CASES = {
    "octave": (
        "vocadito/Audio/vocadito_33.wav",
        "vocadito/Annotations/F0/vocadito_33_f0.csv",
        Region("octave", 8.47, 8.51),
    ),
    "high": (
        "vocadito/Audio/vocadito_7.wav",
        "vocadito/Annotations/F0/vocadito_7_f0.csv",
        Region("high", 3.00, 3.45),
    ),
    "glide": (
        "GTSinger/Chinese/ZH-Tenor-1/Glissando/不染/Glissando_Group/0000.wav",
        None,
        Region("glide", 0.10, 0.55),
    ),
    "breath": (
        "GTSinger/Chinese/ZH-Alto-1/Breathy/不再见/Breathy_Group/0000.wav",
        None,
        Region("breath", 3.84, 4.37),
    ),
}


def parse_region(value):
    try:
        kind, start, end = value.split(":")
        start, end = float(start), float(end)
    except ValueError as error:
        raise argparse.ArgumentTypeError("区间格式为 类型:起点秒:终点秒") from error
    if kind not in KINDS or not math.isfinite(end) or not 0 <= start < end:
        raise argparse.ArgumentTypeError("区间类型无效，或起点和终点无效")
    return Region(kind, start, end)


def parse_comparison(value):
    name, separator, filename = value.partition("=")
    if not separator or not name.strip() or not filename.strip():
        raise argparse.ArgumentTypeError("比较文件格式为 显示名称=音频路径")
    return name.strip(), Path(filename)


def read_reference(path):
    if path is None:
        return None
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        first = next(reader, [])
        rows = list(reader) if [v.strip().lower() for v in first] == ["time", "f0"] else [first, *reader]
    try:
        data = np.asarray([[float(time), float(f0)] for time, f0 in rows], dtype=float)
    except ValueError as error:
        raise ValueError(f"{path} 应为两列 CSV，每行是 秒,Hz") from error
    if (
        not data.size
        or not np.all(np.isfinite(data))
        or np.any(data < 0)
        or np.any(np.diff(data[:, 0]) <= 0)
    ):
        raise ValueError(f"{path} 的时间必须严格递增，时间和音高必须为非负有限数值")
    return data.T


def align_reference(reference, times):
    ref_times, ref_f0 = reference
    right = np.searchsorted(ref_times, times).clip(0, len(ref_times) - 1)
    left = np.maximum(right - 1, 0)
    nearest = np.where(abs(times - ref_times[left]) <= abs(times - ref_times[right]), left, right)
    inside = (times >= ref_times[0]) & (times <= ref_times[-1])
    return np.where(inside, ref_f0[nearest], np.nan)


def cents_error(reference, pitch):
    error = np.full(reference.shape, np.nan)
    voiced = (reference > 0) & (pitch > 0)
    error[voiced] = 1200 * np.log2(pitch[voiced] / reference[voiced])
    return error


def summarize(reference, pitch, frames):
    comparable = frames & np.isfinite(reference) & np.isfinite(pitch)
    reference, pitch = reference[comparable], pitch[comparable]
    error = cents_error(reference, pitch)
    error = error[np.isfinite(error)]
    ref_voiced = reference > 0
    voiced = pitch > 0
    missed = int(np.count_nonzero(ref_voiced & ~voiced))
    false_voiced = int(np.count_nonzero(~ref_voiced & voiced))
    ref_voiced_count = int(np.count_nonzero(ref_voiced))
    return {
        "pairs": int(error.size),
        "rmse": round(float(np.sqrt(np.mean(error ** 2))), 1) if error.size else None,
        "octaves": int(np.count_nonzero(np.abs(np.abs(error) - 1200) <= 70)),
        "uv": round(100 * (missed + false_voiced) / len(reference), 1) if len(reference) else None,
        "ref_voiced": ref_voiced_count,
        "ref_unvoiced": len(reference) - ref_voiced_count,
        "missed_voiced": missed,
        "false_voiced": false_voiced,
    }


def estimate_pyin(samples, regions):
    """Estimate marked frames on the same 10 ms grid, with surrounding context."""
    from modules.high_f0_repair import estimate_local_pyin

    frame_count = len(samples) // HOP + 1
    times = np.arange(frame_count) * FRAME_SECONDS
    selected = np.logical_or.reduce([region.mask(times) for region in regions])
    bounds = np.flatnonzero(np.diff(np.r_[False, selected, False]))
    pitch = np.full(frame_count, np.nan)
    for start, stop in bounds.reshape(-1, 2):
        for first in range(start, stop, 500):
            last = min(first + 500, stop)
            pitch[first:last] = estimate_local_pyin(samples, first, last)
    return pitch


def tracker_agreement(rmvpe, pyin, frames):
    comparable = frames & np.isfinite(rmvpe) & np.isfinite(pyin)
    rmvpe, pyin = rmvpe[comparable], pyin[comparable]
    error = cents_error(rmvpe, pyin)
    return {
        "compared": int(len(rmvpe)),
        "voicing_difference": int(np.count_nonzero((rmvpe > 0) != (pyin > 0))),
        "pitch_difference": int(np.count_nonzero(np.abs(error) > TRACKER_DIFFERENCE_CENTS)),
    }


def estimate_harmonic(samples, rmvpe, pyin):
    from modules.harmonic_pitch import harmonic_pitch

    size = min(len(rmvpe), len(pyin))
    rmvpe, pyin = rmvpe[:size], pyin[:size]
    reliable = (rmvpe > 0) & (pyin > 0) & (np.abs(cents_error(rmvpe, pyin)) <= 100)
    anchors = np.zeros(size)
    anchors[reliable] = np.sqrt(rmvpe[reliable] * pyin[reliable])
    pitch = np.full(size, np.nan)
    bounds = np.flatnonzero(np.diff(np.r_[False, reliable, False]))
    for start, end in bounds.reshape(-1, 2):
        candidate = harmonic_pitch(samples, anchors, start, end)
        pitch[start:end] = np.where(candidate > 0, candidate, np.nan)
    return pitch


def breath_level(samples, region):
    start = round(region.start * SAMPLE_RATE)
    stop = round(region.end * SAMPLE_RATE)
    if stop > len(samples) or stop <= start:
        return None
    rms = np.sqrt(np.mean(samples[start:stop].astype(float) ** 2))
    return round(float(20 * np.log10(max(rms, 1e-10))), 1)


def level_curve(samples, frames):
    """20 ms RMS centered on each 10 ms pitch frame."""
    padded = np.pad(samples.astype(float), (HOP, HOP))
    energy = np.concatenate(([0.0], np.cumsum(padded ** 2)))
    start = np.arange(frames) * HOP
    mean_square = (energy[start + 2 * HOP] - energy[start]) / (2 * HOP)
    return np.round(10 * np.log10(np.maximum(mean_square, 1e-10)), 1).tolist()


def run_conversion(options, source, target, directory, regions, reference, device):
    import torch
    from my_inference import load_models_api, run_inference

    args = SimpleNamespace(
        source=str(source), target=str(target), checkpoint=str(options.checkpoint),
        config=str(options.config), output=str(directory), expname="baseline",
        fp16=device.type == "cuda", f0_condition=True, semi_tone_shift=options.semi_tone_shift,
        diffusion_steps=options.steps, length_adjust=1.0, inference_cfg_rate=0.7,
    )
    bundle = load_models_api(args, device=device)
    curves = {}
    register_repairs = []

    def capture_source(pitch):
        curves["source"] = pitch.copy()
        return pitch

    def reuse_source(_pitch):
        return curves["source"]

    def correct(_pitch):
        pitch = curves["source"]
        times = np.arange(len(pitch)) * FRAME_SECONDS
        annotated = align_reference(reference, times)
        if options.oracle_voiced:
            selected = np.isfinite(annotated) & (annotated > 0)
        else:
            selected = np.logical_or.reduce(
                [region.mask(times) for region in regions if region.kind == "octave"]
            ) & np.isfinite(annotated)
        if not np.any(selected):
            raise ValueError("指定范围内没有可用的人工音高标注")
        return np.where(selected, annotated, pitch).astype(pitch.dtype)

    def convert(transform, condition_key=None):
        random.seed(options.seed)
        np.random.seed(options.seed)
        torch.manual_seed(options.seed)

        def capture_condition(pitch):
            curves[condition_key] = pitch

        return Path(run_inference(
            args, bundle, device=device, source_f0_transform=transform,
            source_f0_observer=capture_condition if condition_key is not None else None,
            register_repair_observer=register_repairs.extend if condition_key == "high_repair" else None,
        ))

    outputs = [("基线转换", convert(capture_source))]
    if options.repair_high:
        args.expname = "high-repair"
        args.repair_high = True
        outputs.append(("高音自动修复后转换", convert(reuse_source, "high_repair")))
        args.repair_high = False
    if options.oracle or options.oracle_voiced:
        args.expname = "oracle"
        label = "全段有声标注转换" if options.oracle_voiced else "局部标注修正后转换"
        outputs.append((label, convert(correct, "oracle")))
    return outputs, curves, bundle[2], register_repairs


def write_report(directory, source, outputs, curves, reference, regions, extract, mode, *,
                 independent_f0=False, harmonic_f0=False, register_repairs=(), semi_tone_shift=0):
    import librosa
    import soundfile as sf

    series = []
    waveforms = {}
    for index, (label, path) in enumerate([("原唱 RMVPE", source), *outputs]):
        key = "source" if index == 0 else f"output_{index}"
        wave, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
        if not wave.size:
            raise ValueError(f"音频为空：{path}")
        preview = f"audio-{index}.wav"
        sf.write(directory / preview, wave, SAMPLE_RATE)
        waveforms[key] = wave
        if key not in curves:
            curves[key] = np.asarray(extract(wave, thred=0.03), dtype=float)
        rmvpe_label = f"{label} RMVPE" if independent_f0 and index else label
        series.append({"id": key, "label": rmvpe_label, "audio": preview})
        if independent_f0:
            pyin_key = f"{key}_pyin"
            curves[pyin_key] = estimate_pyin(wave, regions)
            pyin_label = "原唱 pYIN" if index == 0 else f"{label} pYIN"
            series.append({"id": pyin_key, "label": pyin_label, "paired_with": key})
            if harmonic_f0:
                harmonic_key = f"{key}_harmonic"
                curves[harmonic_key] = estimate_harmonic(wave, curves[key], curves[pyin_key])
                harmonic_label = "原唱谐波相位 F0" if index == 0 else f"{label} 谐波相位 F0"
                series.append({"id": harmonic_key, "label": harmonic_label})
    frame_count = max(map(len, curves.values()))
    times = np.arange(frame_count) * FRAME_SECONDS
    for key, curve in curves.items():
        curves[key] = np.pad(curve.astype(float), (0, frame_count - len(curve)), constant_values=np.nan)
    if "high_repair" in curves:
        series.append({"id": "high_repair", "label": "高音自动修复后送入模型的 F0"})
    if "oracle" in curves:
        series.append({"id": "oracle", "label": "修正后送入模型的 F0"})
    reference_key = "source"
    if reference is not None:
        reference_key = "reference"
        curves[reference_key] = align_reference(reference, times)
        series.insert(0, {"id": reference_key, "label": "原唱人工标注"})
    shift_factor = 2 ** (semi_tone_shift / 12)
    if semi_tone_shift:
        curves["shifted_reference"] = curves[reference_key] * shift_factor
        reference_key = "shifted_reference"
        series.insert(0, {"id": reference_key, "label": f"移调后参照（{semi_tone_shift:+d} 半音）"})

    def write_rows(writer):
        keys = [track["id"] for track in series]
        errors = {key: cents_error(curves[reference_key], curves[key]) for key in keys if key != reference_key}
        writer.writerow(["time_seconds", *[f"{key}_hz" for key in keys], *[f"{key}_error_cents" for key in errors]])
        for i, time in enumerate(times):
            values = [curves[key][i] for key in keys] + [error[i] for error in errors.values()]
            writer.writerow([f"{time:.2f}", *[f"{value:.2f}" if np.isfinite(value) else "" for value in values]])

    with (directory / "frames.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        write_rows(csv.writer(stream))

    duration = max(len(wave) / SAMPLE_RATE for wave in waveforms.values())
    from modules.pitch_gesture_metrics import gesture_metrics

    views = []
    for region in [Region("other", 0.0, duration), *regions]:
        is_full = not views
        mask = np.ones(len(times), dtype=bool) if is_full else region.mask(times)
        comparisons = [
            {"id": track["id"], **summarize(curves[reference_key], curves[track["id"]], mask)}
            for track in series if track["id"] != reference_key
        ]
        levels = (
            {key: breath_level(wave, region) for key, wave in waveforms.items()}
            if region.kind == "breath" else {}
        )
        agreements = [
            {"id": track["id"], **tracker_agreement(curves[track["paired_with"]], curves[track["id"]], mask)}
            for track in series if "paired_with" in track
        ]
        gestures = []
        if region.kind in {"glide", "vibrato"}:
            for key in waveforms:
                if key == "source":
                    continue
                tracks = [
                    ("RMVPE", reference_key, key),
                    ("pYIN", "source_pyin" if reference is None else reference_key, f"{key}_pyin"),
                ]
                for tracker, ref_key, out_key in tracks:
                    if out_key not in curves:
                        continue
                    factor = shift_factor if ref_key == "source_pyin" else 1
                    metrics = gesture_metrics(curves[ref_key][mask] * factor, curves[out_key][mask], times[mask], region.kind)
                    if metrics:
                        gestures.append({"id": key, "tracker": tracker, **metrics})
        views.append({
            "label": "整段" if is_full else f"{KINDS[region.kind]} {region.start:.2f}–{region.end:.2f} 秒",
            "start": region.start, "end": region.end, "metrics": comparisons, "levels": levels,
            "agreements": agreements, "gestures": gestures,
        })

    for track in series:
        track["pitch"] = [
            round(float(value), 2) if np.isfinite(value) else None for value in curves[track["id"]]
        ]
        if track["id"] in waveforms:
            wave = waveforms[track["id"]]
            track["level"] = level_curve(wave, len(wave) // HOP + 1)
    data = {
        "source": source.name, "mode": mode, "step": FRAME_SECONDS,
        "reference": reference_key, "series": series, "views": views,
        "tracker_difference_cents": TRACKER_DIFFERENCE_CENTS,
    }
    if "high_repair" in curves:
        raw, repaired = curves["source"] * shift_factor, curves["high_repair"]
        changed = np.isfinite(raw) & np.isfinite(repaired) & ~np.isclose(raw, repaired, rtol=1e-6)
        bounds = np.flatnonzero(np.diff(np.r_[False, changed, False]))
        data["repair_intervals"] = [
            [round(start * FRAME_SECONDS, 2), round((stop - 1) * FRAME_SECONDS, 2), int(stop - start)]
            for start, stop in bounds.reshape(-1, 2)
        ]
        data["register_intervals"] = [
            [round(start * FRAME_SECONDS, 2), round((stop - 1) * FRAME_SECONDS, 2), int(stop - start)]
            for start, stop in register_repairs
        ]
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    template = (ROOT / "pitch_report.html").read_text(encoding="utf-8")
    (directory / "report.html").write_text(template.replace("<!--REPORT_DATA-->", payload), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="逐帧比较歌声转换前后的音高，生成中文 HTML 和 CSV。")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--case", choices=CASES, help="使用 AutoDL 数据集内的已标注案例")
    source_group.add_argument("--source", type=Path, help="自己的源歌声音频")
    parser.add_argument("--target", type=Path, default=ROOT / "prompts/tp.wav", help="目标音色参考")
    parser.add_argument("--compare", action="append", type=parse_comparison, default=[],
                        help="比较已有文件，可重复。例：--compare '基线=/path/base.wav'")
    parser.add_argument("--reference-f0", type=Path, help="原唱逐帧人工标注，两列为秒和 Hz")
    parser.add_argument("--region", action="append", type=parse_region, default=[],
                        help="标记区间，可重复。例：--region breath:3.84:4.37")
    oracle_mode = parser.add_mutually_exclusive_group()
    oracle_mode.add_argument("--oracle", action="store_true", help="再跑一次，用人工标注替换 octave 区间的输入")
    oracle_mode.add_argument("--oracle-voiced", action="store_true", help="再跑一次，替换整段所有有正值人工标注的输入帧")
    parser.add_argument("--repair-high", action="store_true", help="在报告中加入高音自动修复版")
    parser.add_argument("--independent-f0", action="store_true",
                        help="用 pYIN 核对标记区间（high 示例自动开启）")
    parser.add_argument("--harmonic-f0", action="store_true", help="在标记区间增加谐波相位 F0 和 pYIN 复核曲线")
    parser.add_argument("--datasets", type=Path, default=Path("/root/autodl-tmp/datasets"))
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/YingMusic-SVC/YingMusic-SVC-full.pt")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/YingMusic-SVC.yml")
    parser.add_argument("--device", default="auto", help="默认优先 CUDA，无 CUDA 时使用 CPU；也可明确指定 cpu 或 cuda:0")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--semi-tone-shift", type=int, default=0, choices=range(-24, 25), metavar="N",
                        help="固定移调半音数，默认 0。报告以移调后的 F0 为参照")
    parser.add_argument("--seed", type=int, default=41, help="转换随机种子，默认 41")
    parser.add_argument("--out", type=Path, help="一个尚不存在的输出目录")
    options = parser.parse_args()

    source = options.source
    annotation = options.reference_f0
    regions = options.region.copy()
    if options.case:
        relative_audio, relative_f0, region = CASES[options.case]
        source = options.datasets / relative_audio
        if annotation is None and relative_f0:
            annotation = options.datasets / relative_f0
        regions.insert(0, region)
    if options.steps < 1:
        parser.error("--steps 必须为正整数")
    if not 0 <= options.seed < 2**32:
        parser.error("--seed 必须在 0 到 4294967295 之间")
    independent_f0 = options.independent_f0 or options.harmonic_f0 or options.case == "high"
    if independent_f0 and not regions:
        parser.error("--independent-f0 需要至少一个 --region，或使用带区间的 --case")
    if options.repair_high and options.compare:
        parser.error("--repair-high 用于生成新的转换结果，不能与 --compare 同时使用")
    if options.oracle and (options.compare or not annotation or not any(r.kind == "octave" for r in regions)):
        parser.error("--oracle 需要人工 F0 和 octave 区间，且不能与 --compare 同时使用")
    if options.oracle_voiced and (options.compare or not annotation):
        parser.error("--oracle-voiced 需要人工 F0，且不能与 --compare 同时使用")

    paths = [source, *[path for _, path in options.compare]]
    if annotation:
        paths.append(annotation)
    if not options.compare:
        paths.extend([options.target, options.checkpoint, options.config])
    for path in paths:
        if not path.is_file():
            parser.error(f"找不到文件：{path}")
    try:
        reference = read_reference(annotation)
    except ValueError as error:
        parser.error(str(error))
    import librosa

    source_duration = librosa.get_duration(path=source)
    if source_duration < FRAME_SECONDS:
        parser.error("源音频长度必须至少为 0.01 秒")
    for region in regions:
        if region.end > source_duration or region.end - region.start < FRAME_SECONDS - 1e-9:
            parser.error(f"区间需在源音频内且至少为 0.01 秒：{region.start:g}–{region.end:g}")
    directory = options.out or ROOT / "outputs" / f"pitch-{options.case or 'custom'}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    if directory.exists():
        parser.error(f"输出目录已存在，请换一个：{directory}")

    import torch
    from demo.runtime import resolve_device
    device = resolve_device(options.device)
    directory = directory.resolve()
    directory.mkdir(parents=True)
    register_repairs = []
    if options.compare:
        from hf_utils import load_custom_model_from_hf
        from modules.rmvpe import RMVPE

        weights = load_custom_model_from_hf("lj1995/VoiceConversionWebUI", "rmvpe.pt")
        extract = RMVPE(weights, is_half=False, device=device).infer_from_audio
        outputs, curves = options.compare, {}
        mode = "已有音频，按文件起点对齐"
    else:
        outputs, curves, extract, register_repairs = run_conversion(
            options, source, options.target, directory, regions, reference, device
        )
        mode = f"同一目标音色 · 固定移调 {options.semi_tone_shift:+d} 半音 · 按文件起点对齐"
    write_report(directory, source, outputs, curves, reference, regions, extract, mode,
                 independent_f0=independent_f0, harmonic_f0=options.harmonic_f0, register_repairs=register_repairs,
                 semi_tone_shift=options.semi_tone_shift)
    print(f"打开报告：{directory / 'report.html'}")
    print(f"逐帧数据：{directory / 'frames.csv'}")


if __name__ == "__main__":
    main()
