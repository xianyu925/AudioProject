"""Five-level semitone control, with energy edits disabled and fixed noise."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import time

from pitch_utils import (ROOT, HERE, CONFIG, CHECKPOINT, SELECTION, DEFAULT_RUN,
    sha256, save_json, seed_all, shift_f0, pitch_metrics, read_excerpt,
    load_bundle, extract, pitch, speaker_embedding, energy_db)
import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F


def group_summary(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[record["user_semitones"]].append(record)
    result = []
    fields = ["acc50", "mae_cent", "median_bias_cent", "voiced_coverage", "voicing_false_alarm",
              "relative_acc50", "relative_mae_cent", "achieved_semitones",
              "speaker_cosine_to_baseline", "energy_change_db", "duration_delta_s"]
    for semitone, rows in sorted(grouped.items()):
        entry = {"user_semitones": semitone, "pairs": len(rows)}
        for field in fields:
            singers = defaultdict(list)
            for row in rows:
                if row.get(field) is not None:
                    singers[row["source_singer"]].append(row[field])
            means = np.array([np.mean(values) for values in singers.values()])
            entry[field] = float(np.mean(means)) if len(means) else None
        result.append(entry)
    return result


def prepare(args):
    rows = [row for row in json.loads(SELECTION.read_text()) if row["dataset"] == "NUS-48E-transfer"]
    if len(rows) != 20 or len({row["singer"] for row in rows}) != 10:
        raise ValueError("Expected the fixed 20-pair NUS selection")
    files = {row[field] for row in rows for field in ("source_path", "reference_path")}
    model_files = [ROOT / name for name in ("my_inference.py", "mm4.py", "hf_utils.py",
                   "modules/length_regulator.py", "modules/flow_matching.py", "modules/diffusion_transformer.py")]
    spec = {"version": 1, "selection_sha256": sha256(SELECTION), "shifts": args.shifts,
            "base_mode": args.base_mode, "seed": args.seed, "steps": args.steps, "cfg": args.cfg,
            "checkpoint_sha256": sha256(CHECKPOINT), "config_sha256": sha256(CONFIG),
            "source_seconds": 8, "reference_seconds": 4, "sample_rate": 44100,
            "energy_adapter": "disabled", "precision": "float32 features, BF16 flow inference",
            "input_sha256": {str(Path(p).relative_to(ROOT)): sha256(p) for p in sorted(files)},
            "model_code_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in model_files},
            "experiment_code_sha256": {p.name: sha256(p) for p in (HERE / "pitch_utils.py", Path(__file__))}}
    args.run.mkdir(parents=True, exist_ok=True)
    if (args.run / "spec.json").exists():
        if json.loads((args.run / "spec.json").read_text()) != spec:
            raise ValueError("Experiment fingerprint changed; use a new --run directory")
    else:
        save_json(args.run / "spec.json", spec)
        save_json(args.run / "pairs.json", rows)
        for p in HERE.glob("*.py"):
            dest = args.run / "code" / p.name
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(p.read_bytes())
    return rows, spec


@torch.no_grad()
def condition(feat, f0, style, bundle):
    length = torch.tensor([feat["mel"].shape[-1]], device=style.device)
    cond, _, _, _, _, residual = bundle[0].length_regulator(
        feat["semantic"], ylens=length, f0=f0, style=style, return_style_residual=True)
    return cond, residual


@torch.no_grad()
def generate(src, ref, total_shift, bundle, device, args, seed, prompt_cond):
    f0 = shift_f0(src["f0"], total_shift)
    cond, residual = condition(src, f0, ref["style"], bundle)
    prompt, prompt_residual = prompt_cond
    mu = torch.cat([prompt, cond], dim=1)
    style_r = torch.cat([prompt_residual, residual], dim=1)
    seed_all(seed)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        mel = bundle[0].cfm.inference(mu, torch.tensor([mu.shape[1]], device=device),
              ref["mel"], ref["style"], None, args.steps, inference_cfg_rate=args.cfg, style_r=style_r)
    wave = bundle[3](mel[:, :, ref["mel"].shape[-1]:].float()).flatten()
    if not torch.isfinite(wave).all():
        raise FloatingPointError("Generated non-finite waveform")
    voiced = f0[f0 > 1]
    outside = ((voiced < 50) | (voiced > 1100)).float().mean().item() if len(voiced) else 0.0
    return wave, outside


def name_shift(shift):
    return f"shift_{'m' if shift < 0 else 'p'}{abs(shift):02d}"


def run_pair(pair, bundle, device, args, feature_cache):
    key_src = (pair["source_path"], pair["source_start_s"], 8)
    key_ref = (pair["reference_path"], pair["reference_start_s"], 4)
    for key in (key_src, key_ref):
        if key not in feature_cache:
            feature_cache[key] = extract(read_excerpt(*key), bundle, device)
    src, ref = feature_cache[key_src], feature_cache[key_ref]
    from mm4 import preprocess_voice_conversion
    if args.base_mode == "auto":
        fs, fr = src["f0"], ref["f0"]
        _, auto_shift = preprocess_voice_conversion(fr[fr > 1], fs[fs > 1], fs.clone(),
                              enable_adaptive=True, max_shift_semitones=24, forch_pitch_shift=None)
        auto_shift = float(auto_shift)
        if auto_shift != pair["shift"]:
            raise ValueError(f"Auto shift differs from frozen selection for {pair['id']}")
    else:
        auto_shift = 0.0
    prompt = condition(ref, ref["f0"], ref["style"], bundle)
    seed = args.seed + int(hashlib.sha256(pair["id"].encode()).hexdigest()[:7], 16)
    directory = args.run / "audio" / pair["id"]
    directory.mkdir(parents=True, exist_ok=True)
    sf.write(directory / "source.wav", src["wave"][0].cpu().numpy(), 44100, subtype="FLOAT")
    sf.write(directory / "reference.wav", ref["wave"][0].cpu().numpy(), 44100, subtype="FLOAT")
    baseline, base_outside = generate(src, ref, auto_shift, bundle, device, args, seed, prompt)
    base_f0 = pitch(baseline, bundle)
    base_embedding = speaker_embedding(baseline, bundle)
    base_energy = energy_db(baseline)
    source_f0 = src["f0"][0].cpu().numpy()
    records, contours = [], {}
    for shift in args.shifts:
        wave, outside = (baseline, base_outside) if shift == 0 else generate(src, ref, auto_shift+shift, bundle, device, args, seed, prompt)
        observed = base_f0 if shift == 0 else pitch(wave, bundle)
        emb = base_embedding if shift == 0 else speaker_embedding(wave, bundle)
        expected = shift_f0(torch.from_numpy(source_f0), auto_shift+shift).numpy()
        absolute = pitch_metrics(expected, observed)
        relative_target = shift_f0(torch.from_numpy(base_f0), shift).numpy()
        relative = pitch_metrics(relative_target, observed)
        base_aligned = pitch_metrics(base_f0, observed)
        bias = base_aligned["median_bias_cent"]
        generated_energy = energy_db(wave)
        n = min(len(generated_energy), len(base_energy))
        active = base_energy[:n] > base_energy.max()-40
        record = {"pair_id": pair["id"], "source_singer": pair["singer"],
             "target_singer": pair["target_singer"], "auto_semitones": auto_shift,
             "user_semitones": shift, "total_semitones": auto_shift+shift,
             "achieved_semitones": bias/100 if bias is not None else None,
             **absolute, "relative_acc50": relative["acc50"], "relative_mae_cent": relative["mae_cent"],
             "speaker_cosine_to_baseline": F.cosine_similarity(base_embedding, emb).item(),
             "energy_change_db": (generated_energy[:n][active]-base_energy[:n][active]).mean().item(),
             "duration_s": len(wave)/44100, "duration_delta_s": (len(wave)-len(baseline))/44100,
             "f0_outside_embedding_range": outside, "peak_abs": wave.abs().max().item(),
             "waveform_sha256": None, "seed": seed}
        filename = directory / (name_shift(shift)+".wav")
        sf.write(filename, wave.cpu().numpy(), 44100, subtype="FLOAT")
        record["waveform_sha256"] = sha256(filename)
        records.append(record)
        contours[name_shift(shift)] = {"expected_f0": expected, "observed_f0": observed}
        achieved_text = f"{record['achieved_semitones']:.3f}" if record['achieved_semitones'] is not None else "NA"
        mae_text = f"{absolute['mae_cent']:.2f}" if absolute['mae_cent'] is not None else "NA"
        print(f"{pair['id']} user={shift:+d}, total={auto_shift+shift:+.0f}: "
              f"achieved={achieved_text}, MAE={mae_text} cent", flush=True)
    np.savez_compressed(args.run / "contours" / (pair["id"]+".npz"), source_f0=source_f0, baseline_f0=base_f0,
                        **{f"{key}_{field}": values for key, val in contours.items() for field, values in val.items()})
    save_json(args.run / "records" / (pair["id"]+".json"), {"records": records})
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT_RUN)
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--shifts", type=int, nargs="+", default=[-2, -1, 0, 1, 2])
    p.add_argument("--base-mode", choices=("auto", "source"), default="auto")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--cfg", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--limit", type=int)
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    args.shifts = sorted(set([0]+args.shifts))
    if max(map(abs, args.shifts)) > 12 or args.steps < 1:
        p.error("Use integer shifts within [-12,+12] and positive generation steps")
    torch.set_num_threads(4)
    pairs, spec = prepare(args)
    print(f"Prepared {len(pairs)} pairs × {len(args.shifts)} shifts = {len(pairs)*len(args.shifts)} outputs", flush=True)
    if args.prepare_only:
        return
    seed_all(args.seed)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA device required for the actual generation experiment")
    selected = pairs[:args.limit] if args.limit else pairs
    pending = [pair for pair in selected if not (args.run / "records" / (pair["id"]+".json")).exists()]
    for name in ("records", "contours"):
        (args.run / name).mkdir(exist_ok=True)
    started = time.monotonic()
    if pending:
        bundle = load_bundle(device)
        cache = {}
        for index, pair in enumerate(pending):
            print(f"[{index+1}/{len(pending)}] {pair['id']}", flush=True)
            run_pair(pair, bundle, device, args, cache)
    records = []
    for pair in pairs:
        path = args.run / "records" / (pair["id"]+".json")
        if path.exists():
            values = json.loads(path.read_text())["records"]
            for row in values:
                wav = args.run / "audio" / row["pair_id"] / (name_shift(row["user_semitones"])+".wav")
                if not wav.exists() or sha256(wav) != row["waveform_sha256"]:
                    raise ValueError(f"Cached waveform missing or changed: {wav}")
            records.extend(values)
    if records:
        with (args.run / "per_condition.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    save_json(args.run / "summary.json", {"complete_outputs": len(records),
              "planned_outputs": len(pairs)*len(args.shifts), "groups": group_summary(records),
              "elapsed_s_this_invocation": time.monotonic()-started})
    print(f"Results: {args.run}", flush=True)


if __name__ == "__main__":
    main()
