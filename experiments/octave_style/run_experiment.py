"""Fixed male identity, octave-up pitch and an F0-style-residual ablation.

This creates listening stimuli, not a falsetto detector or new training run.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/pitch_shift"))
from pitch_utils import (CHECKPOINT, CONFIG, sha256, save_json, read_excerpt, load_bundle,
                        extract, shift_f0, seed_all, pitch, pitch_metrics, speaker_embedding, energy_db)
import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

DEFAULT_RUN = HERE / "outputs/male_octave_v1"
CONDITIONS = {"baseline": (0, False), "up6": (6, False), "up12": (12, False),
              "up12_fixed_residual": (12, True)}
M4_PAPER = "https://proceedings.neurips.cc/paper_files/paper/2022/file/2de60892dd329683ec21877a4e7c3091-Paper-Datasets_and_Benchmarks.pdf"


@torch.no_grad()
def condition(feat, f0, style, bundle):
    length = torch.tensor([feat["mel"].shape[-1]], device=style.device)
    cond, _, _, _, _, residual = bundle[0].length_regulator(
        feat["semantic"], ylens=length, f0=f0, style=style, return_style_residual=True)
    return cond, residual


def select_cases():
    manifest = json.loads((ROOT / "experiments/energy_adapter/outputs/m4_energy_v1/manifest.json").read_text())
    meta = {r["item_name"]: r for r in json.loads((ROOT / "data/M4Singer/meta.json").read_text())}
    cases = []
    for singer in ("Bass-1", "Tenor-1", "Tenor-2"):
        rows = [r for r in manifest["rows"] if r["split"] == "test" and r["singer"] == singer]
        for r in rows:
            notes = [n for n in meta[r["item_name"]]["notes"] if n > 0]
            r["max_note"] = max(notes)
        # Predefined low/high note strata, independent of generated quality.
        rows.sort(key=lambda r: (r["max_note"], r["id"]))
        for label, src in (("lower", rows[0]), ("higher", rows[-1])):
            references = [r for r in rows if r["id"] != src["id"]]
            references.sort(key=lambda r: (r["song"] == src["song"], r["id"]))
            ref = references[0]
            source = ROOT / src["path"]
            reference = ROOT / ref["path"]
            cases.append({"case_id": f"{singer}_{label}", "singer": singer, "gender": "male",
                "gender_source": M4_PAPER, "stratum": label, "source_item": src["item_name"],
                "reference_item": ref["item_name"], "source": src["path"], "reference": ref["path"],
                "source_seconds": min(8, sf.info(source).duration),
                "reference_seconds": min(4, sf.info(reference).duration), "start_s": 0,
                "max_annotated_source_note": src["max_note"], "lyrics": meta[src["item_name"]]["txt"]})
    return cases


def prepare(args):
    cases = select_cases()
    inputs = sorted({r[k] for r in cases for k in ("source", "reference")})
    helpers = [ROOT / "experiments/pitch_shift/pitch_utils.py", ROOT / "experiments/pitch_shift/run_experiment.py"]
    core = [ROOT / p for p in ("my_inference.py", "mm4.py", "modules/length_regulator.py",
             "modules/flow_matching.py", "modules/diffusion_transformer.py")]
    spec = {"version": 1, "cases": cases, "conditions": CONDITIONS, "seed": args.seed,
        "steps": args.steps, "cfg": args.cfg, "baseline_shift": 0, "auto_shift": False,
        "same_singer_source_and_reference": True, "energy_adapter": False,
        "checkpoint_sha256": sha256(CHECKPOINT), "config_sha256": sha256(CONFIG),
        "input_sha256": {p: sha256(ROOT/p) for p in inputs},
        "code_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in core+helpers+[Path(__file__)]},
        "style_judgment": "pending human listening; not inferred from F0 or embedding similarity",
        "precision": "float32 features; bfloat16 CFM"}
    # JSON normalizes tuples to lists before resume comparison.
    spec = json.loads(json.dumps(spec, ensure_ascii=False))
    args.run.mkdir(parents=True, exist_ok=True)
    spec_path = args.run / "spec.json"
    if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
        raise ValueError("Experiment fingerprint changed; choose a new --run")
    if not spec_path.exists():
        save_json(spec_path, spec)
        for source in [Path(__file__)]+helpers:
            path = args.run / "code" / source.name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(source.read_bytes())
    return cases


@torch.no_grad()
def generate(src, ref, semitones, fixed_residual, base_residual, prompt, bundle, args, device, seed):
    cond, residual = condition(src, shift_f0(src["f0"], semitones), ref["style"], bundle)
    if fixed_residual:
        residual = base_residual
    mu = torch.cat([prompt[0], cond], dim=1)
    style_r = torch.cat([prompt[1], residual], dim=1)
    seed_all(seed)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        mel = bundle[0].cfm.inference(mu, torch.tensor([mu.shape[1]], device=device), ref["mel"],
              ref["style"], None, args.steps, inference_cfg_rate=args.cfg, style_r=style_r)
    wave = bundle[3](mel[:, :, ref["mel"].shape[-1]:].float()).flatten()
    if not torch.isfinite(wave).all() or not wave.abs().max() > 0:
        raise FloatingPointError("Invalid generated audio")
    return wave


def run_case(case, bundle, device, args):
    src = extract(read_excerpt(ROOT/case["source"], 0, case["source_seconds"]), bundle, device)
    ref = extract(read_excerpt(ROOT/case["reference"], 0, case["reference_seconds"]), bundle, device)
    assert case["source"] != case["reference"]
    _, base_residual = condition(src, src["f0"], ref["style"], bundle)
    prompt = condition(ref, ref["f0"], ref["style"], bundle)
    seed = args.seed + int(hashlib.sha256(case["case_id"].encode()).hexdigest()[:7], 16)
    directory = args.run / "audio" / case["case_id"]
    directory.mkdir(parents=True, exist_ok=True)
    for name, feat in (("source", src), ("reference", ref)):
        sf.write(directory/(name+".wav"), feat["wave"][0].cpu().numpy(), 44100, subtype="FLOAT")
    waves, f0s, embeddings = {}, {}, {}
    for name, (semitones, fixed) in CONDITIONS.items():
        wave = generate(src, ref, semitones, fixed, base_residual, prompt, bundle, args, device, seed)
        waves[name] = wave
        f0s[name] = pitch(wave, bundle)
        embeddings[name] = speaker_embedding(wave, bundle)
        sf.write(directory/(name+".wav"), wave.cpu().numpy(), 44100, subtype="FLOAT")
    records = []
    curves = {"source_f0": src["f0"][0].cpu().numpy()}
    source = src["f0"][0].cpu()
    base_energy = energy_db(waves["baseline"])
    for name, (semitones, fixed) in CONDITIONS.items():
        expected = shift_f0(torch.from_numpy(f0s["baseline"]), semitones).numpy()
        relative = pitch_metrics(expected, f0s[name])
        absolute = pitch_metrics(shift_f0(source, semitones), f0s[name])
        measured = pitch_metrics(f0s["baseline"], f0s[name])["median_bias_cent"]
        target = shift_f0(source, semitones)
        voiced = target[target > 1]
        e = energy_db(waves[name])
        n = min(len(e), len(base_energy))
        active = base_energy[:n] > base_energy.max()-40
        record = {"case_id": case["case_id"], "singer": case["singer"], "condition": name,
            "requested_semitones": semitones, "fixed_style_residual": fixed,
            "achieved_semitones": measured/100 if measured is not None else None,
            "relative_acc50": relative["acc50"], "relative_mae_cent": relative["mae_cent"],
            "voiced_coverage": relative["voiced_coverage"], "source_acc50": absolute["acc50"],
            "source_mae_cent": absolute["mae_cent"],
            "speaker_cosine_to_baseline": F.cosine_similarity(embeddings["baseline"], embeddings[name]).item(),
            "energy_change_db": (e[:n][active]-base_energy[:n][active]).mean().item(),
            "source_median_f0_hz": float(torch.median(source[source > 1])),
            "output_median_f0_hz": float(np.median(f0s[name][f0s[name] > 1])) if np.any(f0s[name]>1) else None,
            "condition_outside_50_1100_hz": float(((voiced < 50) | (voiced > 1100)).float().mean()),
            "duration_s": len(waves[name])/44100, "peak_abs": waves[name].abs().max().item(),
            "audio_sha256": sha256(directory/(name+".wav")), "seed": seed,
            "falsetto_like": "not_evaluated"}
        records.append(record)
        curves[name+"_f0"] = f0s[name]
        curves[name+"_expected_f0"] = expected
        text = f"{record['achieved_semitones']:.3f}" if measured is not None else "NA"
        print(f"{case['case_id']} {name}: achieved={text} semitones; style judgment pending", flush=True)
    np.savez_compressed(args.run / "contours" / (case["case_id"]+".npz"), **curves)
    save_json(args.run / "records" / (case["case_id"]+".json"), {"records": records})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT_RUN)
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--cfg", type=float, default=0.7)
    p.add_argument("--limit", type=int)
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    cases = prepare(args)
    print(f"Prepared {len(cases)} cases, {len(cases)*len(CONDITIONS)} generation conditions", flush=True)
    if args.prepare_only:
        return
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    selected = cases[:args.limit] if args.limit else cases
    pending = [c for c in selected if not (args.run / "records" / (c["case_id"]+".json")).exists()]
    for name in ("records", "contours"):
        (args.run/name).mkdir(exist_ok=True)
    start = time.monotonic()
    if pending:
        seed_all(args.seed)
        bundle = load_bundle(device)
        for case in pending:
            run_case(case, bundle, device, args)
    rows = []
    for case in cases:
        path = args.run / "records" / (case["case_id"]+".json")
        if path.exists():
            records = json.loads(path.read_text())["records"]
            for r in records:
                assert sha256(args.run/"audio"/case["case_id"]/(r["condition"]+".wav")) == r["audio_sha256"]
            rows.extend(records)
    if rows:
        with (args.run/"per_condition.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    groups = []
    for name in CONDITIONS:
        subset = [r for r in rows if r["condition"] == name]
        item = {"condition": name, "cases": len(subset)}
        for field in ("achieved_semitones", "relative_acc50", "relative_mae_cent", "speaker_cosine_to_baseline", "energy_change_db"):
            by = defaultdict(list)
            for row in subset:
                if row[field] is not None:
                    by[row["singer"]].append(row[field])
            item[field] = float(np.mean([np.mean(v) for v in by.values()])) if by else None
        groups.append(item)
    save_json(args.run/"summary.json", {"completed_conditions": len(rows), "planned_conditions": len(cases)*len(CONDITIONS),
        "groups": groups, "elapsed_s_this_invocation": time.monotonic()-start,
        "falsetto_result": "not determined; requires listening judgments"})
    print(f"Results: {args.run}", flush=True)


if __name__ == "__main__":
    main()
