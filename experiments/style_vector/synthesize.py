"""Fixed-pitch SVC audition: paired style-vector arithmetic and controls."""
import argparse
import csv
import hashlib
import json
import time

from style_utils import (RUN, ROOT, HERE, CHECKPOINT, CONFIG, acoustic, condition, extract,
    generate, inject, load_bundle, pitch, pitch_metrics, read_excerpt, save_json,
    sha256, speaker_embedding)
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

CONDITIONS = {"baseline": ("global", 0), "reverse": ("global", -1),
    "weak": ("global", 0.5), "normal": ("global", 1), "strong": ("global", 2),
    "leave_singer_out": ("leave_singer_out", 1), "random": ("random", 1),
    "breathy_reference": ("reference", None)}


def select_cases(manifest):
    sources = json.loads((ROOT / "experiments/energy_adapter/outputs/m4_energy_v1/manifest.json").read_text())
    cases = []
    for pair in manifest["rows"]:
        if pair["split"] != "test":
            continue
        register = "Alto-1" if "Alto" in pair["singer"] else "Tenor-1"
        candidates = sorted([r for r in sources["rows"] if r["split"]=="test" and r["singer"]==register], key=lambda r: r["id"])
        # A fixed source per register, reused across held-out target songs.
        source = candidates[0]
        cases.append({"case_id": pair["id"], "target_singer": pair["singer"],
            "reference_song": pair["song"], "source": source["path"], "source_singer": register,
            "source_seconds": min(8, source["duration_s"]), "lyrics": source["lyrics"],
            "natural_reference": pair["control"]["path"], "breathy_reference": pair["breathy"]["path"],
            "reference_seconds": min(5, pair["control"]["audio_duration_s"], pair["breathy"]["audio_duration_s"])})
    return cases


def make_spec(args, cases):
    files = sorted({case[k] for case in cases for k in ("source", "natural_reference", "breathy_reference")})
    core = [ROOT / path for path in ("my_inference.py", "modules/length_regulator.py", "modules/flow_matching.py", "modules/diffusion_transformer.py", "experiments/pitch_shift/pitch_utils.py")]
    code = core + [HERE / name for name in ("style_utils.py", "extract_vectors.py", "synthesize.py")]
    return {"version": 1, "cases": cases, "conditions": CONDITIONS, "steps": args.steps,
        "cfg": 0.7, "seed": 2026, "precision": "bfloat16 CFM; float32 features and vocoder",
        "auto_octave": False, "pitch_shift_semitones": 0, "new_training": False,
        "embedding_edit": "norm-preserving base + alpha * paired direction",
        "prompt": "natural reference unchanged, except breathy_reference comparison",
        "checkpoint_sha256": sha256(CHECKPOINT), "config_sha256": sha256(CONFIG),
        "vectors_sha256": sha256(RUN/"style_vectors.pt"),
        "input_sha256": {p: sha256(ROOT/p) for p in files},
        "code_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in code}}


@torch.no_grad()
def run_case(case, vectors, bundle, device, args, verify_zero=False):
    source = extract(read_excerpt(ROOT/case["source"], 0, case["source_seconds"]), bundle, device)
    refs = {key: extract(read_excerpt(ROOT/case[key], 0, case["reference_seconds"]), bundle, device)
            for key in ("natural_reference", "breathy_reference")}
    reference = refs["natural_reference"]
    style = reference["style"]
    direction = vectors["direction"].reshape(1, -1).to(style)
    rng = torch.Generator().manual_seed(2026)
    random = torch.randn(1, 192, generator=rng).to(style)
    random -= (random*direction).sum(-1, keepdim=True) / direction.square().sum() * direction
    random *= direction.norm() / random.norm()
    directories = RUN / "audio" / case["case_id"]
    directories.mkdir(parents=True, exist_ok=True)
    for key, feat in {"source": source, **refs}.items():
        sf.write(directories/(key+".wav"), feat["wave"].reshape(-1).cpu().numpy(), 44100, subtype="FLOAT")
    seed = 2026 + int(hashlib.sha256(case["case_id"].encode()).hexdigest()[:7], 16)
    baseline_wave = baseline_f0 = baseline_embedding = baseline_acoustic = None
    records, contours = [], {"source_f0": source["f0"].reshape(-1).cpu().numpy()}
    original_f0 = source["f0"].clone()
    for name, (kind, alpha) in CONDITIONS.items():
        ref = reference
        if kind == "reference":
            ref = refs["breathy_reference"]
            edited = ref["style"]
        else:
            d = vectors["leave_singer_out"][case["target_singer"]].reshape(1, -1).to(style) if kind=="leave_singer_out" else random if kind=="random" else direction
            edited = inject(style, d, alpha)
        wave = generate(source, ref, edited, bundle, device, seed, args.steps)
        assert torch.equal(source["f0"], original_f0)
        f0 = pitch(wave, bundle)
        vector = speaker_embedding(wave, bundle)
        stats = acoustic(wave.cpu().numpy())
        if name == "baseline":
            baseline_wave, baseline_f0, baseline_embedding, baseline_acoustic = wave, f0, vector, stats
            if verify_zero:
                repeated = generate(source, reference, inject(style, direction, 0), bundle, device, seed, args.steps)
                error = (repeated-wave).abs().max().item()
                if error > 1e-5:
                    raise AssertionError(f"Zero injection failed: {error}")
                save_json(RUN/"zero_edit_audit.json", {"max_abs_error": error, "passed": True,
                    "condition_f0_unchanged": True, "norm_preserved": True})
        relative = pitch_metrics(baseline_f0, f0)
        absolute = pitch_metrics(contours["source_f0"], f0)
        filename = "generated_breathy_reference" if name=="breathy_reference" else name
        output = directories / (filename+".wav")
        sf.write(output, wave.cpu().numpy(), 44100, subtype="FLOAT")
        projection = ((vector-baseline_embedding)*direction).sum().item() / direction.square().sum().item()
        row = {"case_id": case["case_id"], "target_singer": case["target_singer"], "condition": name,
            "alpha": alpha, "duration_s": wave.numel()/44100, "requested_pitch_shift": 0,
            "relative_acc50": relative["acc50"], "relative_mae_cent": relative["mae_cent"],
            "voiced_coverage": relative["voiced_coverage"], "source_acc50": absolute["acc50"],
            "median_pitch_change_cent": relative["median_bias_cent"],
            "embedding_cosine_to_baseline": F.cosine_similarity(vector, baseline_embedding).item(),
            "output_direction_projection": projection,
            "input_cosine_to_baseline": F.cosine_similarity(edited, style).item(),
            "input_norm_ratio": edited.norm().item()/style.norm().item(),
            **stats, **{key+"_change": stats[key]-baseline_acoustic[key] for key in stats},
            "seed": seed, "sha256": sha256(output), "perceived_breathy": "pending human listening"}
        records.append(row); contours[name+"_f0"] = f0
        print(f"{case['case_id']} {name}: F0 Acc@50={relative['acc50']:.3f}; cosine={row['embedding_cosine_to_baseline']:.3f}", flush=True)
    np.savez_compressed(RUN / "contours" / (case["case_id"]+".npz"), **contours)
    save_json(RUN / "records" / (case["case_id"]+".json"), {"records": records})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    torch.set_num_threads(3)
    manifest = json.loads((RUN/"manifest.json").read_text())
    vectors = torch.load(RUN/"style_vectors.pt", map_location="cpu", weights_only=True)
    assert vectors["manifest_sha256"] == sha256(RUN/"manifest.json")
    cases = select_cases(manifest)
    spec = json.loads(json.dumps(make_spec(args, cases)))
    spec_path = RUN / "spec.json"
    if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
        raise ValueError("Experiment inputs or settings changed; preserve the earlier run before restarting")
    save_json(spec_path, spec)
    for name in ("records", "contours", "code"):
        (RUN/name).mkdir(exist_ok=True)
    for relative in spec["code_sha256"]:
        target = RUN / "code" / relative
        target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes((ROOT/relative).read_bytes())
    selected = cases[:args.limit] if args.limit else cases
    pending = [c for c in selected if not (RUN/"records"/(c["case_id"]+".json")).exists()]
    start = time.monotonic()
    if pending:
        device = torch.device(args.device)
        bundle = load_bundle(device)
        for index, case in enumerate(pending):
            run_case(case, vectors, bundle, device, args, verify_zero=not (RUN/"zero_edit_audit.json").exists())
    rows = []
    for case in cases:
        path = RUN/"records"/(case["case_id"]+".json")
        if path.exists():
            for row in json.loads(path.read_text())["records"]:
                filename = "generated_breathy_reference" if row["condition"]=="breathy_reference" else row["condition"]
                assert sha256(RUN/"audio"/case["case_id"]/(filename+".wav")) == row["sha256"]
                rows.append(row)
    if rows:
        with (RUN/"per_condition.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    groups = []
    for name in CONDITIONS:
        subset = [row for row in rows if row["condition"]==name]
        groups.append({"condition": name, "cases": len(subset), **{key: float(np.mean([r[key] for r in subset if r[key] is not None]))
             for key in ("relative_acc50", "relative_mae_cent", "embedding_cosine_to_baseline", "output_direction_projection", "highband_flatness_change", "spectral_slope_db_oct_change")}})
    save_json(RUN/"summary.json", {"completed_conditions": len(rows), "planned_conditions": len(cases)*len(CONDITIONS),
        "groups": groups, "elapsed_seconds_this_invocation": time.monotonic()-start,
        "perceived_style": "pending human listening; embedding projection is not independent style evidence"})
    print("结果目录：", RUN, flush=True)


if __name__ == "__main__":
    main()
