"""Evaluate generated-wave energy response, pitch stability and speaker similarity.

Independent M4Singer test songs and NUS-48E cross-singer excerpts are evaluated.
The experiment does not claim that the base checkpoint never saw these corpora.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import time

from common import (ROOT, DEFAULT_RUN, digest, save_json, save_torch, seed_all,
                    load_bundle, read_audio, features, wave_energy_db)
from adapter import EnergyAdapter, edit_curve
import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.nn import functional as F


def example_m4(row, run, device):
    feat = torch.load(run / "features" / (row["id"] + ".pt"), weights_only=True)
    total = feat["mel"].shape[-1]
    p = min(128, total // 3)
    n = total - p
    source = {k: feat[k][:n].float().to(device) for k in ("mu", "style_r", "energy")}
    source["mel"] = feat["mel"][:, :n].float().to(device)
    source["wave"] = feat["wave"][:n*512].to(device)
    prompt = {k: feat[k][n:].float().to(device) for k in ("mu", "style_r")}
    prompt["mel"] = feat["mel"][:, n:].float().to(device)
    prompt["wave"] = feat["wave"][n*512:].to(device)
    return {"id": row["id"], "dataset": "M4Singer-test", "singer": row["singer"],
            "song": row["song"], "source": source, "prompt": prompt,
            "style": feat["style"].to(device)[None], "shift": 0,
            "source_path": row["path"], "reference_path": row["path"]}


def select_nus(run, bundle, device):
    path = ROOT / "experiments/pitch_following/outputs/nus48e_full/pairs.csv"
    with path.open() as f:
        pairs = list(csv.DictReader(f))
    selected = {}
    for pair in sorted(pairs, key=lambda p: p["pair_id"]):
        key = (pair["source_singer"], pair["target_singer"])
        selected.setdefault(key, pair)
    references, sources = {}, {}
    records = []
    for i, pair in enumerate(selected.values()):
        singer, target = pair["source_singer"], pair["target_singer"]
        if target not in references:
            wave, start = active_excerpt(pair["reference_wav"], 4)
            references[target] = (features(wave, bundle, device), start)
        ref, ref_start = references[target]
        source_path = pair["source_wav"]
        if source_path not in sources:
            wave, start = active_excerpt(source_path, 8)
            sources[source_path] = (features(wave, bundle, device), start)
        src_original, src_start = sources[source_path]
        from mm4 import preprocess_voice_conversion
        f_ref = ref["f0"].to(device)
        f_src = src_original["f0"].to(device)
        shifted, shift = preprocess_voice_conversion(
            f_ref[f_ref > 1], f_src[f_src > 1], f_src[None].clone(),
            enable_adaptive=True, max_shift_semitones=24, forch_pitch_shift=None)
        # Re-extract the source with the target speaker condition and shifted F0.
        src = features(src_original["wave"], bundle, device,
                       target_style=ref["style"][None], pitch_shift=float(shift))
        source = {k: v.float().to(device) for k, v in src.items() if isinstance(v, torch.Tensor)}
        prompt = {k: ref[k].float().to(device) for k in ("mu", "style_r", "mel", "wave")}
        item = {"id": "nus_" + pair["pair_id"], "dataset": "NUS-48E-transfer", "singer": singer,
                "song": pair.get("source_song", ""), "source": source, "prompt": prompt,
                "style": ref["style"].to(device)[None], "shift": float(shift),
                "target_singer": target, "source_path": source_path,
                "reference_path": pair["reference_wav"], "source_start_s": src_start,
                "reference_start_s": ref_start}
        records.append(item)
        print(f"NUS prepared {i+1}/{len(selected)}: {item['id']}; shift={shift}", flush=True)
    return records


def active_excerpt(path, seconds):
    # Deterministically pick an active window; retain provenance/offset.
    with sf.SoundFile(str(path if Path(path).is_absolute() else ROOT / path)) as f:
        wave = f.read(dtype="float32", always_2d=True).mean(1)
        sr = f.samplerate
    blocks = np.array([np.mean(x*x) for x in np.array_split(wave, max(1, int(len(wave)/sr*2)))])
    width = min(len(blocks), int(seconds*2))
    score = np.convolve((blocks > max(blocks.max()*1e-4, 1e-8)).astype(float), np.ones(width), "valid")
    # Choose the first most-active window; never choose by model score.
    start = int(np.argmax(score)) * 0.5
    return read_audio(path if Path(path).is_absolute() else ROOT / path, seconds, start), start


@torch.no_grad()
def synthesize(item, curve, bundle, adapter, device, steps, cfg, seed):
    model, _, _, vocoder, _, _, _ = bundle
    src, ref = item["source"], item["prompt"]
    n, p = len(src["energy"]), ref["mel"].shape[-1]
    residual = adapter(src["energy"][None], curve[None])[0]
    mu = torch.cat([ref["mu"], src["mu"] + residual], dim=0)[None]
    style_r = torch.cat([ref["style_r"], src["style_r"]], dim=0)[None]
    seed_all(seed)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        mel = model.cfm.inference(mu, torch.tensor([p+n], device=device), ref["mel"][None],
                                  item["style"], None, steps, inference_cfg_rate=cfg, style_r=style_r)
    mel = mel[:, :, p:].float()
    wave = vocoder(mel).reshape(-1)
    return wave, mel[0]


@torch.no_grad()
def pitch(wave, bundle):
    w16 = torchaudio.functional.resample(wave[None], 44100, 16000)
    return torch.from_numpy(bundle[2](w16[0], thred=0.03)).float()


@torch.no_grad()
def embedding(wave, bundle):
    w16 = torchaudio.functional.resample(wave[None], 44100, 16000)
    bank = torchaudio.compliance.kaldi.fbank(w16, num_mel_bins=80, dither=0, sample_frequency=16000)
    return bundle[4]((bank-bank.mean(0, keepdim=True))[None])


def pitch_scores(reference, observed):
    n = min(len(reference), len(observed))
    r, o = reference[:n], observed[:n]
    vr, vo = r > 1, o > 1
    both = vr & vo
    cents = 1200 * torch.abs(torch.log2(o[both] / r[both]))
    return {
        "pitch_mae_cent": cents.mean().item() if both.any() else None,
        "pitch_acc50": ((cents <= 50).sum() / vr.sum()).item() if vr.any() else None,
        "voicing_error": (vr != vo).float().mean().item(),
    }


def bootstrap_singer_ci(rows, field, seed=2026):
    by = defaultdict(list)
    for r in rows:
        if r.get(field) is not None:
            by[r["singer"]].append(r[field])
    means = np.array([np.mean(v) for v in by.values()])
    if not len(means):
        return None
    rng = np.random.default_rng(seed)
    samples = means[rng.integers(0, len(means), (2000, len(means)))].mean(1)
    return {"singer_macro_mean": float(means.mean()), "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
            "singers": len(means), "examples": sum(map(len, by.values()))}


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["method"], row["control"])].append(row)
    output = []
    for (dataset, method, control), rs in groups.items():
        entry = {"dataset": dataset, "method": method, "control": control}
        for field in ("energy_response_mae_db", "mean_response_db", "desired_mean_db",
                      "pitch_mae_cent", "pitch_acc50", "voicing_error", "speaker_cosine_to_baseline"):
            entry[field] = bootstrap_singer_ci(rs, field)
        output.append(entry)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT_RUN)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--tag", default="main")
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--cfg", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--limit", type=int)
    p.add_argument("--split", choices=("validation", "test"), default="test")
    p.add_argument("--skip-nus", action="store_true")
    a = p.parse_args()
    a.checkpoint = a.checkpoint or a.run / "training" / a.tag / "best.pt"
    device = torch.device(a.device)
    torch.set_num_threads(4)
    seed_all(a.seed)
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    manifest = json.loads((a.run / "manifest.json").read_text())
    if ckpt["manifest_sha256"] != digest(a.run / "manifest.json"):
        raise ValueError("Evaluation manifest differs from training")
    adapter = EnergyAdapter(**ckpt["adapter_args"]).to(device).eval()
    adapter.load_state_dict(ckpt["adapter"])
    bundle = load_bundle(device)
    out = a.run / "evaluation" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    spec = {"checkpoint_sha256": digest(a.checkpoint), "manifest_sha256": digest(a.run / "manifest.json"),
            "steps": a.steps, "cfg": a.cfg, "seed": a.seed, "split": a.split,
            "controls": ["quieter", "louder", "crescendo", "contrast"],
            "energy_metric": "Waveform log-RMS response relative to fixed-seed baseline, 2048-window/512-hop, dB",
            "pitch_reference": "Baseline converted waveform, not source; no octave compensation between edit conditions",
            "aggregation": "Singer macro-average; 2000 singer bootstrap resamples",
            "checkpoint_selection": "Best fixed augmented validation flow loss; test not used for selection",
            "code_sha256": digest(Path(__file__))}
    if (out / "spec.json").exists() and json.loads((out / "spec.json").read_text()) != spec:
        raise ValueError("Evaluation configuration changed; use a different --tag")
    save_json(out / "spec.json", spec)
    examples = [example_m4(r, a.run, device) for r in manifest["rows"] if r["split"] == a.split]
    for item in examples:
        item["dataset"] = "M4Singer-" + a.split
    if a.limit:
        grouped = defaultdict(list)
        for item in examples:
            grouped[item["singer"]].append(item)
        examples = [items[i] for i in range(max(map(len, grouped.values())))
                    for items in grouped.values() if i < len(items)][:a.limit]
    if not a.skip_nus and a.split == "test":
        examples.extend(select_nus(a.run, bundle, device))
    save_json(out / "examples.json", [{k: v for k, v in x.items() if k not in ("source", "prompt", "style")} for x in examples])
    all_rows = []
    started = time.monotonic()
    for index, item in enumerate(examples):
        result_path = out / "per_example" / (item["id"] + ".json")
        if result_path.exists():
            all_rows.extend(json.loads(result_path.read_text())["rows"])
            continue
        audio_dir = out / "audio" / item["id"]
        audio_dir.mkdir(parents=True, exist_ok=True)
        energy = item["source"]["energy"]
        zero = torch.zeros_like(energy)
        assert torch.equal(adapter(energy[None], zero[None]), torch.zeros((1, len(energy), 768), device=device))
        sample_seed = a.seed + int(hashlib.sha256(item["id"].encode()).hexdigest()[:7], 16)
        baseline, _ = synthesize(item, zero, bundle, adapter, device, a.steps, a.cfg, sample_seed)
        baseline_energy = wave_energy_db(baseline)
        base_f0 = pitch(baseline, bundle)
        base_embedding = embedding(baseline, bundle)
        sf.write(audio_dir / "baseline.wav", baseline.cpu().numpy(), 44100, subtype="FLOAT")
        sf.write(audio_dir / "source.wav", item["source"]["wave"].cpu().numpy(), 44100, subtype="FLOAT")
        sf.write(audio_dir / "reference.wav", item["prompt"]["wave"].cpu().numpy(), 44100, subtype="FLOAT")
        rows, curves = [], {}
        for control in spec["controls"]:
            curve = edit_curve(control, energy)
            wave, _ = synthesize(item, curve, bundle, adapter, device, a.steps, a.cfg, sample_seed)
            gains = F.interpolate(curve[None, None], size=len(baseline), mode="linear", align_corners=False)[0, 0]
            postgain = baseline * torch.pow(10.0, gains / 20)
            curves[control] = {"desired_db": curve.cpu(), "baseline_energy_db": baseline_energy.cpu()}
            for method, audio in (("adapter", wave), ("postgain", postgain), ("unchanged", baseline)):
                measured_energy = wave_energy_db(audio)
                n = min(len(energy), len(baseline_energy), len(measured_energy))
                active = energy[:n] > energy.max() - 40
                response = measured_energy[:n] - baseline_energy[:n]
                target = curve[:n]
                valid_response = response[active]
                row = {"id": item["id"], "dataset": item["dataset"], "singer": item["singer"],
                       "control": control, "method": method, "shift_semitones": item["shift"],
                       "energy_response_mae_db": (response[active] - target[active]).abs().mean().item(),
                       "mean_response_db": valid_response.mean().item(), "desired_mean_db": target[active].mean().item(),
                       "peak_abs": audio.abs().max().item(), "fraction_above_full_scale": (audio.abs()>1).float().mean().item(),
                       "duration_s": len(audio)/44100, "voiced_baseline_frames": int((base_f0>1).sum())}
                if method == "unchanged":
                    fp, emb = base_f0, base_embedding
                else:
                    fp, emb = pitch(audio, bundle), embedding(audio, bundle)
                    sf.write(audio_dir / f"{method}_{control}.wav", audio.cpu().numpy(), 44100, subtype="FLOAT")
                row.update(pitch_scores(base_f0, fp))
                row["speaker_cosine_to_baseline"] = F.cosine_similarity(base_embedding, emb).item()
                rows.append(row)
                if method == "adapter":
                    curves[control]["adapter_energy_db"] = measured_energy.cpu()
                    curves[control]["response_db"] = response.cpu()
            print(f"[{index+1}/{len(examples)}] {item['id']}/{control}: adapter MAE={rows[-3]['energy_response_mae_db']:.3f} dB", flush=True)
        save_torch(out / "curves" / (item["id"] + ".pt"), curves)
        save_json(result_path, {"rows": rows})
        all_rows.extend(rows)
        save_json(out / "summary.json", {"complete_examples": index+1, "planned_examples": len(examples),
                  "elapsed_s_this_session": time.monotonic()-started, "groups": summarize(all_rows)})
    if all_rows:
        with (out / "per_condition.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
    save_json(out / "summary.json", {"complete_examples": len(examples), "planned_examples": len(examples),
              "elapsed_s_this_session": time.monotonic()-started, "groups": summarize(all_rows)})
    print(f"Evaluation complete: {out}", flush=True)


if __name__ == "__main__":
    main()
