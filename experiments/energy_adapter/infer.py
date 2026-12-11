"""Experimental <=25 s conversion with energy controls, using a trained adapter.

Global generator gain and output gain are separate. This is an experiment CLI,
not a change to the existing Gradio application or original inference API.
"""
import argparse
import math
from pathlib import Path

from common import DEFAULT_RUN, CHECKPOINT, digest, load_bundle, read_audio, features, save_json
from adapter import EnergyAdapter, edit_curve
from evaluate import synthesize
import soundfile as sf
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--adapter", type=Path, default=DEFAULT_RUN / "training/disjoint/energy_adapter.pt")
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--gain-db", type=float, default=0)
    p.add_argument("--dynamics", type=float, default=1)
    p.add_argument("--region-start", type=float)
    p.add_argument("--region-end", type=float)
    p.add_argument("--region-db", type=float, default=0)
    p.add_argument("--region-mode", choices=("emphasize", "crescendo", "decrescendo"), default="emphasize")
    p.add_argument("--output-gain-db", type=float, default=0)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--cfg", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    if not all(math.isfinite(v) for v in (a.gain_db, a.dynamics, a.region_db, a.output_gain_db)):
        p.error("Control values must be finite")
    if not 0.5 <= a.dynamics <= 1.5:
        p.error("--dynamics must be in [0.5, 1.5]")
    if (a.region_start is None) != (a.region_end is None):
        p.error("Provide both region bounds")
    if a.source.resolve() == a.output.resolve() or a.reference.resolve() == a.output.resolve():
        p.error("Output must differ from input files")
    if a.output.exists():
        p.error("Output already exists; choose a new output file")
    for path in (a.source, a.reference):
        info = sf.info(path)
        if info.duration > 25:
            p.error(f"This experimental CLI accepts <=25 s clips, got {info.duration:.1f}s: {path}")
    if sf.info(a.source).duration + sf.info(a.reference).duration > 30:
        p.error("Source + reference must fit within the original 30 s context window")
    torch.set_num_threads(4)
    device = torch.device(a.device)
    ckpt = torch.load(a.adapter, map_location="cpu", weights_only=False)
    if ckpt["base_checkpoint_sha256"] != digest(CHECKPOINT):
        raise ValueError("Base checkpoint differs from adapter training")
    adapter = EnergyAdapter(**ckpt["adapter_args"]).to(device).eval()
    adapter.load_state_dict(ckpt["adapter"])
    bundle = load_bundle(device)
    ref = features(read_audio(a.reference, 25), bundle, device)
    src0 = features(read_audio(a.source, 25), bundle, device)
    from mm4 import preprocess_voice_conversion
    f_ref, f_src = ref["f0"].to(device), src0["f0"].to(device)
    _, shift = preprocess_voice_conversion(f_ref[f_ref > 1], f_src[f_src > 1], f_src[None],
                                           enable_adaptive=True, max_shift_semitones=24)
    src = features(src0["wave"], bundle, device, ref["style"][None], float(shift))
    src = {k: v.float().to(device) for k, v in src.items() if isinstance(v, torch.Tensor)}
    prompt = {k: ref[k].float().to(device) for k in ("mu", "style_r", "mel")}
    item = {"source": src, "prompt": prompt, "style": ref["style"][None].to(device)}
    energy = src["energy"]
    active = energy > energy.max() - 40
    mean = energy[active].mean()
    edit = torch.full_like(energy, a.gain_db) + (a.dynamics-1)*(energy-mean)
    if a.region_start is not None:
        duration = len(src["wave"])/44100
        if not 0 <= a.region_start < a.region_end <= duration:
            p.error("Invalid region bounds")
        t = torch.arange(len(energy), device=device) * 512/44100
        selected = (t >= a.region_start) & (t < a.region_end)
        u = ((t-a.region_start)/(a.region_end-a.region_start)).clamp(0, 1)
        smooth = u.square()*(3-2*u)
        edge = ((t-a.region_start)/0.1).clamp(0, 1) * ((a.region_end-t)/0.1).clamp(0, 1)
        if a.region_mode == "emphasize":
            local = torch.full_like(t, a.region_db)
        elif a.region_mode == "crescendo":
            local = smooth * a.region_db
        else:
            local = (1-smooth) * a.region_db
        edit += local * selected * edge
    # Very quiet frames are not part of a dynamics contrast command.
    edit = torch.where(active, edit, torch.full_like(edit, a.gain_db))
    if edit.abs().max() > 6.0001:
        p.error("Combined energy edit exceeds the trained [-6,+6] dB range; reduce the controls")
    wave, _ = synthesize(item, edit, bundle, adapter, device, a.steps, a.cfg, a.seed)
    wave = wave * 10**(a.output_gain_db/20)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(a.output, wave.cpu().numpy(), 44100, subtype="FLOAT")
    save_json(a.output.with_suffix(".json"), {
        "source": str(a.source), "reference": str(a.reference),
        "adapter_sha256": digest(a.adapter), "shift_semitones": float(shift),
        "energy_edit_range_db": [edit.min().item(), edit.max().item()],
        "output_gain_db": a.output_gain_db, "seed": a.seed, "steps": a.steps,
        "peak_abs": wave.abs().max().item(),
        "note": "Floating-point audio; no peak normalization or limiter applied. Energy targets are not guaranteed measured gains.",
    })
    print(f"Saved: {a.output}", flush=True)


if __name__ == "__main__":
    main()
