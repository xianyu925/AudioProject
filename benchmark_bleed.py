"""Regenerate cached stems and controls or run the original task-3 SVC code.
Use a fresh outputs/bleed directory when changing datasets or checkpoints.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time
import soundfile as sf
import torch


def cache(raw, out, keys):
    from modules.song_mix import load_roformer, split_tracks, SR

    model = load_roformer("cuda")
    for i, key in enumerate(keys):
        d = out / key
        d.mkdir(parents=True, exist_ok=True)
        if (d / "lead.wav").exists():
            continue
        x, sr = sf.read(raw / key / "mix.wav", dtype="float32", always_2d=True)
        assert sr == SR
        a, b, c = split_tracks(x.T, model, "cuda")
        for k, w in [("harmony", b), ("inst", c), ("lead", a)]:
            sf.write(d / (k + ".wav"), w.T, SR, subtype="FLOAT")
        print(i + 1, key, time.strftime("%H:%M:%S"), flush=True)


def controls(raw, out, keys):
    from modules.song_mix import load_demucs, demucs_voice, SR

    model = load_demucs("cpu")
    for i, key in enumerate(keys):
        d = out / key
        x = sf.read(d / "inst.wav", dtype="float32")[0]
        for name, w in [
            ("residual", x),
            ("control", sf.read(out / keys[i - 1] / "inst.wav", dtype="float32")[0]),
        ]:
            if (d / (name + ".wav")).exists():
                continue
            if name == "control":
                v = sf.read(raw / key / "clean.wav", dtype="float32")[0]
                n = min(len(w), len(v))
                w = w[:n] + v[:n] * 0.125
            pred = demucs_voice(w[None], "cpu", model)[0]
            sf.write(d / (name + ".wav"), pred, SR, subtype="FLOAT")
        print(i, key, time.strftime("%H:%M:%S"))


def convert(runtime, out, keys, legacy):
    # Use the identical inference implementation used to generate the paired CSV.
    sys.path.insert(0, str(legacy))
    os.chdir(legacy)
    from my_inference import load_models_api, run_inference
    import contextlib

    device = torch.device("cuda:0")
    args = argparse.Namespace(
        checkpoint=str(runtime / "checkpoints/YingMusic-SVC-full.pt"),
        config="configs/YingMusic-SVC.yml",
        f0_method="rmvpe",
        f0_floor=50.0,
        f0_ceiling=1100.0,
        cuda=device,
        fp16=True,
        length_adjust=1.0,
        inference_cfg_rate=0.7,
        f0_condition=True,
        semi_tone_shift=0.0,
        semitone_shift=0.0,
        export_f0=False,
        seed=2025,
        auto_pitch=False,
        diffusion_steps=30,
        output=str(out),
        output_root=str(out),
        accompany=None,
        target=str(
            runtime / "data/ChineseSingingPilot/subset_v1/OpenCpop_2093_reference.wav"
        ),
    )
    with (out / "inference.log").open("a", encoding="utf8") as log:
        bundle = load_models_api(args, device=device)
        for i, key in enumerate(keys):
            d = out / key
            if (d / "converted.wav").exists():
                continue
            if not (d / "lead.wav").exists():
                raise ValueError(key)
            args.expname = key
            args.source = str(d / "lead.wav")
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                p = Path(run_inference(args, bundle, device=device))
                p.replace(d / "converted.wav")
            print(i + 1, key, time.strftime("%H:%M:%S"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["stems", "controls", "convert"])
    parser.add_argument("runtime", type=Path)
    parser.add_argument("--legacy", type=Path, default=Path("../AudioProject"))
    args = parser.parse_args()
    runtime = args.runtime.resolve()
    raw = runtime / "results/Task3_Benchmark"
    out = Path("outputs/bleed").resolve()
    s = json.loads(Path("configs/separator_comparison.json").read_text())
    test = [r[0] for r in s["test"]]
    keys = (
        test
        + [r[0] for r in s["dev"]]
        + json.loads(Path("configs/vocal_calibration.json").read_text())["train"]
    )
    torch.set_num_threads(4)
    if args.stage == "stems":
        cache(raw, out, keys)
    elif args.stage == "controls":
        controls(raw, out, test)
    else:
        convert(runtime, out, keys, args.legacy.resolve())
