"""Compare instrument cleanup on matched clips and synthetic leakage controls."""

import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from modules.song_mix import suppress_bleed, SR


def read(p):
    x, sr = sf.read(p, dtype="float32")
    assert sr == SR and x.ndim == 1
    return x


def projection(v, x):
    # Waveform projection, NOT a measure of all perceptible original voice.
    coef = np.sum(x * v, dtype=float) / np.sum(v * v, dtype=float)
    return 20 * np.log10(max(abs(coef), 1e-8))


def variants(x, v, second):
    return dict(
        base=x,
        direct=x - second,
        adaptive=suppress_bleed(x[None], v)[0],
        guarded=suppress_bleed(x[None], v, second[None])[0],
    )


def evaluate(raw, out):
    keys = [
        r[0]
        for r in json.loads(Path("configs/separator_comparison.json").read_text())[
            "test"
        ]
    ]
    rows = []
    for i, key in enumerate(keys):
        d = out / key
        clean = read(raw / key / "clean.wav")
        inst = read(d / "inst.wav")
        harmony = read(d / "harmony.wav")
        lead = read(d / "lead.wav")
        actual = variants(inst, lead, read(d / "residual.wav"))
        other = read(out / keys[i - 1] / "inst.wav")
        n = min(len(clean), len(other))
        known = other[:n]
        control = variants(known + 0.125 * clean[:n], lead[:n], read(d / "control.wav"))
        untouched = variants(
            known, lead[:n], read(out / keys[i - 1] / "residual.wav")[:n]
        )
        for name, x in actual.items():
            diff = control[name] - known
            rows.append(
                dict(
                    id=key,
                    method=name,
                    inst_db=projection(clean, x),
                    backing_db=projection(clean, x + harmony),
                    control_snr_db=20
                    * np.log10(np.linalg.norm(known) / np.linalg.norm(diff)),
                    no_leak_change_pct=100
                    * np.linalg.norm(untouched[name] - known)
                    / np.linalg.norm(known),
                    change_rms=float(np.std(x - inst)),
                )
            )
    for mode in actual:
        data = [r for r in rows if r["method"] == mode]
        print(
            mode,
            {
                k: round(float(np.mean([r[k] for r in data])), 5)
                for k in list(data[0])[2:]
            },
        )
    with (out / "bleed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    import sys

    evaluate(Path(sys.argv[1]), Path("outputs/bleed"))
