"""Fit a bounded spectral gain table on aligned clean/mix/Demucs triplets."""
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from modules.song_mix import SR, bins, calibrate, spectrum


def load(folder):
    waves = []
    for name in ("clean", "mix", "separated"):
        audio, rate = sf.read(folder / (name + ".wav"), dtype="float32", always_2d=True)
        if rate != SR:
            raise ValueError(folder)
        waves.append(audio.mean(1))
    if len(set(map(len, waves))) != 1:
        raise ValueError(folder)
    return waves


def score(clean, pred):
    x, y = (a.astype(np.float64) - a.mean() for a in (clean, pred))
    target = x * (np.sum(x*y) / (np.sum(x*x) + 1e-12))
    return float(10*np.log10((np.sum(target**2)+1e-12)/(np.sum((y-target)**2)+1e-12)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    folders = sorted(p.parent for p in args.root.glob("*/separated.wav"))
    if len(folders) < 10:
        raise ValueError("Need at least 10 aligned triplets")
    np.random.default_rng(2026).shuffle(folders)
    n = len(folders) // 5
    train, dev, test = folders[2*n:], folders[n:2*n], folders[:n]
    num, den = np.zeros(96), np.zeros(96)
    for folder in train:
        clean, mix, lead = load(folder)
        z = spectrum(lead)
        idx = bins(z, spectrum(mix)).ravel()
        # Remove recording-level differences before fitting real-valued gains.
        ref = spectrum(clean) * (np.std(lead) / max(np.std(clean), 1e-7))
        power = np.abs(z)**2
        scale = max(power.sum(), 1e-9)
        num += np.bincount(idx, (ref*z.conj()).real.ravel()/scale, minlength=96)
        den += np.bincount(idx, power.ravel()/scale, minlength=96)
    gains = np.clip((num+0.002)/(den+0.002), 0.25, 1.25)
    def evaluate(group, strength):
        rows = []
        for folder in group:
            clean, mix, lead = load(folder)
            adjusted = calibrate(lead, mix, 1 + strength*(gains-1))
            rows.append([folder.name, score(clean, lead), score(clean, adjusted)])
        return rows
    def delta(rows):
        return float(np.mean([b-a for _, a, b in rows]))
    trials = {s: delta(evaluate(dev, s)) for s in (0.25, 0.5, 1.0)}
    best = max(trials, key=trials.get)
    results = evaluate(test, best)
    data = dict(enabled=trials[best] > 0, gains=(1+best*(gains-1)).tolist(),
                train=[p.name for p in train], dev=[p.name for p in dev],
                dev_delta_db=trials, strength=best, test_raw_and_adjusted_db=results,
                test_delta_db=delta(results))
    args.output.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(trials, best, np.mean([r[1:] for r in results], axis=0), delta(results),
          sum(b > a for _, a, b in results), len(results))


if __name__ == "__main__":
    main()
