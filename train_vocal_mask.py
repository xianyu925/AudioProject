"""Train only on the original calibration split and select by validation SI-SDR."""
import json
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from fit_vocal_calibration import load, score
from modules.song_mix import PROFILE, spectrum, calibrate
from modules.vocal_mask import features, enhance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    split = json.loads(PROFILE.read_text())
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    rng = np.random.default_rng(2026)
    samples = []
    for key in split["train"]:
        clean, mix, lead = load(args.root/key)
        z, m = spectrum(lead), spectrum(mix)
        ref = spectrum(clean) * (np.std(lead)/max(np.std(clean), 1e-7))
        power = np.abs(z).ravel().astype(np.float64)**2
        ids = rng.choice(len(power), 8192, p=power/power.sum())
        target = ((ref*z.conj()).real.ravel()[ids] / (power[ids]+1e-15)).clip(-1, 3)
        samples.append(np.column_stack((features(z, m)[ids], target)).astype(np.float32))
    data = torch.from_numpy(np.concatenate(samples))
    model = nn.Sequential(nn.Linear(10, 24), nn.Tanh(), nn.Linear(24, 1), nn.Sigmoid())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004)
    for epoch in range(15):
        for batch in data[torch.randperm(len(data))].split(4096):
            estimate = .05 + 1.45 * model(batch[:, :-1]).flatten()
            loss = (estimate - batch[:, -1]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    profile = {"weights": [p.detach().tolist() for p in model.parameters()]}
    def evaluate(keys):
        rows = []
        for key in keys:
            clean, mix, lead = load(args.root/key)
            previous = calibrate(lead, mix, split["gains"])
            current = enhance(lead, mix, profile)
            rows.append([key, score(clean, lead), score(clean, previous), score(clean, current)])
        avg = np.mean([row[1:] for row in rows], axis=0)
        print("raw, previous, neural:", avg, "wins over previous:", sum(r[3]>r[2] for r in rows), flush=True)
        return rows, avg
    profile["dev"], dev = evaluate(split["dev"])
    profile["enabled"] = bool(dev[2] > dev[1])
    profile["test"], _ = evaluate([row[0] for row in split["test_raw_and_adjusted_db"]])
    args.output.write_text(json.dumps(profile, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
