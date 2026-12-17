"""Compare matched lead-vocal SI-SDR on the existing training split's holdout."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fit_vocal_calibration import load, score
from modules.song_mix import MASK, load_roformer, three_stems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_roformer(device)
    data = json.loads(MASK.read_text())
    report = {"columns":["id", "demucs", "calibrated", "neural", "roformer"]}
    for group in ("dev", "test"):
        rows = []
        for row in data[group]:
            clean, mix, _ = load(args.root / row[0])
            lead, _, _ = three_stems(mix[None], model, device)
            rows.append([*row, score(clean, lead)])
            print(group, len(rows), rows[-1], flush=True)
        report[group] = rows
        report[group+"_means"] = np.mean([r[1:] for r in rows], axis=0).tolist()
        print(group, report[group+"_means"], flush=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
