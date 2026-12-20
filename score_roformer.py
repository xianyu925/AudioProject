"""Re-evaluate new lead conversions with the original pYIN setup."""

import csv, sys, time
from pathlib import Path
import numpy as np
import librosa
from concurrent.futures import ThreadPoolExecutor


def pitch(x):
    f0, voiced, _ = librosa.pyin(
        x, sr=16000, fmin=50, fmax=1100, frame_length=1024, hop_length=160
    )
    return f0, voiced & np.isfinite(f0)


def evaluate(row):
    k = row["id"]
    files = [
        raw / k / "clean.wav",
        out / k / "lead.wav",
        raw / k / "converted_clean.wav",
        out / k / "converted.wav",
    ]
    waves = [librosa.load(p, sr=16000, mono=True)[0] for p in files]
    n = min(map(len, waves))
    assert max(map(len, waves)) - n <= 800
    a, b = pitch(waves[0][:n]), pitch(waves[-1][:n])
    v = a[1] & b[1]
    err = 1200 * np.log2(b[0][v] / a[0][v])
    assert len(err)
    return dict(
        id=k,
        clean_rmse=float(row["clean_route_pitch_rmse_cents"]),
        demucs_rmse=float(row["separated_route_pitch_rmse_cents"]),
        roformer_rmse=float(np.sqrt(np.mean(err**2))),
        clean_vuv=float(row["clean_route_voicing_disagreement"]),
        demucs_vuv=float(row["separated_route_voicing_disagreement"]),
        roformer_vuv=float(np.mean(a[1] != b[1])),
        joint_frames=len(err),
    )


raw = Path(sys.argv[1])
out = Path("outputs/bleed")
rows = {
    r["id"]: r for r in csv.DictReader((raw / "metrics.csv").open(encoding="utf-8-sig"))
}
dest = out / "paired.csv"
done = {r["id"] for r in csv.DictReader(dest.open())} if dest.exists() else set()
deadline = time.monotonic() + 3600
with ThreadPoolExecutor(max_workers=2) as pool, dest.open("a", newline="") as f:
    while len(done) < len(rows) and time.monotonic() < deadline:
        pending = [
            r
            for k, r in rows.items()
            if k not in done and (out / k / "converted.wav").exists()
        ]
        if not pending:
            time.sleep(10)
            continue
        for r in pool.map(evaluate, pending):
            writer = csv.DictWriter(f, fieldnames=list(r))
            if not done:
                writer.writeheader()
            writer.writerow(r)
            f.flush()
            done.add(r["id"])
            print(len(done), r["id"], flush=True)
