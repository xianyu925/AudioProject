"""Independent pYIN cross-check for the lowest RMVPE Acc@50 case."""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
os.environ.setdefault("NUMBA_CACHE_DIR", str(HERE/"outputs/numba_cache"))
sys.path.insert(0, str(HERE.parents[1]/"experiments/pitch_shift"))
from pitch_utils import pitch_metrics, save_json, sha256
import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=HERE/"outputs/male_octave_v1")
    p.add_argument("--case", default="Tenor-2_higher")
    a = p.parse_args()
    torch.set_num_threads(4)
    curves, hashes = {}, {}
    for name in ("baseline", "up12"):
        path = a.run/"audio"/a.case/(name+".wav")
        wave, sr = sf.read(path, dtype="float32")
        wave = torchaudio.functional.resample(torch.from_numpy(wave), sr, 16000).numpy()
        f0, voiced, probability = librosa.pyin(wave, sr=16000, fmin=50, fmax=1100,
            frame_length=1024, hop_length=160, center=True, fill_na=np.nan)
        curves[name] = np.where(voiced & np.isfinite(f0), f0, 0)
        hashes[name] = sha256(path)
    # No automatic octave compensation: a half-frequency track remains an error.
    relative = pitch_metrics(curves["baseline"]*2, curves["up12"])
    bias = pitch_metrics(curves["baseline"], curves["up12"])["median_bias_cent"]
    out = a.run/"independent_pitch"/a.case
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/"pyin.npz", **curves)
    result = {"case_id":a.case, "method":"librosa.pyin", "librosa_version":librosa.__version__,
        "sample_rate":16000, "hop_samples":160, "frame_length":1024, "fmin":50, "fmax":1100,
        "requested_semitones":12, "achieved_semitones":bias/100 if bias is not None else None,
        "relative":relative, "audio_sha256":hashes, "script_sha256":sha256(Path(__file__)),
        "interpretation":"Independent estimate, not manually verified F0 or a falsetto judgment"}
    save_json(out/"summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
