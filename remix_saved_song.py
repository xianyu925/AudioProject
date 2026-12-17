"""Re-render a CLI song directory using its original stems and new mix logic."""
import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from modules.song_mix import SR, remix


def render(folder, ranges):
    settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    def read(path, stereo=False):
        audio, rate = sf.read(path, dtype="float32", always_2d=stereo)
        if rate != SR:
            raise ValueError(path)
        return audio
    guide = read(folder / "source.wav")
    backing = read(folder / "backing.wav", True)
    vocal, = (folder / "vocals").glob("*.wav")
    new = remix(read(vocal), backing, settings["original_vocal_rms"],
                settings["vocal_db"], guide, settings["room"])
    old = read(folder / "song.wav", True) / settings["scale"]
    scale = min(1., .95 / max(np.max(abs(new)), 1e-8))
    dest = folder / "remix"
    dest.mkdir(exist_ok=True)
    sf.write(dest / "song.wav", new*scale, SR, subtype="PCM_24")
    report = {"scale": float(scale), "regions": []}
    for start, end in ranges:
        if not 0 <= start < end <= len(guide)/SR:
            raise ValueError("区间超出音频范围")
        region = slice(round(start*SR), round(end*SR))
        def db(x):
            return float(20*np.log10(np.sqrt(np.mean(x[region].astype(float)**2))+1e-10))
        report["regions"].append(dict(start=start, end=end, guide_dbfs=db(guide),
            before_dbfs=db(old-backing), after_dbfs=db(new-backing)))
    (dest / "levels.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--region", type=float, nargs=2, action="append", default=[])
    args = parser.parse_args()
    render(args.folder, args.region)
