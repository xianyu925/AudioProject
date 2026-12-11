"""Check published local assets and independent energy/aggregation invariants."""
import argparse
from collections import defaultdict
import csv
from html.parser import HTMLParser
import json
from pathlib import Path

from common import DEFAULT_RUN, save_json, digest
import numpy as np
import soundfile as sf
import torch


class Assets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.references = []
        self.audio = []
        self.images = []

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        for field in ("src", "href"):
            if field in attr:
                self.references.append(attr[field])
        if tag == "audio":
            self.audio.append(attr["src"])
        if tag == "img":
            self.images.append(attr["src"])


def numpy_rms(wave):
    padded = np.pad(wave.astype("float64"), (768, 768), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, 2048)[::512]
    return 10 * np.log10(np.maximum(np.mean(frames**2, axis=-1), 1e-12))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT_RUN)
    p.add_argument("--tag", default="disjoint")
    a = p.parse_args()
    report = a.run / f"report_{a.tag}.html"
    parser = Assets()
    parser.feed(report.read_text())
    for relative in parser.references:
        assert not relative.startswith(("http:", "https:")), relative
        assert (report.parent / relative).is_file(), relative
    assert len(parser.audio) == 18 and len(parser.images) == 6
    for relative in parser.audio:
        wave, sr = sf.read(report.parent / relative, dtype="float32")
        assert sr == 44100 and wave.ndim == 1 and len(wave) > 1000
        assert np.isfinite(wave).all() and np.max(np.abs(wave)) <= 0.951
    ev = a.run / "evaluation" / a.tag
    rows = list(csv.DictReader((ev / "per_condition.csv").open()))
    assert len(rows) == 1200
    assert len({(r["id"], r["method"], r["control"]) for r in rows}) == 1200
    for r in rows:
        assert int(r["voiced_baseline_frames"]) > 0
        if r["method"] == "postgain" and r["control"] in ("quieter", "louder"):
            assert float(r["energy_response_mae_db"]) < 1e-4
    metrics = json.loads((a.run / f"report_metrics_{a.tag}.json").read_text())
    for result in metrics["overall"]:
        by = defaultdict(list)
        for r in rows:
            if r["dataset"] == result["dataset"] and r["method"] == result["method"]:
                by[r["singer"]].append(float(r["energy_response_mae_db"]))
        independent_mean = float(np.mean([np.mean(values) for values in by.values()]))
        assert abs(independent_mean - result["energy_response_mae_db"]["singer_macro_mean"]) < 1e-10
    max_error = 0
    for _, identifier in metrics["selected_audio_examples"]:
        curves = torch.load(ev / "curves" / (identifier+".pt"), map_location="cpu", weights_only=True)
        source = ev / "audio" / identifier
        base, _ = sf.read(source / "baseline.wav", dtype="float32")
        measured = numpy_rms(base)
        expected = curves["louder"]["baseline_energy_db"].numpy()
        assert len(measured) == len(expected)
        error = float(np.max(np.abs(measured-expected)))
        max_error = max(max_error, error)
        assert error < 1e-4
        controlled, _ = sf.read(source / "adapter_louder.wav", dtype="float32")
        response = numpy_rms(controlled)-measured
        expected_response = curves["louder"]["response_db"].numpy()
        assert np.max(np.abs(response[:len(expected_response)]-expected_response)) < 1e-4
    result = {"status": "passed", "audio_players": len(parser.audio), "figures": len(parser.images),
              "local_references": len(parser.references), "condition_rows": len(rows),
              "independent_rms_max_error_db": max_error,
              "checks": ["local assets", "complete audio decode and peak bounds", "unique results",
                         "fixed-gain control units", "singer aggregation", "independent NumPy RMS"],
              "browser_rendering": "not checked by this script"}
    baseline_matches = 0
    if a.tag != "main":
        for identifier in {r["id"] for r in rows}:
            old = a.run / "evaluation/main/audio" / identifier / "baseline.wav"
            new = ev / "audio" / identifier / "baseline.wav"
            if old.exists():
                if digest(old) != digest(new):
                    a0, _ = sf.read(old, dtype="float32")
                    a1, _ = sf.read(new, dtype="float32")
                    assert a0.shape == a1.shape and np.max(np.abs(a0-a1)) < 1e-5
                baseline_matches += 1
        result["unchanged_baseline_matches_previous_run"] = baseline_matches
    save_json(a.run / f"audit_{a.tag}.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
