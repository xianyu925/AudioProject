"""Audit source/preview identity and independently confirm a case's pitch base."""
import argparse
import base64
from html.parser import HTMLParser
import io
import json
import os
from pathlib import Path

from pitch_utils import ROOT, DEFAULT_RUN, sha256, save_json, read_excerpt, pitch_metrics
import numpy as np
import soundfile as sf
import torch
import torchaudio


class Players(HTMLParser):
    def __init__(self):
        super().__init__()
        self.heading = ""
        self.in_heading = False
        self.audio = []
    def handle_starttag(self, tag, attrs):
        if tag == "h2":
            self.heading = ""
            self.in_heading = True
        if tag == "audio":
            self.audio.append((self.heading, dict(attrs)["src"]))
    def handle_endtag(self, tag):
        if tag == "h2":
            self.in_heading = False
    def handle_data(self, data):
        if self.in_heading:
            self.heading += data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT_RUN)
    p.add_argument("--pair-id", default="nus_JTAN_07_to_JLEE")
    p.add_argument("--skip-pyin", action="store_true")
    a = p.parse_args()
    out = a.run / "case_audits" / a.pair_id
    out.mkdir(parents=True, exist_ok=True)
    spec = json.loads((a.run / "spec.json").read_text())
    pair = next(r for r in json.loads((a.run / "pairs.json").read_text()) if r["id"] == a.pair_id)
    records = json.loads((a.run / "records" / (a.pair_id+".json")).read_text())["records"]
    zero = next(r for r in records if r["user_semitones"] == 0)
    directory = a.run / "audio" / a.pair_id
    original = read_excerpt(pair["source_path"], pair["source_start_s"], 8).numpy()
    source, sr_source = sf.read(directory / "source.wav", dtype="float32")
    baseline, sr_base = sf.read(directory / "shift_p00.wav", dtype="float32")
    assert np.array_equal(original, source), "Saved source differs from declared source excerpt"
    assert sr_source == sr_base == 44100
    assert sha256(directory / "shift_p00.wav") == zero["waveform_sha256"]
    source_key = str(Path(pair["source_path"]).relative_to(ROOT))
    assert sha256(pair["source_path"]) == spec["input_sha256"][source_key]

    preview_records = json.loads((a.run / "preview_manifest.json").read_text())
    preview_records = [r for r in preview_records if r["pair_id"] == a.pair_id]
    assert len(preview_records) == 7
    parser = Players()
    parser.feed((a.run / "report.html").read_text())
    embedded = [src for heading, src in parser.audio if heading.startswith("额外移调误差最大的未重复样例")]
    assert len(embedded) == 7
    max_quantization_error = 0
    for preview, uri in zip(preview_records, embedded):
        path = a.run / preview["file"]
        payload = base64.b64decode(uri.split(",", 1)[1], validate=True)
        assert payload == path.read_bytes(), "Embedded audio points to a different file"
        decoded, rate = sf.read(io.BytesIO(payload), dtype="float32")
        raw, raw_rate = sf.read(directory / path.name, dtype="float32")
        assert rate == raw_rate == 44100 and len(decoded) == len(raw)
        error = float(np.max(np.abs(decoded - raw*preview["common_gain"])))
        assert error < 1/32768 + 1e-6
        max_quantization_error = max(max_quantization_error, error)
    contours = np.load(a.run / "contours" / (a.pair_id+".npz"))
    f_source, f_out = contours["source_f0"], contours["baseline_f0"]
    raw_metrics = pitch_metrics(f_source, f_out)
    requested_metrics = pitch_metrics(f_source * 2**(zero["auto_semitones"]/12), f_out)
    result = {
        "pair_id": a.pair_id, "source": pair["source_path"], "source_start_s": pair["source_start_s"],
        "auto_semitones": zero["auto_semitones"], "user_semitones": 0,
        "total_semitones": zero["total_semitones"],
        "measured_from_original_source_semitones": raw_metrics["median_bias_cent"]/100,
        "unshifted_source_comparison": raw_metrics, "auto_shifted_source_comparison": requested_metrics,
        "audio_identity_checks": "passed", "embedded_players_checked": 7,
        "sample_rate_source": sr_source, "sample_rate_output": sr_base,
        "preview_quantization_max_error": max_quantization_error,
        "source_waveform_sha256": sha256(directory / "source.wav"),
        "baseline_waveform_sha256": sha256(directory / "shift_p00.wav"),
    }
    previous_file = out / "summary.json"
    if a.skip_pyin and previous_file.is_file():
        previous = json.loads(previous_file.read_text())
        same_audio = all(previous.get(key) == result[key] for key in
                         ("source_waveform_sha256", "baseline_waveform_sha256"))
        if same_audio and "independent_pyin" in previous:
            result["independent_pyin"] = previous["independent_pyin"]
    save_json(out / "summary.json", result)
    print("PASS: source excerpt, recorded SHA, embedded audio mapping, sample rate and preview gain", flush=True)
    if not a.skip_pyin:
        os.environ.setdefault("NUMBA_CACHE_DIR", str(out / "numba_cache"))
        import librosa
        print("Independent pYIN audit: source and converted baseline", flush=True)
        fp = []
        for wave in (source, baseline):
            w16 = torchaudio.functional.resample(torch.from_numpy(wave), 44100, 16000).numpy()
            f0, voiced, confidence = librosa.pyin(w16, sr=16000, fmin=50, fmax=1100,
                frame_length=1024, hop_length=160, center=True, fill_na=np.nan)
            fp.append((f0, voiced, confidence))
        n = min(len(fp[0][0]), len(fp[1][0]))
        mask = np.isfinite(fp[0][0][:n]) & np.isfinite(fp[1][0][:n])
        shift = 12*np.log2(fp[1][0][:n][mask]/fp[0][0][:n][mask])
        independent = {"method": "librosa.pyin", "sr": 16000, "hop": 160, "frame_length": 1024,
            "fmin": 50, "fmax": 1100, "resolution_semitones": 0.1,
            "joint_voiced_frames": int(mask.sum()), "median_source_to_output_semitones": float(np.median(shift)),
            "median_error_from_expected_cent": float(np.median(shift-zero["auto_semitones"])*100)}
        np.savez_compressed(out / "pyin.npz", source_f0=fp[0][0], output_f0=fp[1][0],
                            source_confidence=fp[0][2], output_confidence=fp[1][2])
        result["independent_pyin"] = independent
        save_json(out / "summary.json", result)
        print(json.dumps(independent), flush=True)
    print(f"Audit saved: {out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
