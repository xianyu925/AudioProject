"""GPU integration checks through the actual Gradio upload/queue/download API.

This checks wiring and reproducibility, not cross-singer repair quality.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import soundfile as sf
from gradio_client import Client, handle_file
from demo.styles import DEFAULT_STYLE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:7861")
    parser.add_argument("--source", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--out", type=Path, default=ROOT/"demo/outputs/integration-check")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    client = Client(args.url, verbose=False, httpx_kwargs={"trust_env": False}, download_files=args.out/"client")
    source, reference = handle_file(args.source), handle_file(args.reference)
    checks = {}

    def audio(result, index=1):
        wave, rate = sf.read(result[index], dtype="float32")
        assert rate == 44100 and wave.ndim == 1 and np.isfinite(wave).all() and np.any(wave)
        return wave

    def metadata(result):
        return json.loads(Path(result[2]).read_text())

    baseline = client.predict(source, reference, False, 20, 42, api_name="/convert")
    assert np.array_equal(audio(baseline, 0), audio(baseline))
    checks["raw_baseline"] = "passed"
    fixed = client.predict(source, reference, 0, False, 0, "均匀", 0, 0, DEFAULT_STYLE,
                           True, False, None, api_name="/apply_controls")
    fixed_wave = audio(fixed)
    fm = metadata(fixed)
    assert fm["repair_high_and_turns"] and fm["repair_details"]["pitch_pipeline"]
    checks["pitch_and_turn_pipeline"] = {"seconds":len(fixed_wave)/44100, "details":fm["repair_details"]}
    cached = client.predict(source, reference, 0, False, 0, "均匀", 0, 0, DEFAULT_STYLE,
                            True, False, None, api_name="/apply_controls")
    assert np.array_equal(fixed_wave, audio(cached))
    checks["repair_cache_exact"] = "passed"
    report = client.predict(source, reference, None, api_name="/pitch_report")
    with zipfile.ZipFile(report[0]) as z:
        assert {"report.html","frames.csv","settings.json","audio-0.wav","audio-1.wav","audio-2.wav"} <= set(z.namelist())
        snapshot = json.loads(z.read("settings.json"))
        assert snapshot["control_snapshot"][6] and snapshot["reference_kind"] == "estimated source RMVPE"
    assert Path(report[1]).is_file()
    checks["self_contained_pitch_report"] = "passed"
    joint = client.predict(source, reference, 1, True, 3, "渐强", 0, 2, "tech_falsetto",
                           True, False, None, api_name="/apply_controls")
    jm = metadata(joint)
    assert jm["repair_high_and_turns"] and jm["energy_adapter"] and jm["energy_target_db"] == 3
    assert jm["extra_semitones"] == 1 and jm["style_id"] == "tech_falsetto" and jm["style_alpha"] == 2
    assert np.any(audio(joint) != audio(joint, 0))
    checks["pitch_repair_plus_style_energy"] = "passed"
    try:
        client.predict(source, reference, 0, False, 0, "均匀", 0, 0, DEFAULT_STYLE,
                       False, True, None, api_name="/apply_controls")
    except Exception:
        checks["missing_breath_labels_rejected"] = "passed"
    else:
        raise AssertionError("Breath recovery must require verified annotations")
    labels = args.out/"plumbing-only-AP.json"
    # Interface fixture only; this interval is NOT an accuracy benchmark.
    labels.write_text(json.dumps([{"word":"<AP>","start_time":0.2,"end_time":0.5}]))
    breath = client.predict(source, reference, 0, False, 0, "均匀", 0, 0, DEFAULT_STYLE,
                            False, True, handle_file(str(labels)), api_name="/apply_controls")
    bm = metadata(breath)
    assert bm["repair_breath"] and bm["repair_details"]["breath_requested_spans_s"] == [[0.2,0.5]]
    audio(breath)
    checks["annotated_breath_interface_only"] = bm["repair_details"]
    restored = client.predict(source, reference, api_name="/restore_baseline")
    assert np.array_equal(audio(restored, 0), audio(restored))
    assert not metadata(restored)["repair_high_and_turns"] and not metadata(restored)["repair_breath"]
    assert restored[11:13] == (False, False)
    checks["restore_exact_and_flags_reset"] = "passed"
    report = {"status":"passed", "source":args.source,"reference":args.reference,
              "checks":checks,"elapsed_seconds":time.monotonic()-started,
              "scope":"Integration only. No new quality/generalization claim."}
    (args.out/"checks.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
