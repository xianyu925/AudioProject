"""Run the normal local studio backend, including repairs, on real CPU/GPU."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import soundfile as sf
from demo.app import build_app
from demo.styles import DEFAULT_STYLE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--expect", required=True, choices=["cpu", "cuda"])
    p.add_argument("--out", type=Path, default=ROOT/"demo/outputs/local-check")
    a = p.parse_args()
    app, engine, _ = build_app(a.device)
    assert engine.device.type == a.expect
    a.out.mkdir(parents=True, exist_ok=True)
    engine.output_dir = a.out
    started = time.monotonic()
    identifier, *baseline = engine.create(a.source, a.reference, False, 20, 42)
    def read(path):
        w, sr = sf.read(path, dtype="float32")
        assert sr == 44100 and np.isfinite(w).all() and np.any(w)
        return w
    assert np.array_equal(read(baseline[0]), read(baseline[1]))
    fixed = engine.apply(identifier, a.source, a.reference, 0, True, 3, "渐强", 0,
                         2, "tech_falsetto", True, False, None)
    read(fixed[1])
    metadata = json.loads(Path(fixed[2]).read_text())
    assert metadata["repair_high_and_turns"] and metadata["energy_adapter"] and metadata["style_alpha"] == 2
    assert metadata["device"] == str(engine.device)
    assert metadata["repair_details"]["precision"] == metadata["precision"]
    if a.expect == "cpu":
        assert metadata["precision"].startswith("FP32")
        assert all(parameter.device.type == "cpu" for model in engine.models()[0].values() for parameter in model.parameters())
    restored = engine.apply(identifier, a.source, a.reference, 0, False, 0, "均匀", 0)
    assert np.array_equal(read(restored[0]), read(restored[1]))
    result = {"status":"passed", "device":str(engine.device), "precision":metadata["precision"],
              "baseline_and_repaired_style_energy":"passed", "restore_exact":"passed",
              "elapsed_seconds":time.monotonic()-started,
              "scope":"Normal local architecture; no SSH, proxy or remote inference calls."}
    (a.out/"checks.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2), flush=True)


if __name__ == "__main__":
    main()
