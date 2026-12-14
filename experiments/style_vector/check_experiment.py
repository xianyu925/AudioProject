"""Audit song separation, vector arithmetic, provenance and embedded media."""
import base64
from collections import defaultdict
from html.parser import HTMLParser
import io
import json
from pathlib import Path

from style_utils import RUN, ROOT, inject, save_json, sha256
import numpy as np
import soundfile as sf
import torch


class MediaParser(HTMLParser):
    def __init__(self):
        super().__init__(); self.audio = []; self.images = []

    def handle_starttag(self, tag, attrs):
        source = dict(attrs).get("src", "")
        if tag=="audio":
            self.audio.append(source)
        if tag=="img":
            self.images.append(source)


def main():
    manifest = json.loads((RUN/"manifest.json").read_text())
    rows = manifest["rows"]
    assert len({r["id"] for r in rows}) == len(rows)
    extraction = {r["song"] for r in rows if r["split"]=="extraction"}
    test = {r["song"] for r in rows if r["split"]=="test"}
    assert not extraction & test
    for row in rows:
        assert row["control"]["lyrics"] == row["breathy"]["lyrics"]
        assert row["control"]["breathy_ratio"] <= 0.15
        assert row["breathy"]["breathy_ratio"] >= 0.6
        for role in ("control", "breathy"):
            assert sha256(ROOT/row[role]["path"]) == row[role]["sha256"]
    vectors = torch.load(RUN/"style_vectors.pt", map_location="cpu", weights_only=True)
    assert vectors["manifest_sha256"] == sha256(RUN/"manifest.json")
    by_song = defaultdict(list)
    for row in rows:
        if row["split"] == "extraction":
            pair = vectors["embeddings"][row["id"]]
            by_song[(row["singer"],row["song"])].append(pair["breathy"]-pair["control"])
    by_singer = defaultdict(list)
    for (singer, song), values in by_song.items():
        by_singer[singer].append(torch.stack(values).mean(0))
    reconstructed = {s:torch.stack(v).mean(0) for s,v in by_singer.items()}
    assert torch.allclose(torch.stack(list(reconstructed.values())).mean(0), vectors["direction"])
    for singer in reconstructed:
        wanted = torch.stack([v for s,v in reconstructed.items() if s!=singer]).mean(0)
        assert torch.allclose(vectors["leave_singer_out"][singer], wanted)
    base = torch.randn(1,192)
    assert torch.equal(base, inject(base,vectors["direction"],0))
    for alpha in (-1,.5,1,2):
        assert torch.allclose(inject(base,vectors["direction"],alpha).norm(),base.norm(),atol=1e-5)
    zero = json.loads((RUN/"zero_edit_audit.json").read_text()); assert zero["passed"]
    spec = json.loads((RUN/"spec.json").read_text())
    for relative, expected in spec["code_sha256"].items():
        assert sha256(ROOT/relative) == expected, relative
        assert sha256(RUN/"code"/relative) == expected, relative
    summary = json.loads((RUN/"summary.json").read_text())
    assert summary["completed_conditions"]==summary["planned_conditions"]==32
    for case in spec["cases"]:
        records = json.loads((RUN/"records"/(case["case_id"]+".json")).read_text())["records"]
        assert len(records)==8
        for row in records:
            name = "generated_breathy_reference" if row["condition"]=="breathy_reference" else row["condition"]
            audio = RUN/"audio"/case["case_id"]/(name+".wav")
            assert sha256(audio)==row["sha256"]
            wave, sr = sf.read(audio)
            assert sr==44100 and np.isfinite(wave).all() and wave.size > 44100
            if row["condition"] != "breathy_reference":
                assert abs(row["input_norm_ratio"]-1)<1e-5
    parser = MediaParser(); parser.feed((RUN/"report.html").read_text())
    assert len(parser.audio)==44 and len(parser.images)>=3
    for source in parser.audio:
        assert source.startswith("data:audio/wav;base64,")
        data = base64.b64decode(source.split(",",1)[1])
        info = sf.info(io.BytesIO(data))
        assert info.subtype=="PCM_16" and info.duration > 1 and info.samplerate==44100
    for source in parser.images:
        assert source.startswith("data:image/png;base64,")
        assert base64.b64decode(source.split(",",1)[1]).startswith(b"\x89PNG")
    result = {"passed":True, "pairs":len(rows), "extraction_songs":len(extraction), "test_songs":len(test),
        "song_leakage":False, "all_inputs_fingerprinted":True, "zero_edit_max_abs_error":zero["max_abs_error"],
        "completed_generation_conditions":32, "embedded_audio_players":len(parser.audio),
        "embedded_figures":len(parser.images), "decoded_audio_format":"44.1 kHz mono PCM16 WAV",
        "human_style_ratings":"pending"}
    save_json(RUN/"audit.json",result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
