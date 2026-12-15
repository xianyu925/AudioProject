"""Validate published assets and build the UI in a clean checkout simulation."""
import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import soundfile as sf
from demo.audio_tools import digest, SR
from demo.catalog import ASSETS, Catalog, CATEGORIES, CONTROLS


def main():
    manifest = json.loads((ASSETS/"catalog.json").read_text())
    for relative,meta in manifest["files"].items():
        path = ASSETS/relative
        assert path.resolve().is_relative_to(ASSETS.resolve())
        assert path.stat().st_size==meta["bytes"] and digest(path)==meta["sha256"],relative
        if path.suffix==".wav":
            wave,sr = sf.read(path,dtype="float32")
            assert sr==SR and np.isfinite(wave).all() and np.any(wave) and np.max(np.abs(wave))<1,relative
        elif path.suffix==".png":
            assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"),relative
    for path in (ROOT/"demo").rglob("*.py"):
        if ".cache" not in path.parts and "outputs" not in path.parts:
            ast.parse(path.read_text())
    sources = json.loads((ROOT/"demo/vendor/SOURCES.json").read_text())
    for name,meta in sources.items():
        assert digest(ROOT/"demo/vendor"/name)==meta["sha256"]
    catalog = Catalog()
    cases = 0
    for category in CATEGORIES:
        for _,identifier in catalog.choices(category):
            cases += 1
            for control in CONTROLS:
                item = catalog.get(identifier,control)
                assert all(Path(p).is_file() for _,p in item["audio"])
                assert item["figure"] is None or Path(item["figure"]).is_file()
    assert cases==52
    from demo.breathy import read_direction, inject_breathy
    import torch
    direction,payload = read_direction()
    assert payload["dataset"]=="GTSinger/GTSinger" and payload["dimension"]==192
    style = torch.ones(1,192)
    assert torch.equal(inject_breathy(style,direction,0),style)
    assert torch.allclose(inject_breathy(style,direction,6).norm(),style.norm())
    from demo.styles import read_style_bank,inject_style
    directions,styles=read_style_bank()
    assert len(directions)==16 and torch.equal(directions["tech_breathy"],direction)
    ssim=catalog.style_ssim()
    assert ssim["speaker_encoder"]=="CAMPPlus" and ssim["raw_audio_scored"]
    assert ssim["alphas"]==[0,2,4,6] and ssim["cases"]==2
    assert set(ssim["styles"])==set(directions) and len(ssim["rows"])==64
    assert {(r["style_id"],r["alpha"]) for r in ssim["rows"]}=={
        (style,alpha) for style in directions for alpha in ssim["alphas"]}
    for row in ssim["rows"]:
        assert row["cases"]==2 and row["label"]==ssim["styles"][row["style_id"]]
        for metric in ("ssim_target","ssim_baseline"):
            assert -1<=row[metric+"_min"]<=row[metric+"_mean"]<=row[metric+"_max"]<=1
        if row["alpha"]==0:
            assert row["ssim_baseline_mean"]==1
    for value in directions.values():
        assert torch.equal(inject_style(style,value,0),style)
        assert torch.allclose(inject_style(style,value,6).norm(),style.norm())
    # Mirror tracked working-tree changes, including deletions, plus the demo
    # publication tree. Untracked datasets, experiment results and caches stay out.
    with tempfile.TemporaryDirectory(prefix="yingmusic-publish-") as tmp:
        tmp = Path(tmp)
        archive = tmp/"repo.tar"
        checkout = tmp/"checkout"
        checkout.mkdir()
        with archive.open("wb") as f:
            subprocess.run(["git","archive","HEAD"],cwd=ROOT,stdout=f,check=True)
        subprocess.run(["tar","-xf",str(archive),"-C",str(checkout)],check=True)
        changed = subprocess.check_output(["git","diff","HEAD","--name-only","-z"],cwd=ROOT)
        added = subprocess.check_output(["git","ls-files","--others","--exclude-standard","-z"],cwd=ROOT)
        for relative in filter(None,(changed+added).decode().split("\0")):
            source,dest = ROOT/relative,checkout/relative
            if source.is_file():
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(source,dest)
            elif dest.is_file():
                dest.unlink()
        shutil.copytree(ROOT/"demo",checkout/"demo",dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(".cache","outputs","__pycache__"))
        env = dict(os.environ)
        for key,relative in (("GRADIO_TEMP_DIR","demo/.cache/gradio"),
                             ("NUMBA_CACHE_DIR","demo/.cache/numba"),
                             ("MPLCONFIGDIR","demo/.cache/matplotlib"),
                             ("HF_HUB_CACHE","checkpoints/hf_cache")):
            env[key] = str(checkout/relative)
        script = '''from pathlib import Path
import torch
from demo.app import build_app
from demo.backend import ADAPTER
from demo.breathy import read_direction
from demo.styles import read_style_bank
from demo.vendor.adapter import EnergyAdapter
from demo.vendor.pitch_utils import ROOT
import my_inference
import demo.repairs
import modules.high_f0_repair
import modules.breath_repair
from modules.bigvgan.bigvgan import BigVGAN
import accom_separation.inference
from models.bs_roformer import BSRoformer
assert ROOT == Path.cwd()
assert not (ROOT/"experiments/energy_adapter/outputs").exists()
assert not (ROOT/"experiments/pitch_shift/outputs").exists()
assert not (ROOT/"data/NUS-48E").exists()
app,engine,catalog = build_app()
assert engine.bundle is None
assert len(catalog.style_ssim()["rows"]) == 64
plot = next(c for c in app.config["components"] if c["props"].get("label") == "α–S-SIM 曲线")
assert len(plot["props"]["value"]["data"]) == 64
assert Path(catalog.figure("style_ssim")).is_file()
payload = torch.load(ADAPTER,map_location="cpu",weights_only=True)
EnergyAdapter(**payload["adapter_args"]).load_state_dict(payload["adapter"])
direction,breathy = read_direction()
assert direction.shape == (192,) and breathy["alpha_range"] == [0,6]
directions,styles = read_style_bank()
assert len(directions) == 16
assert not (ROOT/"experiments/style_vector/outputs").exists()
assert not (ROOT/"experiments/style_bank/outputs").exists()
assert all(Path(p).is_file() for p in catalog.sources.values())
assert all(Path(p).is_file() for p in catalog.references.values())
assert len(app.config["components"]) >= 75
assert callable(my_inference.load_models_api) and callable(BSRoformer)
print("Clean checkout: UI, SVC/separator imports, assets, adapter and all 16 style directions passed.")
'''
        subprocess.run([sys.executable,"-B","-c",script],cwd=checkout,env=env,check=True)
    print(json.dumps({"status":"passed","cases":cases,"asset_files":len(manifest["files"]),
        "audio":sum(p.endswith(".wav") for p in manifest["files"]),
        "figures":sum(p.endswith(".png") for p in manifest["files"]),
        "size_mib":round(sum(f["bytes"] for f in manifest["files"].values())/2**20,2)},indent=2))


if __name__=="__main__":
    main()
