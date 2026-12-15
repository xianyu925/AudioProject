"""Export only the demo's curated audio, plots, metrics and helper snapshots."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from demo.audio_tools import digest
from demo.catalog import Catalog, ASSETS, ENERGY
import torch


def export_breathy(output):
    source = ROOT/"experiments/style_vector/outputs/gtsinger_breathy_v1"
    vectors = torch.load(source/"style_vectors.pt",map_location="cpu",weights_only=True)
    spec = json.loads((source/"spec.json").read_text())
    if vectors["manifest_sha256"] != digest(source/"manifest.json"):
        raise ValueError("Style-vector manifest fingerprint changed")
    path = output/"breathy_direction.pt"
    payload = {"schema":1,"direction":vectors["direction"].float().contiguous(),
        "base_checkpoint_sha256":spec["checkpoint_sha256"],"config_sha256":spec["config_sha256"],
        "campplus_sha256":vectors["campplus_sha256"],"alpha_range":[0,6],
        "source_vectors_sha256":digest(source/"style_vectors.pt"),
        "dataset":"GTSinger/GTSinger","dataset_revision":vectors["dataset_revision"],
        "license":"CC-BY-NC-SA-4.0","dataset_url":"https://huggingface.co/datasets/GTSinger/GTSinger",
        "definition":vectors["definition"],"extraction_pairs":18,"extraction_songs":6,
        "singers":["ZH-Alto-1","ZH-Tenor-1"],"dimension":192}
    torch.save(payload,path)
    return path


def export_styles(output):
    source=ROOT/"experiments/style_bank/outputs/gtsinger_styles_v1"
    bank=torch.load(source/"style_bank.pt",map_location="cpu",weights_only=True)
    spec=json.loads((source/"spec.json").read_text())
    manifest=json.loads((source/"manifest.json").read_text())
    support=json.loads((source/"direction_support.json").read_text())
    assert bank["manifest_sha256"]==digest(source/"manifest.json")
    metadata={}
    for identifier,style in manifest["styles"].items():
        singers=(support[style["family"]]["direction_singers"] if style["family"] in support
                 else bank["details"][identifier]["singers"])
        metadata[identifier]={"label":style["label"],"family":style["family"],"kind":style["kind"],
            "direction_singers":singers,"direction_norm":bank["directions"][identifier].norm().item()}
    payload={"schema":1,"dimension":192,"directions":bank["directions"],"styles":metadata,
        "base_checkpoint_sha256":spec["main_checkpoint_sha256"],"config_sha256":spec["config_sha256"],
        "campplus_sha256":bank["campplus_sha256"],"source_bank_sha256":digest(source/"style_bank.pt"),
        "dataset":"GTSinger/GTSinger","dataset_revision":manifest["revision"],"alpha_range":[0,6],
        "license":"CC-BY-NC-SA-4.0","dataset_url":"https://huggingface.co/datasets/GTSinger/GTSinger"}
    path=output/"style_bank.pt";torch.save(payload,path)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ASSETS)
    a = p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/"media").mkdir(exist_ok=True)
    catalog = Catalog(prefer_bundled=False)
    files = {}
    def publish(source):
        if source is None:
            return None
        source = Path(source)
        sha = digest(source)
        relative = "media/"+sha+source.suffix.lower()
        dest = a.output/relative
        if not dest.is_file() or digest(dest) != sha:
            shutil.copyfile(source,dest)
        files[relative] = {"sha256":sha,"bytes":dest.stat().st_size}
        return relative
    items = copy.deepcopy(catalog.items)
    for item in items.values():
        if "audio" in item:
            item["audio"] = [(label,publish(path)) for label,path in item["audio"]]
        if "figure" in item:
            item["figure"] = publish(item["figure"])
    adapter_source = ENERGY/"training/disjoint/energy_adapter.pt"
    adapter_dest = a.output/"energy_adapter.pt"
    shutil.copyfile(adapter_source,adapter_dest)
    files["energy_adapter.pt"] = {"sha256":digest(adapter_dest),"bytes":adapter_dest.stat().st_size}
    breathy_path = export_breathy(a.output)
    files["breathy_direction.pt"] = {"sha256":digest(breathy_path),"bytes":breathy_path.stat().st_size}
    style_path=export_styles(a.output)
    files["style_bank.pt"]={"sha256":digest(style_path),"bytes":style_path.stat().st_size}
    manifest = {"schema":1,"items":items,
        "sources":{label:publish(path) for label,path in catalog.sources.items()},
        "references":{label:publish(path) for label,path in catalog.references.items()},
        "energy_examples":list(catalog.energy_examples),"overview":catalog.overview(),
        "figures":{name:publish(catalog.figure(name)) for name in ("energy_response","energy_error","pitch_response","style_ssim")},
        "style_ssim":catalog.style_ssim(),
        "adapter":"energy_adapter.pt","breathy_direction":"breathy_direction.pt","style_bank":"style_bank.pt","files":files,
        "provenance":"Curated NUS-48E, M4Singer, GTSinger and project-prompt excerpts; existing experimental outputs, plots and paired breathy direction; original preview scaling preserved."}
    (a.output/"catalog.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    vendor = ROOT/"demo/vendor"
    origins = {}
    for relative in ("experiments/pitch_shift/pitch_utils.py","experiments/energy_adapter/adapter.py"):
        source = ROOT/relative
        dest = vendor/source.name
        shutil.copyfile(source,dest)
        origins[source.name] = {"source":relative,"sha256":digest(dest),"copy":"byte-identical snapshot"}
    (vendor/"SOURCES.json").write_text(json.dumps(origins,ensure_ascii=False,indent=2)+"\n")
    size = sum(v["bytes"] for v in files.values())
    print(json.dumps({"bundle":str(a.output),"files":len(files),"audio":sum(p.endswith(".wav") for p in files),
        "figures":sum(p.endswith(".png") for p in files),"size_mib":round(size/2**20,2),
        "largest_file_mib":round(max(v["bytes"] for v in files.values())/2**20,2)},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
