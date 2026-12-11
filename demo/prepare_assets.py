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
    manifest = {"schema":1,"items":items,
        "sources":{label:publish(path) for label,path in catalog.sources.items()},
        "references":{label:publish(path) for label,path in catalog.references.items()},
        "energy_examples":list(catalog.energy_examples),"overview":catalog.overview(),
        "figures":{name:publish(catalog.figure(name)) for name in ("energy_response","energy_error","pitch_response")},
        "adapter":"energy_adapter.pt","files":files,
        "provenance":"Curated NUS-48E, M4Singer and project-prompt excerpts, existing experimental outputs and plots; original preview scaling preserved."}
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
