"""Extract a 16-label style bank and render fixed-F0 SVC auditions."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.style_bank.prepare import RUN,HERE
from experiments.style_vector.style_utils import (CHECKPOINT,CONFIG,acoustic,embedding,extract,
    generate,inject,load_bundle,pitch,pitch_metrics,read_excerpt,save_json,sha256,speaker_embedding)
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

PARENT=ROOT/"experiments/style_vector/outputs/gtsinger_breathy_v1"
ALPHAS=(2,4,6)


def save_tensor(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+".tmp")
    torch.save(obj,temporary);temporary.replace(path)


def balanced_centroid(ids,clips,features):
    by_song=defaultdict(list)
    for i in ids:by_song[clips[i]["singer"],clips[i]["song"]].append(features[i]["embedding"])
    by_singer=defaultdict(list)
    for (singer,song),items in by_song.items():by_singer[singer].append(torch.stack(items).mean(0))
    per_singer={s:torch.stack(items).mean(0) for s,items in by_singer.items()}
    return torch.stack(list(per_singer.values())).mean(0),per_singer


def extraction(manifest,device):
    from modules.campplus.DTDNN import CAMPPlus
    from hf_utils import load_custom_model_from_hf
    camp_path=load_custom_model_from_hf("funasr/campplus","campplus_cn_common.bin",None)
    camp_hash=sha256(camp_path)
    camp=CAMPPlus(feat_dim=80,embedding_size=192)
    camp.load_state_dict(torch.load(camp_path,map_location="cpu",weights_only=True))
    camp.eval().requires_grad_(False).to(device)
    features={}
    for index,(identifier,clip) in enumerate(manifest["clips"].items(),1):
        path=ROOT/clip["path"];assert sha256(path)==clip["sha256"]
        cache=RUN/"features"/(identifier+".pt")
        if cache.exists():
            feat=torch.load(cache,map_location="cpu",weights_only=True)
            assert feat["input_sha256"]==clip["sha256"] and feat["campplus_sha256"]==camp_hash
        else:
            wave=read_excerpt(path,0,clip["audio_duration_s"])
            feat={"embedding":embedding(wave,camp,device),"acoustic":acoustic(wave.numpy()),
                "input_sha256":clip["sha256"],"campplus_sha256":camp_hash}
            save_tensor(cache,feat)
        features[identifier]=feat
        if index%20==0 or index==len(manifest["clips"]):print(f"提取向量 {index}/{len(manifest['clips'])}",flush=True)
    directions={};details={}
    for identifier,style in manifest["styles"].items():
        if style["kind"]!="paired":continue
        by_song=defaultdict(list)
        for pair in style["pairs"]:
            by_song[pair["singer"],pair["song"]].append(features[pair["positive"]]["embedding"]-features[pair["negative"]]["embedding"])
        by_singer=defaultdict(list)
        for (singer,song),diffs in by_song.items():by_singer[singer].append(torch.stack(diffs).mean(0))
        per_singer={s:torch.stack(v).mean(0) for s,v in by_singer.items()}
        directions[identifier]=torch.stack(list(per_singer.values())).mean(0)
        details[identifier]={"label":style["label"],"kind":style["kind"],"pairs":len(style["pairs"]),
            "songs":len(by_song),"singers":list(per_singer),"target_clips":len(style["pairs"]),
            "per_singer_cosine":F.cosine_similarity(*list(per_singer.values())[:2],dim=0).item()}
    centroids={}
    for family,definition in manifest["families"].items():
        per_class={value:balanced_centroid(ids,manifest["clips"],features) for value,ids in definition["pools"].items()}
        centered={}
        if definition["kind"]=="within_singer_unpaired":
            common=set.intersection(*(set(item[1]) for item in per_class.values()))
            if not common:raise ValueError("No common singers: "+family)
            for value in per_class:
                per_singer={s:per_class[value][1][s]-torch.stack([c[1][s] for c in per_class.values()]).mean(0) for s in sorted(common)}
                centered[value]=(torch.stack(list(per_singer.values())).mean(0),per_singer)
        else:
            center=torch.stack([c[0] for c in per_class.values()]).mean(0)
            centered={value:(c[0]-center,{}) for value,c in per_class.items()}
        centroids[family]={value:item[0] for value,item in per_class.items()}
        for identifier,style in manifest["styles"].items():
            if style["family"]!=family:continue
            value=style["value"];direction,per_singer=centered[value]
            directions[identifier]=direction
            ids=definition["pools"][value]
            details[identifier]={"label":style["label"],"kind":style["kind"],"pairs":0,
                "target_clips":len(ids),"total_family_clips":sum(len(v) for v in definition["pools"].values()),
                "songs":len({manifest["clips"][i]["song"] for i in ids}),
                "singers":sorted({manifest["clips"][i]["singer"] for i in ids}),
                "per_singer_cosine":F.cosine_similarity(*list(per_singer.values())[:2],dim=0).item() if len(per_singer)>=2 else None}
    for identifier,direction in directions.items():
        assert direction.shape==(192,) and torch.isfinite(direction).all() and direction.norm()>1e-6
        details[identifier]["direction_norm"]=direction.norm().item()
    bank={"schema":1,"directions":directions,"class_centroids":centroids,"details":details,
        "manifest_sha256":sha256(RUN/"manifest.json"),"campplus_sha256":camp_hash,
        "new_training":False,"dimension":192}
    save_tensor(RUN/"style_bank.pt",bank)
    save_json(RUN/"vector_summary.json",details)
    print("已提取",len(directions),"个风格标签的候选方向",flush=True)


def synthesis(manifest,device,limit=None):
    bank=torch.load(RUN/"style_bank.pt",map_location="cpu",weights_only=True)
    assert bank["manifest_sha256"]==sha256(RUN/"manifest.json")
    parent=json.loads((PARENT/"spec.json").read_text())
    cases=[parent["cases"][0],parent["cases"][2]]
    source_files=sorted({c[k] for c in cases for k in ("source","natural_reference")})
    code=[Path(__file__),HERE/"prepare.py",ROOT/"experiments/style_vector/style_utils.py",
        ROOT/"experiments/pitch_shift/pitch_utils.py",ROOT/"my_inference.py",
        ROOT/"modules/length_regulator.py",ROOT/"modules/flow_matching.py",ROOT/"modules/diffusion_transformer.py"]
    spec={"schema":1,"cases":cases,"style_ids":list(manifest["styles"]),"alphas":list(ALPHAS),
        "steps":30,"cfg":0.7,"source_f0_fixed":True,"duration_fixed":True,"auto_octave":False,
        "main_checkpoint_sha256":sha256(CHECKPOINT),"config_sha256":sha256(CONFIG),
        "bank_sha256":sha256(RUN/"style_bank.pt"),"input_sha256":{p:sha256(ROOT/p) for p in source_files},
        "code_sha256":{str(p.relative_to(ROOT)):sha256(p) for p in code}}
    spec_path=RUN/"spec.json"
    if spec_path.exists() and json.loads(spec_path.read_text())!=spec:raise ValueError("Generation fingerprint changed")
    save_json(spec_path,spec)
    for source in code:
        dest=RUN/"code"/source.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(source.read_bytes())
    bundle=load_bundle(device)
    for case in cases:
        identifier=case["case_id"]
        source=extract(read_excerpt(ROOT/case["source"],0,case["source_seconds"]),bundle,device)
        reference=extract(read_excerpt(ROOT/case["natural_reference"],0,case["reference_seconds"]),bundle,device)
        baseline=torch.from_numpy(sf.read(PARENT/"audio"/identifier/"baseline.wav",dtype="float32")[0]).to(device)
        base_pitch=pitch(baseline,bundle);base_embed=speaker_embedding(baseline,bundle)
        base_acoustic=acoustic(baseline.cpu().numpy())
        seed=2026+int(hashlib.sha256(identifier.encode()).hexdigest()[:7],16)
        common=RUN/"audio/common"/identifier;common.mkdir(parents=True,exist_ok=True)
        for name in ("source","natural_reference","baseline"):
            shutil.copyfile(PARENT/"audio"/identifier/(name+".wav"),common/(name+".wav"))
        if not (RUN/"baseline_audit.json").exists():
            repeated=generate(source,reference,reference["style"],bundle,device,seed)
            maximum=(baseline-repeated).abs().max().item();assert maximum<=1e-5
            save_json(RUN/"baseline_audit.json",{"passed":True,"max_abs_error":maximum,"case_id":identifier})
        unchanged_f0=source["f0"].clone()
        for index,(style_id,style) in enumerate(manifest["styles"].items()):
            if limit is not None and index>=limit:break
            record_path=RUN/"records"/style_id/(identifier+".json")
            if record_path.exists():
                for row in json.loads(record_path.read_text())["records"]:
                    assert sha256(RUN/row["audio"])==row["sha256"]
                continue
            directory=RUN/"audio"/style_id/identifier;directory.mkdir(parents=True,exist_ok=True)
            records=[];contours={"baseline":base_pitch,"source":source["f0"].flatten().cpu().numpy()}
            direction=bank["directions"][style_id].reshape(1,-1).to(reference["style"])
            for alpha in ALPHAS:
                edited=inject(reference["style"],direction,alpha)
                wave=generate(source,reference,edited,bundle,device,seed)
                assert torch.equal(source["f0"],unchanged_f0)
                observed=pitch(wave,bundle);metrics=pitch_metrics(base_pitch,observed)
                vector=speaker_embedding(wave,bundle);stats=acoustic(wave.cpu().numpy())
                path=directory/f"alpha_{alpha}.wav";sf.write(path,wave.cpu().numpy(),44100,subtype="FLOAT")
                row={"style_id":style_id,"label":style["label"],"case_id":identifier,"alpha":alpha,
                    "relative_acc50":metrics["acc50"],"relative_mae_cent":metrics["mae_cent"],
                    "median_pitch_change_cent":metrics["median_bias_cent"],"voiced_coverage":metrics["voiced_coverage"],
                    "embedding_cosine_to_baseline":F.cosine_similarity(base_embed,vector).item(),
                    "direction_projection":((vector-base_embed)*direction).sum().item()/direction.square().sum().item(),
                    "input_norm_ratio":edited.norm().item()/reference["style"].norm().item(),
                    "duration_s":wave.numel()/44100,"seed":seed,**stats,
                    **{k+"_change":stats[k]-base_acoustic[k] for k in stats},
                    "audio":str(path.relative_to(RUN)),"sha256":sha256(path),"human_style_rating":"pending"}
                records.append(row);contours[f"alpha_{alpha}"]=observed
                print(style["label"],identifier,"α=",alpha,"Acc@50=",round(metrics["acc50"],3),flush=True)
            target=RUN/"contours"/style_id/(identifier+".npz");target.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(target,**contours);save_json(record_path,{"records":records})
    rows=[]
    for path in sorted((RUN/"records").rglob("*.json")):rows.extend(json.loads(path.read_text())["records"])
    with (RUN/"per_condition.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    groups=[]
    for style_id in manifest["styles"]:
        for alpha in ALPHAS:
            subset=[r for r in rows if r["style_id"]==style_id and r["alpha"]==alpha]
            if subset:
                groups.append({"style_id":style_id,"alpha":alpha,"cases":len(subset),
                    **{key:(float(np.mean([r[key] for r in subset if r[key] is not None])) if any(r[key] is not None for r in subset) else None)
                       for key in ("relative_acc50","relative_mae_cent", "embedding_cosine_to_baseline","highband_flatness_change","spectral_slope_db_oct_change")}})
    save_json(RUN/"summary.json",{"completed":len(rows),"planned":len(manifest["styles"])*len(cases)*len(ALPHAS),"groups":groups})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cuda:5")
    p.add_argument("--stage",choices=["extract","synthesize","all"],default="all")
    p.add_argument("--limit-styles",type=int)
    args=p.parse_args();torch.set_num_threads(3);device=torch.device(args.device)
    manifest=json.loads((RUN/"manifest.json").read_text())
    if args.stage in ("extract","all"):extraction(manifest,device)
    if args.stage in ("synthesize","all"):synthesis(manifest,device,args.limit_styles)


if __name__=="__main__":main()
