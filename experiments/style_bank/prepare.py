"""Select small, song-disjoint GTSinger subsets for six techniques and global labels."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.style_vector.prepare import Remote, DATA, digest, save_json

HERE=Path(__file__).resolve().parent
RUN=HERE/"outputs/gtsinger_styles_v1"
SINGERS=("ZH-Alto-1","ZH-Tenor-1")
TECHNIQUES={"mix":("混声","Mixed_Voice_and_Falsetto","Mixed_Voice_Group"),
    "falsetto":("假声","Mixed_Voice_and_Falsetto","Falsetto_Group"),
    "breathy":("气声","Breathy","Breathy_Group"),
    "pharyngeal":("咽音","Pharyngeal","Pharyngeal_Group"),
    "vibrato":("颤音","Vibrato","Vibrato_Group"),
    "glissando":("滑音","Glissando","Glissando_Group")}
FAMILIES={"emotion":("情绪",{"happy":"快乐","sad":"悲伤"}),
    "pace":("速度",{"slow":"慢速","moderate":"中速","fast":"快速"}),
    "range":("音区",{"low":"低音区","medium":"中音区","high":"高音区"}),
    "singing_method":("演唱方式",{"pop":"流行唱法","bel canto":"美声唱法"})}


def split(song):
    return "test" if int(hashlib.sha256(song.encode()).hexdigest(),16)%5==0 else "extraction"


def collect_metadata():
    path=DATA/"processed/All/metadata.json"
    if not path.exists():
        raise FileNotFoundError("Prepare data/GTSinger/processed/All/metadata.json first")
    raw=json.loads(path.read_text())
    clips={}
    invalid_labels=defaultdict(int)
    for item in raw:
        parts=item["item_name"].split("#")
        language,singer,folder,song,group=parts[:5]
        duration=sum(item["ph_durs"])
        if not 3 <= duration <= 20:
            continue
        identifier=hashlib.sha256(item["item_name"].encode()).hexdigest()[:20]
        labels={k:item[k].strip().lower() for k in FAMILIES}
        for key in FAMILIES:
            if labels[key] not in FAMILIES[key][1]:
                invalid_labels[key+":"+labels[key]]+=1
        ratios={}
        for key in TECHNIQUES:
            flags=item[key+"_tech"]
            ratios[key]=sum(d*int(v) for d,v in zip(item["ph_durs"],flags))/duration
        text="".join(w.strip().lower() for w in item["txt"] if not w.startswith("<"))
        clips[identifier]={"id":identifier,"item_name":item["item_name"],"path":"data/GTSinger/"+item["wav_fn"],
            "singer":singer,"language":language,"folder":folder,"song":song,"group":group,
            "lyrics":text,"duration_s":duration,"split":split(song),"labels":labels,"ratios":ratios}
    return clips,invalid_labels,digest(path)


def choose_rows(rows,n_songs=3,n_clips=2):
    songs=defaultdict(list)
    for row in sorted(rows,key=lambda r:(r["song"],r["folder"],r["item_name"])):
        if not any(c["lyrics"]==row["lyrics"] for c in songs[row["song"]]):
            songs[row["song"]].append(row)
    return [r for song in sorted(songs)[:n_songs] for r in songs[song][:n_clips]]


def select(clips):
    styles={};families={};needed=set()
    # Paired technique minus control, matched within singer/song/lyrics.
    for technique,(label,folder,group) in TECHNIQUES.items():
        pool=[c for c in clips.values() if c["singer"] in SINGERS and c["folder"]==folder]
        controls=defaultdict(list)
        for c in pool:
            if c["group"]=="Control_Group":
                controls[(c["singer"],c["song"],c["lyrics"])].append(c)
        candidates=[]
        threshold=0.2 if technique in ("vibrato","glissando") else 0.6
        for positive in pool:
            if positive["group"]!=group or positive["ratios"][technique]<threshold:
                continue
            matches=controls.get((positive["singer"],positive["song"],positive["lyrics"]),[])
            matches=[c for c in matches if c["ratios"][technique]<=0.15 and positive["ratios"][technique]-c["ratios"][technique]>=0.15]
            if matches:
                negative=sorted(matches,key=lambda c:c["item_name"])[0]
                candidates.append({"positive":positive["id"],"negative":negative["id"],
                    "song":positive["song"],"singer":positive["singer"],"split":positive["split"]})
        selected=[]
        for singer in SINGERS:
            by_song=defaultdict(list)
            for pair in sorted(candidates,key=lambda p:clips[p["positive"]]["item_name"]):
                if pair["split"]=="extraction" and pair["singer"]==singer:
                    by_song[pair["song"]].append(pair)
            for song in sorted(by_song)[:3]:
                selected.extend(by_song[song][:3])
        test=sorted([p for p in candidates if p["split"]=="test"],key=lambda p:clips[p["positive"]]["item_name"])
        if not selected or not test:
            raise ValueError("No extraction/held-out technique pairs: "+technique)
        style={"id":"tech_"+technique,"label":label,"family":"technique","kind":"paired",
            "pairs":selected,"example_positive":test[0]["positive"],"example_negative":test[0]["negative"],
            "baseline":"同歌手、同歌曲、同歌词的自然演唱","threshold":threshold}
        styles[style["id"]]=style
        for p in selected+test[:1]:needed.update((p["positive"],p["negative"]))
    # Global labels: natural controls, with singer/song balancing.
    controls=[c for c in clips.values() if c["group"]=="Control_Group"]
    for family,(family_label,labels) in FAMILIES.items():
        if family=="singing_method":
            singer_groups={"pop":list(SINGERS),"bel canto":["DE-Soprano-1","DE-Tenor-1"]}
        else:
            singer_groups={label:list(SINGERS) for label in labels}
        pools={}
        for value in labels:
            selected=[]
            for singer in singer_groups[value]:
                eligible=[c for c in controls if c["singer"]==singer and c["split"]=="extraction" and c["labels"][family]==value]
                selected.extend(choose_rows(eligible,3,2))
            if not selected:
                raise ValueError("No global-label extraction clips: "+family+"/"+value)
            pools[value]=[c["id"] for c in selected];needed.update(pools[value])
        families[family]={"label":family_label,"pools":pools,
            "kind":"between_singer_confounded" if family=="singing_method" else "within_singer_unpaired",
            "definition":"class centroid minus equal-class centroid; equal song and singer weights"}
        for value,label in labels.items():
            examples=[c for c in controls if c["singer"] in singer_groups[value] and c["split"]=="test" and c["labels"][family]==value]
            if not examples:raise ValueError("No held-out example for "+family+"/"+value)
            positive=choose_rows(examples,1,1)[0]
            other=next(v for v in labels if v!=value)
            negatives=[c for c in controls if c["singer"] in singer_groups[other] and c["split"]=="test" and c["labels"][family]==other]
            negative=choose_rows(negatives,1,1)[0]
            identifier=family+"_"+value.replace(" ","_")
            styles[identifier]={"id":identifier,"label":label,"family":family,
                "value":value,"kind":families[family]["kind"],"example_positive":positive["id"],
                "example_negative":negative["id"],"baseline":"该维度各类别中心的等权平均"}
            needed.update((positive["id"],negative["id"]))
    selected_clips={k:clips[k] for k in sorted(needed)}
    extraction_ids={i for s in styles.values() if s["kind"]=="paired" for p in s["pairs"] for i in (p["positive"],p["negative"])}
    extraction_ids.update(i for f in families.values() for ids in f["pools"].values() for i in ids)
    for i,c in selected_clips.items():c["used_for_extraction"]=i in extraction_ids
    assert all(c["split"]=="extraction" for c in selected_clips.values() if c["used_for_extraction"])
    return styles,families,selected_clips


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--select-only",action="store_true")
    args=p.parse_args()
    clips,invalid,metadata_hash=collect_metadata()
    styles,families,chosen=select(clips)
    inventory={"styles":{k:{"label":s["label"],"kind":s["kind"],"pairs":len(s.get("pairs",[]))} for k,s in styles.items()},
        "clips":len(chosen),"invalid_global_labels":dict(invalid),"whole_corpus_download":False}
    save_json(RUN/"selection.json",inventory)
    print(json.dumps(inventory,ensure_ascii=False,indent=2),flush=True)
    if args.select_only:return
    remote=Remote("https://www.modelscope.cn")
    paths={str(Path(c["path"]).relative_to("data/GTSinger")) for c in chosen.values()}
    parents=sorted({str(Path(path).parent.parent) for path in paths})
    files={}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for tree in pool.map(lambda path:remote.tree(path,recursive=True),parents):
            files.update({r["path"]:r for r in tree if r["type"]=="file"})
        missing=paths-files.keys()
        if missing:
            unavailable={i for i,c in chosen.items() if str(Path(c["path"]).relative_to("data/GTSinger")) in missing}
            required={i for s in styles.values() for i in (s["example_positive"],s["example_negative"])}
            required.update(i for s in styles.values() if s["kind"]=="paired" for pair in s["pairs"] for i in (pair["positive"],pair["negative"]))
            if unavailable&required:raise ValueError("Missing required paired/example WAVs: "+str(sorted(missing)))
            for f in families.values():
                for value in f["pools"]:f["pools"][value]=[i for i in f["pools"][value] if i not in unavailable]
            chosen={i:c for i,c in chosen.items() if i not in unavailable}
            paths-=missing
            print("剔除标注中不存在的音频：",sorted(missing),flush=True)
        for index,path in enumerate(pool.map(remote.download,[files[p] for p in sorted(paths)]),1):
            if index%10==0 or index==len(paths):print(f"音频 {index}/{len(paths)}",flush=True)
    import soundfile as sf
    for c in chosen.values():
        path=ROOT/c["path"];c["sha256"]=digest(path)
        info=sf.info(path)
        assert info.samplerate==48000 and info.duration>2
        c["audio_duration_s"]=info.duration
    save_json(RUN/"manifest.json",{"schema":1,"dataset":"GTSinger/GTSinger","revision":remote.revision,
        "metadata_sha256":metadata_hash,"styles":styles,"families":families,"clips":chosen,
        "invalid_labels_excluded_from_emotion":dict(invalid),"missing_metadata_paths_excluded":sorted(missing),
        "license":"CC-BY-NC-SA-4.0"})
    print("清单：",RUN/"manifest.json",flush=True)


if __name__=="__main__":main()
