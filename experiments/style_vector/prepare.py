"""Download a pinned, paired GTSinger breathy subset; split globally by song."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import quote
from urllib.parse import urlencode

import requests
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
REVISION = "4426c862beed558b7e1cb8a4dce7e8c0c83bb208"
DATA = ROOT / "data/GTSinger"
RUN = HERE / "outputs/gtsinger_breathy_v1"
SINGERS = ("ZH-Alto-1", "ZH-Tenor-1")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class Remote:
    def __init__(self, endpoint):
        self.endpoint = endpoint.rstrip("/")
        self.modelscope = "modelscope.cn" in self.endpoint
        self.revision = "9034321e" if self.modelscope else REVISION
        self.cache = DATA / ".metadata" / self.revision

    def get(self, url):
        for attempt in range(4):
            try:
                # Use the selected public endpoint directly, without machine-specific proxies.
                with requests.Session() as session:
                    session.trust_env = False
                    response = session.get(url, timeout=(15, 60))
                    response.raise_for_status()
                    return response
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(1 + attempt)

    def tree(self, path, recursive=False):
        cache_path = self.cache / (hashlib.sha256((path+str(recursive)).encode()).hexdigest()+".json")
        if cache_path.exists():
            return json.loads(cache_path.read_text())
        if self.modelscope:
            rows, page = [], 1
            while True:
                params = {"Revision": self.revision, "Root": path, "Recursive": str(recursive).lower(), "PageSize": 1000, "PageNumber": page}
                url = self.endpoint + "/api/v1/datasets/AI-ModelScope/GTSinger/repo/tree?" + urlencode(params)
                data = self.get(url).json()
                if data.get("Code") != 200:
                    raise ValueError(str(data))
                batch = data["Data"]["Files"]
                rows.extend({"type": "directory" if r["Type"]=="tree" else "file", "path": r["Path"],
                    "size": r["Size"], "lfs": {"oid": r["Sha256"]} if r.get("Sha256") else {},
                    "source_revision": r.get("Revision")} for r in batch)
                if not batch or len(rows) >= data["Data"].get("TotalCount", data.get("TotalCount", len(rows))):
                    break
                page += 1
            save_json(cache_path, rows)
            return rows
        url = (self.endpoint + "/api/datasets/GTSinger/GTSinger/tree/" + REVISION
               + "/" + quote(path, safe="/") + "?limit=1000&recursive=" + str(recursive).lower())
        rows = []
        while url:
            response = self.get(url)
            rows.extend(response.json())
            url = response.links.get("next", {}).get("url")
        save_json(cache_path, rows)
        return rows

    def download(self, row):
        path = DATA / row["path"]
        expected = row.get("lfs", {}).get("oid")
        if path.exists() and path.stat().st_size == row["size"]:
            if not expected or digest(path) == expected:
                return path
        if self.modelscope:
            url = self.endpoint + "/api/v1/datasets/AI-ModelScope/GTSinger/repo?" + urlencode({"Revision": self.revision, "FilePath": row["path"]})
        else:
            url = self.endpoint + "/datasets/GTSinger/GTSinger/resolve/" + REVISION + "/" + quote(row["path"], safe="/")
        response = self.get(url)
        if len(response.content) != row["size"]:
            raise ValueError("Incorrect download size: " + row["path"])
        if expected and hashlib.sha256(response.content).hexdigest() != expected:
            raise ValueError("Incorrect LFS SHA256: " + row["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        temporary.write_bytes(response.content)
        temporary.replace(path)
        return path


def annotation(path):
    words = json.loads(path.read_text())
    lyrics = "".join(w["word"] for w in words if not w["word"].startswith("<"))
    positive = total = 0.0
    notes = []
    for word in words:
        if word["word"].startswith("<"):
            continue
        notes.extend(n for n in word["note"] if n > 0)
        for start, end, flag in zip(word["ph_start"], word["ph_end"], word["breathy"]):
            duration = max(0, end-start)
            total += duration
            positive += duration * (str(flag) == "1")
    return {"lyrics": lyrics, "breathy_ratio": positive / total if total else 0,
            "duration_s": max(w["end_time"] for w in words),
            "score_notes": notes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="https://www.modelscope.cn")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    remote = Remote(args.endpoint)
    songs = []
    for singer in SINGERS:
        parent = f"Chinese/{singer}/Breathy"
        listing = remote.tree(parent)
        names = sorted(Path(r["path"]).name for r in listing if r["type"] == "directory")
        # The same song title always has the same split, including across singers.
        test = [s for s in names if int(hashlib.sha256(s.encode()).hexdigest(), 16) % 5 == 0][:2]
        extraction = [s for s in names if int(hashlib.sha256(s.encode()).hexdigest(), 16) % 5 != 0][:3]
        if len(test) < 2 or len(extraction) < 3:
            raise ValueError(f"Insufficient disjoint songs: {singer}")
        for split, titles in (("extraction", extraction), ("test", test)):
            for title in titles:
                songs.append({"singer": singer, "song": title, "split": split,
                              "path": parent + "/" + title})
    save_json(RUN / "selection.json", {"revision": remote.revision, "songs": songs})
    print("歌曲划分：", [(s["singer"], s["song"], s["split"]) for s in songs], flush=True)
    rows = []
    downloaded = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for song in songs:
            tree = remote.tree(song["path"], recursive=True)
            files = {r["path"]: r for r in tree if r["type"] == "file"}
            groups = {}
            for group in ("Control_Group", "Breathy_Group"):
                annotations = sorted(r for r in files if f"/{group}/" in r and r.endswith(".json"))[:10]
                paths = list(pool.map(remote.download, [files[p] for p in annotations]))
                groups[group] = [(p, annotation(p)) for p in paths]
            control_by_text = {}
            for path, ann in groups["Control_Group"]:
                control_by_text.setdefault(ann["lyrics"], []).append((path, ann))
            pairs = []
            used_control = set()
            for breathy_path, breathy_ann in groups["Breathy_Group"]:
                if breathy_ann["breathy_ratio"] < 0.6:
                    continue
                for control_path, control_ann in control_by_text.get(breathy_ann["lyrics"], []):
                    if control_path in used_control:
                        continue
                    if control_ann["breathy_ratio"] > 0.15:
                        continue
                    if not all(3 <= a["duration_s"] <= 15 for a in (control_ann, breathy_ann)):
                        continue
                    pair = {"id": f"{song['singer']}_{hashlib.sha256(song['song'].encode()).hexdigest()[:8]}_{control_path.stem}",
                            "singer": song["singer"], "song": song["song"], "split": song["split"],
                            "lyrics": control_ann["lyrics"]}
                    for role, path, ann in (("control", control_path, control_ann), ("breathy", breathy_path, breathy_ann)):
                        wav = path.with_suffix(".wav")
                        relative = str(wav.relative_to(DATA))
                        if relative not in files:
                            raise ValueError("Missing WAV: " + relative)
                        downloaded[relative] = files[relative]
                        pair[role] = {"path": str(wav.relative_to(ROOT)), "annotation": str(path.relative_to(ROOT)), **ann}
                    pairs.append(pair)
                    used_control.add(control_path)
                    break
            pairs = pairs[:3 if song["split"] == "extraction" else 1]
            if not pairs:
                raise ValueError("No lyric-matched style pairs: " + song["path"])
            rows.extend(pairs)
            print(song["singer"], song["song"], song["split"], len(pairs), "配对", flush=True)
        # Only fetch WAVs for selected pairs, rather than the full corpus.
        selected_files = {r[role]["path"].removeprefix("data/GTSinger/") for r in rows for role in ("control", "breathy")}
        for index, path in enumerate(pool.map(remote.download, [downloaded[p] for p in sorted(selected_files)]), 1):
            print(f"[{index}/{len(selected_files)}] {path.relative_to(DATA)}", flush=True)
    for row in rows:
        for role in ("control", "breathy"):
            path = ROOT / row[role]["path"]
            info = sf.info(path)
            if info.duration < 3 or info.samplerate != 48000:
                raise ValueError("Unexpected audio format: " + str(path))
            row[role]["sha256"] = digest(path)
            row[role]["audio_duration_s"] = info.duration
    extraction_songs = {r["song"] for r in rows if r["split"] == "extraction"}
    assert not extraction_songs & {r["song"] for r in rows if r["split"] == "test"}
    license_path = DATA / "dataset_license.md"
    if remote.modelscope:
        license_url = args.endpoint + "/api/v1/datasets/AI-ModelScope/GTSinger/repo?" + urlencode({"Revision": remote.revision, "FilePath": "dataset_license.md"})
    else:
        license_url = args.endpoint + "/datasets/GTSinger/GTSinger/resolve/" + REVISION + "/dataset_license.md"
    license_path.write_text(remote.get(license_url).text)
    manifest = {"dataset": "GTSinger/GTSinger", "revision": remote.revision,
        "download_repo": "AI-ModelScope/GTSinger" if remote.modelscope else "GTSinger/GTSinger",
        "url": "https://huggingface.co/datasets/GTSinger/GTSinger", "license": "CC-BY-NC-SA-4.0",
        "download_endpoint": args.endpoint, "target_technique": "breathy", "rows": rows}
    save_json(RUN / "manifest.json", manifest)
    print(f"完成：{len(rows)} 配对；清单：{RUN / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
