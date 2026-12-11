"""Make song-disjoint M4Singer splits and cache frozen-model features offline."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import time
import unicodedata

from common import (ROOT, DEFAULT_RUN, CONFIG, CHECKPOINT, digest, save_json,
                    save_torch, seed_all, load_bundle, read_audio, features)
import torch


def make_manifest(run, seed, train_per_singer, eval_per_singer):
    meta = json.loads((ROOT / "data/M4Singer/meta.json").read_text())
    candidates_all = []
    for row in meta:
        singer, song, clip = row["item_name"].split("#")
        duration = sum(row["ph_dur"])
        path = ROOT / "data/M4Singer" / f"{singer}#{song}" / f"{clip}.wav"
        if not 4 <= duration <= 25 or not path.is_file():
            continue
        song = unicodedata.normalize("NFKC", song).strip().casefold()
        candidates_all.append({
            "id": digest_text(row["item_name"])[:20], "item_name": row["item_name"],
            "singer": singer, "song": song,
            "path": str(path.relative_to(ROOT)), "duration_s": duration, "lyrics": row["txt"],
        })
    # Some singers have few songs. Retry seeded group assignments rather than
    # splitting a song to fill a singer quota.
    for salt in range(1000):
        by_singer = defaultdict(lambda: defaultdict(list))
        for row in candidates_all:
            number = int(digest_text(f"{seed}/{salt}/{row['song']}")[:8], 16) % 100
            split = "train" if number < 70 else "validation" if number < 85 else "test"
            by_singer[row["singer"]][split].append({**row, "split": split})
        if all(len(groups[s]) >= (train_per_singer if s == "train" else eval_per_singer)
               for groups in by_singer.values() for s in ("train", "validation", "test")):
            break
    else:
        raise ValueError("Cannot construct song-disjoint splits meeting per-singer quotas")
    rng = random.Random(seed)
    rows = []
    for singer in sorted(by_singer):
        for split in ("train", "validation", "test"):
            candidates = sorted(by_singer[singer][split], key=lambda r: r["id"])
            rng.shuffle(candidates)
            count = train_per_singer if split == "train" else eval_per_singer
            if len(candidates) < count:
                raise ValueError(f"Not enough {split} clips for {singer}: {len(candidates)} < {count}")
            rows.extend(candidates[:count])
    songs = {s: {r["song"] for r in rows if r["split"] == s} for s in ("train", "validation", "test")}
    assert not songs["train"] & songs["validation"]
    assert not songs["train"] & songs["test"]
    assert not songs["validation"] & songs["test"]
    spec = {
        "version": 1, "seed": seed, "train_per_singer": train_per_singer,
        "eval_per_singer": eval_per_singer, "max_seconds": 10, "split_salt": salt,
        "checkpoint_sha256": digest(CHECKPOINT), "config_sha256": digest(CONFIG),
        "note": "Song-disjoint for this adapter experiment; original checkpoint training overlap is unknown.",
    }
    save_json(run / "manifest.json", {"spec": spec, "counts": dict(Counter(r["split"] for r in rows)), "rows": rows})
    return rows, spec


def digest_text(value):
    import hashlib
    return hashlib.sha256(value.encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT_RUN)
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--train-per-singer", type=int, default=64)
    p.add_argument("--eval-per-singer", type=int, default=4)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    seed_all(a.seed)
    torch.set_num_threads(4)
    a.run.mkdir(parents=True, exist_ok=True)
    manifest = a.run / "manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        rows, spec = saved["rows"], saved["spec"]
        if (spec["seed"], spec["train_per_singer"], spec["eval_per_singer"]) != (a.seed, a.train_per_singer, a.eval_per_singer):
            raise ValueError("Use a separate run directory for a different split")
        if spec["checkpoint_sha256"] != digest(CHECKPOINT) or spec["config_sha256"] != digest(CONFIG):
            raise ValueError("Base checkpoint/config changed")
    else:
        rows, spec = make_manifest(a.run, a.seed, a.train_per_singer, a.eval_per_singer)
    pending = [r for r in rows if not (a.run / "features" / (r["id"] + ".pt")).exists()]
    if a.limit:
        pending = pending[:a.limit]
    print(f"Manifest: {dict(Counter(r['split'] for r in rows))}; pending selected: {len(pending)}", flush=True)
    start = time.monotonic()
    if pending:
        device = torch.device(a.device)
        print(f"Loading frozen feature models on {device}", flush=True)
        bundle = load_bundle(device)
        for i, row in enumerate(pending):
            path = ROOT / row["path"]
            wave = read_audio(path, max_seconds=spec["max_seconds"])
            feat = features(wave, bundle, device)
            feat["source_sha256"] = digest(path)
            feat["item_name"] = row["item_name"]
            save_torch(a.run / "features" / (row["id"] + ".pt"), feat)
            if (i + 1) % 10 == 0 or i == 0 or i + 1 == len(pending):
                elapsed = time.monotonic() - start
                print(f"[{i+1}/{len(pending)}] {row['split']}/{row['item_name']}; elapsed={elapsed:.1f}s", flush=True)
    stats = []
    missing = 0
    seconds = Counter()
    for row in rows:
        path = a.run / "features" / (row["id"] + ".pt")
        if not path.exists():
            missing += 1
            continue
        feat = torch.load(path, map_location="cpu", weights_only=True)
        seconds[row["split"]] += len(feat["wave"]) / 44100
        if row["split"] == "train":
            e = feat["energy"]
            stats.append(e[e > e.max() - 40])
    if stats:
        energy = torch.cat(stats)
        save_json(a.run / "normalization.json", {
            "energy_mean": energy.mean().item(), "energy_std": energy.std().item(),
            "statistics_split": "train", "cached_audio_seconds": dict(seconds),
            "missing_features": missing, "preparation_seconds": time.monotonic() - start,
        })
    print(f"Prepared: {len(rows)-missing}/{len(rows)}; audio seconds={dict(seconds)}", flush=True)


if __name__ == "__main__":
    main()
