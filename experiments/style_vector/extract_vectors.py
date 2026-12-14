"""Extract paired CAMPPlus candidate style directions without training."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from style_utils import RUN, ROOT, acoustic, embedding, read_excerpt, save_json, sha256
import numpy as np
import soundfile as sf
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(3)
    device = torch.device(args.device)
    manifest = json.loads((RUN / "manifest.json").read_text())
    from modules.campplus.DTDNN import CAMPPlus
    from hf_utils import load_custom_model_from_hf
    checkpoint = load_custom_model_from_hf("funasr/campplus", "campplus_cn_common.bin", None)
    camp = CAMPPlus(feat_dim=80, embedding_size=192)
    camp.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    camp.eval().to(device).requires_grad_(False)
    rows, embeddings = [], {}
    for index, pair in enumerate(manifest["rows"], 1):
        pair_embeddings = {}
        # All paired recordings are <=15 s and contain the same complete lyrics.
        for role in ("control", "breathy"):
            item = pair[role]
            path = ROOT / item["path"]
            assert sha256(path) == item["sha256"]
            wave = read_excerpt(path, 0, sf.info(path).duration)
            vector = embedding(wave, camp, device)
            pair_embeddings[role] = vector
            stats = acoustic(wave.numpy())
            row = {"pair_id": pair["id"], "singer": pair["singer"], "song": pair["song"],
                   "split": pair["split"], "role": role, "breathy_annotation_ratio": item["breathy_ratio"],
                   "embedding_norm": vector.norm().item(), **stats}
            rows.append(row)
        embeddings[pair["id"]] = pair_embeddings
        print(f"[{index}/{len(manifest['rows'])}] {pair['singer']} {pair['song']} {pair['id']}", flush=True)
    by_song = defaultdict(list)
    for pair in manifest["rows"]:
        if pair["split"] == "extraction":
            e = embeddings[pair["id"]]
            by_song[(pair["singer"], pair["song"])].append(e["breathy"]-e["control"])
    by_singer = defaultdict(list)
    for (singer, _), differences in by_song.items():
        by_singer[singer].append(torch.stack(differences).mean(0))
    per_singer = {s: torch.stack(v).mean(0) for s, v in by_singer.items()}
    direction = torch.stack(list(per_singer.values())).mean(0)
    leave_singer_out = {s: torch.stack([v for other, v in per_singer.items() if other != s]).mean(0)
                        for s in per_singer}
    output = {"version": 1, "dimension": 192, "direction": direction,
              "per_singer": per_singer, "leave_singer_out": leave_singer_out,
              "embeddings": embeddings, "manifest_sha256": sha256(RUN/"manifest.json"),
              "campplus_sha256": sha256(checkpoint), "dataset_revision": manifest["revision"],
              "definition": "mean_singer(mean_song(mean_pair(E(breathy)-E(control))))"}
    torch.save(output, RUN / "style_vectors.pt")
    with (RUN / "reference_features.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    song_vectors = torch.stack([torch.stack(v).mean(0) for v in by_song.values()])
    alignment = torch.nn.functional.cosine_similarity(song_vectors, direction[None])
    singer_vectors = list(per_singer.values())
    save_json(RUN / "vector_summary.json", {"dimension": 192, "extraction_pairs": sum(p["split"]=="extraction" for p in manifest["rows"]),
        "test_pairs": sum(p["split"]=="test" for p in manifest["rows"]),
        "singers": list(per_singer), "extraction_songs": len(by_song), "direction_norm": direction.norm().item(),
        "per_singer_direction_norm": {s: v.norm().item() for s, v in per_singer.items()},
        "between_singer_direction_cosine": torch.nn.functional.cosine_similarity(singer_vectors[0], singer_vectors[1], dim=0).item(),
        "song_direction_cosine_to_global": alignment.tolist(),
        "mean_song_direction_cosine_to_global": alignment.mean().item(),
        "held_out_songs_used_for_direction": False, "new_training": False,
        "interpretation": "CAMPPlus is a speaker encoder; these are candidate technique directions, not proven disentangled style vectors."})
    print("风格候选向量已保存：", RUN / "style_vectors.pt", flush=True)


if __name__ == "__main__":
    main()
