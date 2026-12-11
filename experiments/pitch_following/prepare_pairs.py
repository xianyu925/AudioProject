"""
脚本分四部分：
1. 路径、目标参考和清单字段
2. 扫描并检查完整源录音
3. 生成80个配对
4. 保存CSV、实验协议和命令行入口
"""

import argparse
import csv
from pathlib import Path

# 文件位置：
# AudioProject/experiments/pitch_following/prepare_pairs.py
SCRIPT_DIR= Path(__file__).expanduser().resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

DEFAULT_DATASET_ROOT = PROJECT_ROOT / "data/NUS-48E/nus-smc-corpus_48"

# 不同实验使用不同目录，避免覆盖已有清单
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs/nus48e_full"

# 每位目标歌手固定使用一份参考录音
# 此处只指定文件，后续推理时明确实际使用的参考范围
TARGET_SONGS = {"ADIZ": "01", "JLEE": "05"}

EXPECTED_SOURCE_SINGERS = 10
EXPECTED_RECORDINGS_PER_SINGER = 4
EXPECTED_PAIRS = EXPECTED_SOURCE_SINGERS * EXPECTED_RECORDINGS_PER_SINGER * len(TARGET_SONGS)

# 每行对应一个完整源录音与一个目标参考的配对
PAIR_FIELDS = ["pair_id", "source_singer", "source_song", "source_wav", "target_singer", "reference_song", "reference_wav"]


def check_wav_file(path: Path):
    """检查文件存在且非空，返回绝对路径"""
    path = path.expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(f"音频文件不存在：{path}")
    if path.stat().st_size == 0:
        raise ValueError(f"音频文件为空：{path}")

    return str(path)


def collect_target_references(dataset_root: Path) -> list[dict]:
    """为每位歌手固定一份参考录音"""
    dataset_root = dataset_root.expanduser().resolve()

    if not dataset_root.is_dir():
        raise FileNotFoundError(f"数据集目录不存在：{dataset_root}")

    references = []

    for singer, song in TARGET_SONGS.items():
        wav_path = dataset_root/singer/"sing"/f"{song}.wav"
        references.append({
            "target_singer": singer,
            "reference_song": song,
            "reference_wav": check_wav_file(wav_path),
        })

    return references


def collect_source_recordings(dataset_root: Path) -> list[dict]:
    """扫描其余歌手的全部sing录音，保留完整音频"""
    dataset_root = dataset_root.expanduser().resolve()

    if not dataset_root.is_dir():
        raise FileNotFoundError(f"数据集目录不存在：{dataset_root}")

    source_dirs = sorted(path for path in dataset_root.iterdir() 
                         if path.is_dir() and (path/"sing").is_dir() and path.name not in TARGET_SONGS)

    if len(source_dirs) != EXPECTED_SOURCE_SINGERS:
        raise ValueError(f"预期 {EXPECTED_SOURCE_SINGERS} 位源歌手，但找到 {len(source_dirs)} 位：{[d.name for d in source_dirs]}")

    recordings = []

    for singer_dir in source_dirs:
        wav_paths = sorted((singer_dir/"sing").glob("*.wav"))

        if len(wav_paths) != EXPECTED_RECORDINGS_PER_SINGER:
            raise ValueError(f"预期 {EXPECTED_RECORDINGS_PER_SINGER} 个录音，但在 {singer_dir.name}/sing 中找到 {len(wav_paths)} 个：{[p.name for p in wav_paths]}")

        for wav_path in wav_paths:
            recordings.append({
                "source_singer": singer_dir.name,
                "source_song": wav_path.stem,
                "source_wav": check_wav_file(wav_path),
            })

    return recordings


def build_pairs(source_recordings: list[dict], target_references: list[dict]) -> list[dict]:
    """生成完整源录音与目标参考的配对"""
    pairs = []

    for source in source_recordings:
        for target in target_references:
            source_singer = source["source_singer"]
            target_singer = target["target_singer"]

            pairs.append({
                "pair_id": (f"{source_singer}_{source['source_song']}_to_{target_singer}"),
                "source_singer": source_singer,
                "source_song": source["source_song"],
                "source_wav": source["source_wav"],
                "target_singer": target_singer,
                "reference_song": target["reference_song"],
                "reference_wav": target["reference_wav"],
            })

    pairs.sort(key=lambda row: row["pair_id"])
    return pairs
    
def save_manifest(pairs: list[dict], source_recordings: list[dict], target_references: list[dict], dataset_root: Path, output_dir: Path) -> None:
    """保存配对清单"""
    output_dir = output_dir.expanduser().resolve()

    output_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = output_dir/"pairs.csv"
    protocol_path = output_dir/"protocol.json"

    with pairs_path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=PAIR_FIELDS)
        writer.writeheader()
        writer.writerows(pairs)

    print(f"转换配对：{len(pairs)} 个")
    print(f"配对清单：{pairs_path}")
    print(f"前四个配对")
    for pair in pairs[:4]:
        print(f"{pair['pair_id']}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 NUS-48E 完整源录音的音高跟随评估配对清单")
    parser.add_argument("--dataset_root", type=Path, default=DEFAULT_DATASET_ROOT, help="NUS-48E 数据集根目录")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="保存本次实验清单的目录")
    args = parser.parse_args()

    references = collect_target_references(args.dataset_root)
    sources = collect_source_recordings(args.dataset_root)
    pairs = build_pairs(sources, references)

    save_manifest(pairs, sources, references, args.dataset_root, args.output_dir)

if __name__ == "__main__":
    main()
    
    