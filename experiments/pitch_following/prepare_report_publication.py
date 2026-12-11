"""生成可提交到仓库的报告、图片和完整试听音频。"""

import argparse
import hashlib
import html
import json
from pathlib import Path
import re
import shutil
import subprocess

import markdown
import soundfile as sf


PROJECT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).resolve().parent / "experiment_report.md"
DESTINATION = PROJECT / "docs/pitch-following"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages-url", help="已确认的在线报告地址")
    args = parser.parse_args()
    original = SOURCE.read_text(encoding="utf-8")
    source_hash = digest(SOURCE)
    text = original
    DESTINATION.mkdir(parents=True, exist_ok=True)
    metadata = {"source_report": str(SOURCE.relative_to(PROJECT)), "source_report_sha256": source_hash,
                "figures": [], "audio": []}

    images = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", original)
    for reference in sorted(set(images)):
        source = (SOURCE.parent / reference).resolve()
        if not source.is_file():
            raise ValueError(f"图片不存在：{reference}")
        target = DESTINATION / "figures" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        text = text.replace(f"]({reference})", f"](figures/{source.name})")
        if source.with_suffix(".svg").is_file():
            shutil.copy2(source.with_suffix(".svg"), target.with_suffix(".svg"))
        metadata["figures"].append({"path": str(target.relative_to(DESTINATION)), "sha256": digest(target)})

    previous = DESTINATION / "media_manifest.json"
    previous_audio = {row["wav"]: row for row in json.loads(previous.read_text())["audio"]} if previous.is_file() else {}
    players = list(re.finditer(r'<audio\b[^>]*\bsrc="([^"]+)"[^>]*></audio>', original))
    if len(players) != 6:
        raise ValueError("当前报告应有六个音频播放器")
    for index, player in enumerate(players, 1):
        source = (SOURCE.parent / player.group(1)).resolve()
        label_match = re.search(r'aria-label="([^"]+)"', player.group(0))
        label = label_match.group(1) if label_match else source.stem
        if "/sing/" in source.as_posix():
            name = f"{source.parent.parent.name}_{source.stem}_source"
            role = "source"
        else:
            name = f"{source.parent.name}_converted"
            role = "converted"
        wav = DESTINATION / "audio/wav" / f"{name}.wav"
        mp3 = DESTINATION / "audio/mp3" / f"{name}.mp3"
        wav.parent.mkdir(parents=True, exist_ok=True)
        mp3.parent.mkdir(parents=True, exist_ok=True)
        source_digest = digest(source)
        wav_relative, mp3_relative = str(wav.relative_to(DESTINATION)), str(mp3.relative_to(DESTINATION))
        cached = previous_audio.get(wav_relative, {})
        if not wav.exists() or digest(wav) != source_digest:
            shutil.copy2(source, wav)
        if not mp3.exists() or cached.get("source_sha256") != source_digest or cached.get("mp3_sha256") != digest(mp3):
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
                            "-map_metadata", "-1", "-vn", "-codec:a", "libmp3lame", "-q:a", "2", str(mp3)], check=True)
        info = sf.info(source)
        if digest(wav) != source_digest:
            raise ValueError(f"WAV 复制校验失败：{name}")
        replacement = (
            f'<audio id="audio-{index}" controls preload="metadata" aria-label="{html.escape(label, quote=True)}">\n'
            f'  <source src="{mp3_relative}" type="audio/mpeg">\n'
            f'  <source src="{wav_relative}" type="audio/wav">\n'
            '</audio>\n\n'
            f'[下载原始 WAV]({wav_relative}) · [打开 MP3 试听副本]({mp3_relative})'
        )
        text = text.replace(player.group(0), replacement, 1)
        metadata["audio"].append({"label": label, "role": role, "source": str(source.relative_to(PROJECT)),
                                  "source_sha256": source_digest, "wav": wav_relative, "wav_sha256": digest(wav),
                                  "mp3": mp3_relative, "mp3_sha256": digest(mp3),
                                  "duration_s": info.duration, "sample_rate": info.samplerate,
                                  "channels": info.channels, "original_subtype": info.subtype})
        print(f"已准备：{name}，{info.duration:.2f} 秒", flush=True)

    preview_note = "在线播放使用完整录音的 MP3 试听副本；每个播放器下方提供原始 WAV 下载。"
    github_note = "GitHub 文档页可点击各段音频的文件链接；带播放器的版本为本目录的 `index.html`。"
    if args.pages_url:
        github_note = f"**[打开在线报告与音频播放器]({args.pages_url})**"
    (DESTINATION / "README.md").write_text(github_note + "\n\n" + preview_note + "\n\n" + text, encoding="utf-8")
    content = markdown.markdown(text, extensions=["tables", "fenced_code", "toc", "sane_lists"])
    document = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>YingMusic-SVC 清唱转换评估实验报告</title>
<style>
body{margin:0;background:#f3f6fa;color:#172033;font:16px/1.8 system-ui,-apple-system,"Noto Sans CJK SC",sans-serif}
main{max-width:1080px;margin:28px auto;padding:32px 40px;background:#fff;border:1px solid #e0e6ed;border-radius:12px}
h1{font-size:1.9rem;line-height:1.4}h2{margin-top:2.1em;border-bottom:1px solid #e2e8f0;padding-bottom:.25em}h3{margin-top:1.8em}
a{color:#1759b6}img{max-width:100%;height:auto;display:block;margin:22px auto}audio{display:block;width:100%;max-width:720px;margin:8px 0 12px}
table{display:block;max-width:100%;overflow-x:auto;border-collapse:collapse;margin:20px 0;font-size:.95rem}
th,td{border:1px solid #d5dde6;padding:8px 12px;text-align:left}th{background:#edf3fa}
code{background:#eef2f7;padding:.1em .3em;border-radius:3px;font-size:.9em;overflow-wrap:anywhere}pre{overflow:auto;background:#eef2f7;padding:16px}
blockquote{border-left:4px solid #b7c9de;margin-left:0;padding-left:18px;color:#526174}.note{background:#edf5ff;padding:12px 18px;border-radius:8px}
@media(max-width:700px){main{margin:0;padding:20px 16px;border:0;border-radius:0}h1{font-size:1.5rem}th,td{padding:6px 9px}}
</style></head><body><main><p class="note">__NOTE__</p>__CONTENT__
<p><a href="README.md">Markdown 版本</a> · <a href="media_manifest.json">媒体文件校验清单</a></p>
</main></body></html>"""
    document = document.replace("__NOTE__", html.escape(preview_note)).replace("__CONTENT__", content)
    (DESTINATION / "index.html").write_text(document, encoding="utf-8")
    (DESTINATION / "media_manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(PROJECT / "data/NUS-48E/nus-smc-corpus_48/README.txt", DESTINATION / "audio/NUS-48E-README.txt")
    (DESTINATION / "audio/README.md").write_text(
        "# 试听音频\n\n源录音来自 NUS-48E，原语料说明及引用要求见 [NUS-48E-README.txt](NUS-48E-README.txt)。"
        "源录音按原语料说明用于研究用途；转换录音由本次 YingMusic-SVC 实验生成。\n\n"
        "`wav/` 保存报告对应的完整原始文件，SHA256 见上级目录的媒体清单。"
        "`mp3/` 是相同完整录音的在线播放副本，不参与指标计算。\n", encoding="utf-8")
    (PROJECT / "docs/.nojekyll").touch()
    landing = PROJECT / "docs/index.html"
    if not landing.exists():
        landing.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                           '<meta http-equiv="refresh" content="0;url=pitch-following/">'
                           '<title>实验报告</title><a href="pitch-following/">打开 YingMusic-SVC 清唱评估报告</a></html>\n', encoding="utf-8")
    if digest(SOURCE) != source_hash:
        raise ValueError("源报告在准备期间发生变化，请重新运行以捕获最新版本")
    print(f"报告已整理：{DESTINATION}")
    print(f"媒体：{len(metadata['figures'])} 张图片、{len(metadata['audio'])} 组 WAV/MP3")


if __name__ == "__main__":
    main()
