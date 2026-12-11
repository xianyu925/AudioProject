"""下载固定版本的完整歌词识别模型，并记录本地文件 SHA256。"""

import hashlib
import json
import os
from pathlib import Path


def main():
    # 仅影响本进程，避免继承之前已经失效的本地代理。
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
        os.environ.pop(key, None)
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    from huggingface_hub import snapshot_download

    revision = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
    root = Path(__file__).resolve().parents[2]
    destination = root / "checkpoints" / "lyrics_asr" / "whisper-large-v3-turbo"
    snapshot_download(
        "openai/whisper-large-v3-turbo", revision=revision, local_dir=destination,
        allow_patterns=["*.json", "merges.txt", "model.safetensors"], max_workers=3,
    )
    files = {}
    for path in sorted(destination.iterdir()):
        if path.is_file() and path.name != "download_manifest.json":
            digest = hashlib.sha256()
            with path.open("rb") as file:
                for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            files[path.name] = {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}
    for required in ("config.json", "generation_config.json", "preprocessor_config.json", "tokenizer.json", "model.safetensors"):
        if required not in files:
            raise ValueError(f"缺少必需的模型文件：{required}")
    manifest = {"model_id": "openai/whisper-large-v3-turbo", "revision": revision,
                "download_endpoint": os.environ["HF_ENDPOINT"], "files": files}
    (destination / "download_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"模型下载及文件指纹记录完成：{destination}", flush=True)


if __name__ == "__main__":
    main()
