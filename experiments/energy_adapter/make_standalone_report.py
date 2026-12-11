"""Bundle a report, images, audio and result downloads into one offline HTML."""
import argparse
import base64
from html import escape
from html.parser import HTMLParser
import json
import mimetypes
from pathlib import Path
import re


DEFAULT_SOURCE = Path(__file__).resolve().parent / "outputs/m4_energy_v1/report_disjoint.html"
TAG = re.compile(r"<(?:img|audio|source|a)\b[^>]*>", re.IGNORECASE)
ATTRIBUTE = re.compile(r"\b(src|href)=(['\"])(.*?)\2", re.IGNORECASE)


def bundle(source, destination, diagnostics=False):
    base = source.parent.resolve()
    resources = []

    def replace_tag(match):
        download = None

        def replace_attribute(attribute):
            nonlocal download
            name, quote, url = attribute.groups()
            if url.startswith(("data:", "http:", "https:", "#", "mailto:")):
                return attribute.group(0)
            path = (base / url).resolve()
            if not path.is_relative_to(base):
                raise ValueError(f"Resource outside report directory: {url}")
            data = path.read_bytes()
            mime = "audio/wav" if path.suffix.lower() == ".wav" else mimetypes.guess_type(path.name)[0]
            mime = mime or "application/octet-stream"
            resources.append({"path": url, "bytes": len(data), "mime": mime})
            if name.lower() == "href":
                download = path.name
            encoded = base64.b64encode(data).decode("ascii")
            return f'{name}={quote}data:{mime};base64,{encoded}{quote}'

        tag = ATTRIBUTE.sub(replace_attribute, match.group(0))
        if download and " download" not in tag.lower():
            tag = tag[:-1] + f' download="{escape(download, quote=True)}">'
        return tag

    html = TAG.sub(replace_tag, source.read_text(encoding="utf-8"))
    html = html.replace("<h1>", '<p>离线单文件版：图片、音频和结果下载均已包含，可在本地浏览器打开。</p><h1>', 1)
    if diagnostics:
        html = html.replace('preload="none"', 'preload="metadata"')
        script = Path(__file__).with_name("media_preview_diagnostics.js").read_text(encoding="utf-8")
        html = html.replace("</html>", "<script>\n" + script + "\n</script></html>")
        html = html.replace("<h1>", '<p>VSCode 预览诊断版：请等待时长出现后点击播放；如果失败，播放器下方会显示错误信息。</p><h1>', 1)
    destination.write_text(html, encoding="utf-8")
    return resources


class Validator(HTMLParser):
    def __init__(self):
        super().__init__()
        self.counts = {"img": 0, "audio": 0, "a": 0}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        key = "href" if tag == "a" else "src"
        if tag in self.counts:
            url = attrs.get(key, "")
            if not url.startswith("data:"):
                raise ValueError(f"Unbundled resource: {tag}: {url}")
            _, encoded = url.split(",", 1)
            base64.b64decode(encoded, validate=True)
            self.counts[tag] += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--diagnostics", action="store_true")
    args = parser.parse_args()
    output = args.output or args.source.with_name(args.source.stem + "_standalone.html")
    if output.resolve() == args.source.resolve():
        parser.error("Output must differ from source")
    resources = bundle(args.source, output, diagnostics=args.diagnostics)
    validator = Validator()
    validator.feed(output.read_text(encoding="utf-8"))
    assert validator.counts["img"] == 6 and validator.counts["audio"] == 18
    manifest = {"source": str(args.source), "output": str(output), "output_bytes": output.stat().st_size,
                "embedded": validator.counts, "resources": resources, "media_diagnostics": args.diagnostics}
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "resources"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
