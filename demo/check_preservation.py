"""Compare published upstream assets/algorithms against the integration tree."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BASE = "e6309a5e98168b4e4c555bb291b1144a592fac51"
INTEGRATION_FILES = {
    "README.md", "demo/app.py", "demo/backend.py", "demo/check_bundle.py",
    "demo/check_demo.py", "modules/flow_matching.py", "my_infer.sh", "my_inference.py",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def methods(source, name):
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == name)
    return {n.name:n for n in cls.body if isinstance(n, ast.FunctionDef)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--out", type=Path, default=ROOT/"outputs/preservation-check.json")
    a = parser.parse_args()
    protected=[]
    failures=[]
    modified=[]
    for entry in git("ls-tree", "-r", "-z", a.base).split(b"\0"):
        if not entry:
            continue
        meta, name = entry.split(b"\t", 1)
        relative = name.decode("utf-8")
        expected = meta.split()[2].decode()
        path = ROOT/relative
        content = path.read_bytes() if path.is_file() else None
        actual = hashlib.sha1(b"blob "+str(len(content)).encode()+b"\0"+content).hexdigest() if content is not None else None
        if relative in INTEGRATION_FILES:
            if actual != expected:
                modified.append(relative)
        elif actual != expected:
            failures.append(relative)
        else:
            protected.append({"path":relative, "git_blob_sha":actual})
    if failures:
        raise AssertionError(f"Upstream protected files changed: {failures}")
    old = methods(git("show", f"{a.base}:demo/backend.py").decode("utf-8"), "StudioEngine")
    new = methods((ROOT/"demo/backend.py").read_text(encoding="utf-8"), "StudioEngine")
    unchanged = ["energy_model", "style_direction", "features", "_get", "volume"]
    for name in unchanged:
        assert ast.dump(old[name]) == ast.dump(new[name]), name
    original = old["synthesize"]
    original.name = "_synthesize_original"
    for node in ast.walk(original):
        if isinstance(node, ast.withitem) and isinstance(node.context_expr, ast.Call):
            if ast.unparse(node.context_expr.func) == "torch.autocast":
                node.context_expr = ast.parse("inference_context(self.device)", mode="eval").body
    assert ast.dump(original) == ast.dump(new["_synthesize_original"]), "Original synthesis algorithm changed"
    result = {"status":"passed", "base_commit":a.base, "protected_file_count":len(protected),
              "protected_files":protected, "integration_files_modified":sorted(modified),
              "unchanged_backend_methods":unchanged,
              "original_synthesis_algorithm":"AST identical after method rename and device precision context adaptation"}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k != "protected_files"},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
