"""Build a relocatable installation from installed distributions and the official Windows Python runtime."""
from pathlib import Path
import importlib.metadata as md
import os
import shutil
import subprocess
import sys
import json

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"release/ModelSandbox"
PAYLOAD=BASE/"app"


def copy(src,dst):
    if dst.is_file() and src.stat().st_size==dst.stat().st_size and src.stat().st_mtime_ns==dst.stat().st_mtime_ns:return
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(src,dst)


def tree(src,dst):
    for p in src.rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix!=".pyc":copy(p,dst/p.relative_to(src))


def python_runtime(dest):
    tree(ROOT/".build-input/py/tools",dest)


def main():
    python_runtime(BASE/"runtime")
    site=BASE/"runtime/Lib/site-packages"
    missing=[]
    for line in (ROOT/"requirements.lock.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):continue
        name,version=line.split("==",1);dist=md.distribution(name)
        if dist.version!=version:raise ValueError((name,version,dist.version))
        files=dist.files
        if files is None:raise ValueError("missing file manifest: "+name)
        for f in files:
            path=Path(str(f))
            if path.is_absolute() or ".." in path.parts or "__pycache__" in path.parts or path.suffix==".pyc":continue
            source=Path(dist.locate_file(f))
            if source.is_file():copy(source,site/path)
            else:missing.append([name,str(f)])
    for kind in ("compression","inspect"):
        dest=BASE/"workers"/kind
        python_runtime(dest)
        tree(ROOT/f".{kind}-env/Lib/site-packages",dest/"Lib/site-packages")
    # Some conda distributions list pure Python in RECORD and install extension
    # binaries separately. Only include binaries of a package already in the lock.
    for source_root in (Path(sys.prefix)/"Lib/site-packages",Path(sys.base_prefix)/"Lib/site-packages"):
        for pkg in site.iterdir():
            src=source_root/pkg.name
            if not pkg.is_dir() or not src.is_dir() or pkg.name.endswith(".dist-info"):continue
            for ext in ("*.pyd","*.dll"):
                for native in src.rglob(ext):
                    dest=pkg/native.relative_to(src)
                    if not dest.exists():copy(native,dest)
    (ROOT/"evidence/runtime-assembly.json").write_text(json.dumps(dict(source="NuGet python 3.13.13",missing_record_entries=missing),indent=2))


if __name__=="__main__":main()
