"""Build a portable source kit for the Python already installed on a GPU host."""
import argparse
import re
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
KIT = "ModelSandbox-Cloud.zip"
NOTEBOOK = "ModelSandbox-Colab.ipynb"


def write_kit(destination):
    web = ROOT/"apps/web/dist"
    tokenizer = ROOT/"fixed_tokenizer.py"
    if not tokenizer.is_file():
        tokenizer = ROOT.parent/"fixed_tokenizer.py"
    files = {"fixed_tokenizer.py":tokenizer}
    for name in ("sandbox", "vendor", "benchmark-data", "licenses/web"):
        for path in (ROOT/name).rglob("*"):
            if (path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT)
                    and "__pycache__" not in path.parts and path.suffix.lower() not in
                    (".pyc",".pyo",".bin",".gguf",".safetensors",".pt",".pth",".ckpt",".exe",".dll")):
                files[path.relative_to(ROOT).as_posix()] = path
    for name in ("__init__.py","notebook.py","requirements.txt","README.md",NOTEBOOK):
        files["cloud/"+name] = ROOT/"cloud"/name
    for name in ("compression_worker.py","inspect_worker.py","apps/web/dist/index.html"):
        files[name] = ROOT/name
    for asset in re.findall(r'/assets/([\w.-]+)', (web/"index.html").read_text(encoding="utf8")):
        files["apps/web/dist/assets/"+asset] = web/"assets"/asset
    with ZipFile(destination,"w",ZIP_DEFLATED,compresslevel=5) as archive:
        for name,path in sorted(files.items()):
            archive.write(path,name)


def cloud_file(name):
    from fastapi import HTTPException
    from fastapi.responses import FileResponse
    from starlette.background import BackgroundTask
    if name==NOTEBOOK:
        return FileResponse(ROOT/"cloud"/NOTEBOOK,filename=NOTEBOOK,media_type="application/x-ipynb+json")
    if name!=KIT:
        raise HTTPException(404,"没有这个运行包")
    with tempfile.NamedTemporaryFile(suffix=".zip",delete=False) as f:
        path=Path(f.name)
    try:
        write_kit(path)
        return FileResponse(path,filename=KIT,media_type="application/zip",background=BackgroundTask(path.unlink))
    except BaseException:
        path.unlink(missing_ok=True)
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    write_kit(args.output)
