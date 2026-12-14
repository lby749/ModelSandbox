"""Build the portable ZIP in two stages so the UI can be verified while runtimes compress."""
import sys
import re
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

release=Path(__file__).resolve().parents[1]/"release"
root=release/"ModelSandbox"
stage=sys.argv[1]
if stage not in {"runtimes","finish"}:raise ValueError("runtimes or finish")
archive=release/"ModelSandbox-Windows-x64.partial"
web=root/"app/apps/web/dist"
current_assets=set(re.findall(r"/assets/([^\x22\x27<> ]+)",(web/"index.html").read_text(encoding="utf8")))
next_exe=root/"ModelSandbox.next.exe"
with ZipFile(archive,"w" if stage=="runtimes" else "a",ZIP_DEFLATED,compresslevel=1,allowZip64=True) as out:
    for path in root.rglob("*"):
        rel=path.relative_to(root)
        if (rel.parts[0] in {"runtime","workers"})!=(stage=="runtimes"):continue
        if not path.is_file() or "__pycache__" in rel.parts or path.suffix==".pyc":continue
        if path.parent==web/"assets" and path.name not in current_assets:continue
        if next_exe.is_file() and rel.as_posix()=="ModelSandbox.exe":continue
        if path==next_exe:rel=Path("ModelSandbox.exe")
        transform_constants={
            "workers/compression/Lib/site-packages/compressed_tensors/transform/utils/hadamards.safetensors",
            "workers/compression/Lib/site-packages/auto_round/algorithms/transforms/hadamard/utils/hadamards.safetensors",
        }
        if path.suffix in {".safetensors",".gguf"} and rel.as_posix() not in transform_constants:
            raise ValueError(f"Unexpected model weights {rel}")
        out.write(path,Path(root.name)/rel)
if stage=="finish":
    with ZipFile(archive) as z:
        entry="ModelSandbox/app/apps/web/dist/"
        index=z.read(entry+"index.html")
        if index!=(web/"index.html").read_bytes():
            raise IOError("Web entry changed during packaging")
        for name in re.findall(r"/assets/([\w.-]+)",index.decode("utf8")):
            if z.read(entry+"assets/"+name)!=(web/"assets"/name).read_bytes():
                raise IOError(f"Web asset changed during packaging: {name}")
        bad=z.testzip()
        if bad:raise IOError(bad)
    archive.replace(archive.with_suffix(".zip"))
