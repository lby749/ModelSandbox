"""Record resolved dependencies and the actual license files of installed components."""
import csv
import importlib.metadata as md
import json
import platform
import re
import shutil
import sys
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT=Path(__file__).resolve().parent
DIRECT="torch transformers safetensors tokenizers numpy fastapi uvicorn httpx mcp pydantic zarr pyarrow pluggy jsonschema trl peft accelerate bitsandbytes datasets mlflow-skinny nnsight transformer-lens sae-lens tuned-lens pyvene lm-eval optuna".split()


def main():
    audit=ROOT/"licenses"
    research=ROOT/"docs/research"
    research.mkdir(parents=True,exist_ok=True)
    audit.mkdir(exist_ok=True)
    todo=list(DIRECT)
    done={}
    matrix=[]
    while todo:
        name=canonicalize_name(todo.pop())
        if name in done:continue
        d=md.distribution(name)
        done[name]=d.version
        for dependency in d.requires or []:
            req=Requirement(dependency)
            if not req.marker or req.marker.evaluate({"extra":""}):todo.append(req.name)
        notices=[]
        for f in d.files or []:
            p=Path(str(f))
            if not any(part.endswith(".dist-info") for part in p.parts):continue
            if not re.search(r"license|copying|notice",p.name,re.I) and "licenses" not in p.parts:continue
            src=Path(d.locate_file(f))
            if not src.is_file():continue
            out=audit/"python"/name/Path(*p.parts[1:])
            out.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,out)
            notices.append(out.relative_to(ROOT).as_posix())
        if name in DIRECT:
            matrix.append([name,d.version,d.metadata.get("License-Expression") or "; ".join(x for x in d.metadata.get_all("Classifier",[]) if x.startswith("License")) or "见随包文本",
                           " | ".join(d.metadata.get_all("Project-URL",[]))," | ".join(notices)])
    web=ROOT/"apps/web"
    for rel,entry in json.loads((web/"package-lock.json").read_text())["packages"].items():
        if not rel:continue
        src=web/rel
        if not src.is_dir():continue
        name=rel.rsplit("node_modules/",1)[-1]
        dest=audit/"web"/name
        found=[]
        for file in src.iterdir():
            if file.is_file() and re.match(r"(license|licence|copying|notice)(\.|$)",file.name,re.I):
                dest.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(file,dest/file.name)
                found.append((dest/file.name).relative_to(ROOT).as_posix())
        if name in json.loads((web/"package.json").read_text())["dependencies"]:
            matrix.append([name,entry.get("version"),entry.get("license"),entry.get("resolved")," | ".join(found)])
    with (research/"integration_matrix.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(["package","installed_version","license_metadata","source","license_files"])
        w.writerows(sorted(matrix))
    (ROOT/"requirements.lock.txt").write_text("\n".join(f"{k}=={v}" for k,v in sorted(done.items()))+"\n",encoding="utf8")
    (ROOT/"evidence/environment.json").write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),
        executable=sys.executable,direct={k:md.version(k) for k in DIRECT},python_dependency_count=len(done)),indent=2),encoding="utf8")


if __name__=="__main__":main()
