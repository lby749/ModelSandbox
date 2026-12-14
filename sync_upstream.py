"""Reproduce the small, pinned source imports; keep original licenses alongside."""
import hashlib
import ast
import json
import shutil
import subprocess
from pathlib import Path
from importlib.metadata import distribution

ROOT=Path(__file__).resolve().parent


def select(repo,revision,pairs):
    checkout=ROOT/".upstream"/repo
    actual=subprocess.check_output(["git","-C",str(checkout),"rev-parse","HEAD"],text=True).strip()
    if actual!=revision:raise ValueError(f"{repo}: unexpected checkout {actual}")
    sources=[]
    for original,target in pairs:
        dest=ROOT/target
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(checkout/original,dest)
        sources.append(dict(source=original,destination=target,sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
    return dict(repository=repo,commit=actual,files=sources)


def select_logit_lens():
    pkg=distribution("tuned-lens")
    if pkg.version!="0.2.0":raise ValueError("重新核查 Tuned Lens 发行版本后再同步")
    path=Path(pkg.locate_file("tuned_lens/nn/lenses.py"))
    source=path.read_text(encoding="utf8")
    classes={x.name:x for x in ast.parse(source).body if isinstance(x,ast.ClassDef)}
    methods={"Lens":["__init__"],"LogitLens":["__init__","transform_hidden","forward"]}
    dest=ROOT/"vendor/tuned_lens_core"
    dest.mkdir(parents=True,exist_ok=True)
    sections=['"""Selected upstream methods for local inference. See LICENSE and selected-source.json."""',
              "from __future__ import annotations","import torch as th"]
    for cls,names in methods.items():
        sections.append(f"\n\nclass {cls}({'th.nn.Module' if cls=='Lens' else 'Lens'}):")
        for method in classes[cls].body:
            if not isinstance(method,ast.FunctionDef) or method.name not in names:continue
            sections.extend(source.splitlines()[method.lineno-1:method.end_lineno])
            sections.append("")
    target=dest/"logit.py"
    target.write_text("\n".join(sections)+"\n",encoding="utf8")
    license=next(f for f in pkg.files if Path(str(f)).name=="LICENSE")
    shutil.copyfile(pkg.locate_file(license),dest/"LICENSE")
    return dict(repository="AlignmentResearch/tuned-lens",version=pkg.version,source="tuned_lens/nn/lenses.py",
                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),methods=methods,
                destination=target.relative_to(ROOT).as_posix(),output_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                modifications="Keep the four inference methods unchanged. Drop unused pretrained-loading and abstract API imports; defer type annotations.")


def select_interchange():
    pkg=distribution("pyvene")
    if pkg.version!="0.1.8":raise ValueError("重新核查 pyvene 发行版本后再同步")
    relative="pyvene/models/intervention_utils.py"
    src=Path(pkg.locate_file(relative))
    dest=ROOT/"vendor/pyvene_core"
    dest.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dest/"intervention_utils.py")
    for file in pkg.files:
        if Path(str(file)).name.upper().startswith(("LICENSE","NOTICE")):
            shutil.copyfile(pkg.locate_file(file),dest/Path(str(file)).name)
    assert list(dest.glob("LICENSE*"))
    return dict(repository="stanfordnlp/pyvene",version=pkg.version,source=relative,destination="vendor/pyvene_core/intervention_utils.py",
                sha256=hashlib.sha256(src.read_bytes()).hexdigest(),modifications="Unchanged module; the resolved channel slice calls the upstream interchange kernel directly.")


if __name__=="__main__":
    ft=["util/nethook.py","util/device.py","util/hparams.py","models/ft/ft_hparams.py","models/ft/ft_main.py"]
    output=[
        select("EasyEdit","5c519afb14e39c7f70bc5536ebd777a62d8493bf",
               [("easyeditor/"+f,"vendor/easyeditor/"+f) for f in ft]+[("LICENSE","vendor/easyeditor/LICENSE")]),
        select("transformer-debugger","c22efe8d5b3e514ac8ff5e15d2441fa1dcaff1d7",
               [("neuron_viewer/src/"+f,"apps/web/src/upstream/"+f) for f in ("colors.ts","tokenRendering.tsx")]+
               [("LICENSE","apps/web/src/upstream/LICENSE")]),select_logit_lens(),select_interchange()]
    (ROOT/"docs/research/selected-source.json").write_text(json.dumps(output,indent=2),encoding="utf8")
