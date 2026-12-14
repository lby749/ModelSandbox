"""Acquire the public ModelScope distribution; cross-check the Google release's LFS IDs."""
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode

from fetch_snapshot import curl,ranged


def main():
    repo="google/gemma-3-4b-it"
    revision="4b66b5f8d3bf66a468c1a755ff93f0ff374beaed"
    upstream="093f9f388b31de276ce2de164bdc2081324b9767"
    url="https://modelscope.cn/api/v1/models/"+repo
    files=json.loads(curl("--max-time","60",url+"/repo/files?Revision="+revision,capture=True))["Data"]["Files"]
    reference=json.loads(curl("--max-time","60","https://huggingface.co/api/models/"+repo+"/revision/"+upstream+"?blobs=true",capture=True))
    lfs={f["rfilename"]:f["lfs"]["sha256"] for f in reference["siblings"] if f["rfilename"].endswith(".safetensors")}
    folder=Path("models/gemma-3-4b-it")
    folder.mkdir(exist_ok=True,parents=True)
    verified=[]
    for f in sorted(files,key=lambda x:x["Size"]):
        name=f["Name"]
        if f["Type"]!="blob" or name.startswith("."):continue
        public=url+"/repo?"+urlencode(dict(Revision=f["Revision"],FilePath=name))
        path=folder/name
        temp=path.with_suffix(path.suffix+".part")
        current=path.is_file() and path.stat().st_size==f["Size"]
        if not current:
            if f["Size"]>64*1024**2:ranged(public,temp,f["Size"])
            else:curl("--max-time","180","-o",str(temp),public)
        target=path if current else temp
        with target.open("rb") as stream:sha=hashlib.file_digest(stream,"sha256").hexdigest()
        if target.stat().st_size!=f["Size"] or sha!=f["Sha256"] or (name in lfs and sha!=lfs[name]):
            raise ValueError(f"verification failed for {name}")
        if target==temp:temp.replace(path)
        verified.append(dict(name=name,bytes=f["Size"],sha256=sha))
        print("verified",name,f["Size"],flush=True)
    assert set(lfs).issubset({f["name"] for f in verified})
    receipt=dict(distributor=url,revision=revision,upstream=repo,upstream_revision=upstream,
                 license="Gemma Terms of Use",terms="https://ai.google.dev/gemma/terms",files=verified)
    (folder/"snapshot-source.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")


if __name__=="__main__":main()
