"""Fetch a named public release with versioned URLs and verified payload hashes."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import subprocess
import shutil


def curl(*args,capture=False):
    return subprocess.run(["curl.exe","-fsSL","--connect-timeout","15","--retry","4","--retry-all-errors",*args],
                          check=True,stdout=subprocess.PIPE if capture else None).stdout


def ranged(url,path,size):
    chunks=path.with_name(path.name+".chunks")
    chunks.mkdir(exist_ok=True)
    step=8*1024**2
    def get(start):
        end=min(start+step,size)-1
        target=chunks/str(start)
        if target.exists() and target.stat().st_size==end-start+1:return target
        curl("--max-time","180","-r",f"{start}-{end}","-o",str(target),url+f"&part={start}-{end}")
        if target.stat().st_size!=end-start+1:raise ValueError(f"unexpected range length {start}")
        return target
    starts=list(range(0,size,step))
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        segments=list(pool.map(get,starts))
    with path.open("wb") as out:
        for target in segments:
            with target.open("rb") as src:shutil.copyfileobj(src,out,1024*1024)
    for target in segments:target.unlink()
    chunks.rmdir()


def fetch(repo,dest,revision="main"):
    endpoint=f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"
    info=json.loads(curl("--max-time","90",endpoint,capture=True))
    sha=info["sha"]
    selected=[f for f in info["siblings"] if "/" not in f["rfilename"] and
              (f["rfilename"].endswith((".safetensors",".json",".model",".jinja")) or
               f["rfilename"] in ["README.md","merges.txt","LICENSE","LICENSE.txt","NOTICE","NOTICE.txt","USE_POLICY.md"])]
    dest.mkdir(parents=True,exist_ok=True)
    def download(f):
        name=f["rfilename"]
        path=dest/name
        partial=dest/(name+".part")
        expected=f.get("lfs",{}).get("sha256")
        if not path.exists():
            url=f"https://huggingface.co/{repo}/resolve/{sha}/{name}?download=true"
            if f["size"]>64*1024**2:ranged(url,partial,f["size"])
            else:curl("--max-time","150","-C","-","-o",str(partial),url)
        read=path if path.exists() else partial
        if read.stat().st_size!=f["size"]:raise ValueError(f"size mismatch: {name}")
        with read.open("rb") as stream:
            got=hashlib.file_digest(stream,"sha256").hexdigest()
        if expected and got!=expected:raise ValueError(f"weight hash mismatch: {name}")
        if not expected and f.get("blobId"):
            blob=hashlib.sha1(b"blob "+str(f["size"]).encode()+b"\0"+read.read_bytes()).hexdigest()
            if blob!=f["blobId"]:raise ValueError(f"git blob hash mismatch: {name}")
        if read==partial:partial.replace(path)
        print("verified",name,f["size"],flush=True)
        return dict(name=name,size=f["size"],sha256=got)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        checked=list(pool.map(download,selected))
    (dest/"snapshot-source.json").write_text(json.dumps(dict(repo=repo,revision=sha,files=checked),indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("repo")
    p.add_argument("dest",type=Path)
    p.add_argument("--revision",default="main")
    args=p.parse_args()
    fetch(args.repo,args.dest,args.revision)
