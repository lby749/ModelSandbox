import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile
from .models import ROOT,STATE


def seed_replay():
    archive=ROOT/"examples/base-replay.zip"
    runs=STATE/"runs"
    if not archive.exists() or any(runs.glob("*/manifest.json")):return
    runs.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z,tempfile.TemporaryDirectory(dir=runs) as temp:
        src=Path(temp)/"verified";src.mkdir()
        checks=json.loads(z.read("SHA256.json"));m=json.loads(z.read("manifest.json"))
        from .engine import run_dir
        dest=run_dir(m["run"])
        for name,checksum in checks.items():
            path=(src/name).resolve()
            if not path.is_relative_to(src.resolve()):raise ValueError("无效示例文件名")
            data=z.read(name)
            if hashlib.sha256(data).hexdigest()!=checksum:raise ValueError("示例校验失败")
            path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        if not dest.exists():os.replace(src,dest)
