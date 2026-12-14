"""Sustained mixed HTTP inference / replay test against an isolated real service."""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import psutil


def main(minutes):
    dest=Path("evidence/soak.json")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0)); port=sock.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix="sandbox-soak-",dir="state") as tmp:
        root=Path(tmp).resolve()
        env={**os.environ,"MODEL_SANDBOX_STATE":str(root),"HF_HUB_OFFLINE":"1","PYTHONUTF8":"1","MODEL_SANDBOX_DEVICE":"cpu"}
        log=open("soak-service.log","w",encoding="utf8")
        process=subprocess.Popen([sys.executable,"-m","uvicorn","sandbox.service:app","--host","127.0.0.1","--port",str(port),"--no-access-log"],
                                 env=env,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
        stats=dict(status="starting",requested_minutes=minutes,errors=[],samples=[],cycles=0,read_requests=0,jobs=0)
        def save():
            part=dest.with_suffix(".part")
            part.write_text(json.dumps(stats,indent=2,ensure_ascii=False),encoding="utf8");part.replace(dest)
        base=f"http://127.0.0.1:{port}/api/"
        try:
            with httpx.Client(base_url=base,timeout=60,trust_env=False) as h:
                for _ in range(180):
                    if process.poll() is not None:raise RuntimeError("Service exited before readiness")
                    try:
                        if h.get("models").is_success:break
                    except httpx.ConnectError: pass
                    time.sleep(.5)
                def forward():
                    a=h.post("experiments",json={"model":"tiny","prompt":"山间的河流向东流。","capture":{"layers":[1]}})
                    a.raise_for_status();job=a.json()["job"]
                    timeout=time.monotonic()+180
                    while time.monotonic()<timeout:
                        s=h.get("jobs/"+job);s.raise_for_status();row=s.json()
                        if row["status"]=="complete":
                            stats["jobs"]+=1;return row["result"]["run"]
                        if row["status"] in ("failed","cancelled","interrupted"):raise RuntimeError(row["message"])
                        time.sleep(.15)
                    raise TimeoutError(job)
                run=forward()
                def read(path):
                    t=time.monotonic();res=h.get(path);res.raise_for_status()
                    return hashlib.sha256(res.content).hexdigest(),time.monotonic()-t
                suffixes=["/colors?position=2&compact=true&layers=1","/frame?position=2&layer=1","/neuron?position=2&address=L1N3","/candidates?position=2"]
                expected=[read("runs/"+run+s)[0] for s in suffixes]
                pid=psutil.Process(process.pid)
                start=time.monotonic();due=start;next_job=start+60;stats["status"]="running";times=[]
                with cf.ThreadPoolExecutor(max_workers=4) as pool:
                    while time.monotonic()-start<minutes*60:
                        tick=time.monotonic()
                        if tick>=next_job:
                            run=forward();next_job=tick+60
                        results=list(pool.map(read,["runs/"+run+s for s in suffixes]))
                        if [x[0] for x in results]!=expected:raise AssertionError("同前缀运行或回放内容漂移")
                        times.extend(x[1] for x in results);stats["read_requests"]+=len(results);stats["cycles"]+=1
                        if tick>=due:
                            procs=[pid,*pid.children(recursive=True)]
                            stats["elapsed_seconds"]=round(tick-start,2)
                            stats["samples"].append(dict(t=int(tick-start),rss=sum(p.memory_info().rss for p in procs),
                                                         handles=sum(p.num_handles() for p in procs),
                                                         read_p95_ms=round(sorted(times)[int(.95*(len(times)-1))]*1000,2)))
                            times=[];due=tick+60;save()
                        time.sleep(max(0,.5-(time.monotonic()-tick)))
                stats["elapsed_seconds"]=round(time.monotonic()-start,2)
                stats["status"]="passed"
        except Exception as exc:
            stats["status"]="failed";stats["errors"].append(repr(exc));raise
        finally:
            save()
            owner=psutil.Process(process.pid) if process.poll() is None else None
            if owner:
                for child in owner.children(recursive=True):child.terminate()
                process.terminate();process.wait(timeout=20)
            log.close()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--minutes",type=float,default=60)
    main(p.parse_args().minutes)
