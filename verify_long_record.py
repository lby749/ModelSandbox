"""Measure recording and indexed access on the maximum supported tiny-model prefix."""
import json
import statistics
import time
from pathlib import Path

import httpx
from sandbox.sdk import Client


def main():
    c=Client()
    prompt=("河流经过平原，山脉延伸到远方。" * 48)[:511]
    spec=dict(prompt=prompt,model="tiny",capture={"layers":[0,3],"channels":[3,7,11],"max_mib":96})
    start=time.perf_counter()
    run=c.wait(c.run(spec),timeout=600)["run"]
    elapsed=time.perf_counter()-start
    m=c.call("GET","runs/"+run)
    assert len(m["ids"])==512
    with httpx.Client(base_url=c.url,trust_env=False,timeout=20) as h:
        seek=[]
        for p in [511,23,255,8,402,511,0]:
            tick=time.perf_counter()
            row=h.get(f"runs/{run}/neuron",params={"position":p,"address":"L3N7"})
            row.raise_for_status()
            assert row.json()["execution"]=="executed"
            seek.append(time.perf_counter()-tick)
    evidence=dict(run=run,tokens=512,layers=m["layers"],channels=spec["capture"]["channels"],end_to_end_seconds=elapsed,
                  worker_seconds=m["seconds"],seek_seconds=seek,median_seek=statistics.median(seek),
                  disk_bytes=sum(f.stat().st_size for f in (Path("state/runs")/run).rglob("*") if f.is_file()))
    Path("evidence/long-record.json").write_text(json.dumps(evidence,indent=2),encoding="utf8")


if __name__=="__main__":main()
