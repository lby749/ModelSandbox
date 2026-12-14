"""Exercise an embedding architecture through its shipped llama.cpp runtime."""
import argparse
import hashlib
import json
import socket
import subprocess
import time
from pathlib import Path

import httpx
import numpy as np


def verify(server,model):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    cmd=[str(server),"-m",str(model),"--host","127.0.0.1","--port",str(port),
         "--embedding","--pooling","mean","-c","512","-ngl","0","-t","4"]
    with open("evidence/embedding-runtime.log","w",encoding="utf8") as log:
        proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}",trust_env=False,timeout=60) as client:
                deadline=time.monotonic()+180
                while time.monotonic()<deadline:
                    if proc.poll() is not None:raise RuntimeError("llama-server exited; see embedding-runtime.log")
                    try:
                        if client.get("/health").is_success:break
                    except httpx.ConnectError:pass
                    time.sleep(.3)
                prompts=["山川与河流","山川与河流","城市道路"]
                def encode(s):
                    r=client.post("/v1/embeddings",json={"input":s,"model":"local"})
                    r.raise_for_status()
                    return np.array(r.json()["data"][0]["embedding"],dtype=np.float32)
                x,y,z=map(encode,prompts)
                assert np.isfinite(x).all() and np.allclose(x,y,atol=1e-6) and not np.allclose(x,z)
                with model.open("rb") as f: digest=hashlib.file_digest(f,"sha256").hexdigest()
                return dict(path=str(model),sha256=digest,format="GGUF",architecture="EmbeddingGemma",
                            operation="embedding",passed=True,dimension=x.size,prompts=prompts,
                            repeat_max=float(abs(x-y).max()),other_cosine=float(x@z/(np.linalg.norm(x)*np.linalg.norm(z))),
                            command=cmd)
        finally:
            proc.terminate()
            proc.wait(timeout=30)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("server",type=Path)
    p.add_argument("model",type=Path)
    args=p.parse_args()
    result=verify(args.server,args.model)
    Path("evidence/embeddinggemma.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print(result["dimension"],result["repeat_max"])
