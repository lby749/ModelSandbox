"""Control the notebook's own loopback service without modifying the kernel's model state."""
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import httpx


@dataclass
class NotebookSession:
    process: subprocess.Popen
    url: str
    root: Path
    state: Path
    device: str

    def close(self):
        if self.process.poll() is None:
            if os.name=="nt":
                subprocess.run(["taskkill","/PID",str(self.process.pid),"/T","/F"],check=False,
                               capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                self.process.terminate()
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


def start_runtime(root, state, device="cuda", port=8766, provider="colab"):
    state = Path(state).expanduser().resolve()
    state.mkdir(parents=True, exist_ok=True)
    log = state/"cloud-service.log"
    url = f"http://127.0.0.1:{port}"
    args = [sys.executable,"-m","sandbox.cloud_runtime","--provider",provider,"--device",device,
            "--state",str(state),"--port",str(port)]
    instance = uuid4().hex
    with log.open("ab") as output:
        process = subprocess.Popen(args,cwd=root,stdout=output,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),
                                   env={**os.environ,"PYTHONUTF8":"1","MODEL_SANDBOX_INSTANCE":instance})
    session = NotebookSession(process,url,Path(root).resolve(),state,device)
    try:
        with httpx.Client(timeout=2,trust_env=False) as client:
            deadline = time.monotonic()+120
            while time.monotonic()<deadline:
                if process.poll() is not None:
                    raise RuntimeError(log.read_bytes()[-3000:].decode("utf8","replace"))
                try:
                    response = client.get(url+"/api/compute")
                except (httpx.ConnectError,httpx.TimeoutException):
                    time.sleep(.4)
                    continue
                response.raise_for_status()
                status = response.json()
                if status.get("instance")!=instance or status.get("service")!="model-sandbox":
                    raise RuntimeError(f"本机端口 {port} 已有其他服务，请选择空闲端口")
                return session
        raise TimeoutError(f"云端服务启动超时，日志位于 {log}")
    except BaseException:
        session.close()
        raise
