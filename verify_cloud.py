"""Exercise the released cloud kit on an allocated CUDA device and an isolated SSH tunnel."""
import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parent


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        return sock.getsockname()[1]


async def via_ssh(kit, work, vm, model_path):
    import asyncssh   # test-only dependency
    host_key=asyncssh.generate_private_key("ssh-ed25519")
    client_key=asyncssh.generate_private_key("ssh-ed25519")
    endpoint=int(vm.url.rsplit(":",1)[1])
    class ForwardOnly(asyncssh.SSHServer):
        def public_key_auth_supported(self):
            return True

        def validate_public_key(self,username,key):
            return username=="tester" and key==client_key.convert_to_public()

        def connection_requested(self,host,port,origin,origin_port):
            return host=="127.0.0.1" and port==endpoint

    server=await asyncssh.create_server(ForwardOnly,"127.0.0.1",0,server_host_keys=[host_key])
    tunnel=None
    try:
        ssh_port=server.get_port()
        identity=work/"test-identity"
        identity.write_bytes(client_key.export_private_key())
        identity.chmod(0o600)
        if os.name=="nt":
            import csv
            owner=next(csv.reader(subprocess.check_output(
                ["whoami","/user","/fo","csv","/nh"],text=True,encoding="oem").splitlines()))[1]
            subprocess.run(["icacls",str(identity),"/inheritance:r","/grant:r","*"+owner+":(R)"],
                           check=True,capture_output=True)
        known=work/"known_hosts"
        known.write_text(f"[127.0.0.1]:{ssh_port} "+host_key.export_public_key().decode(),encoding="ascii")
        port=free_port()
        tunnel=await asyncio.create_subprocess_exec(
            "ssh","-N","-T","-F","none","-o","BatchMode=yes","-o","IdentitiesOnly=yes",
            "-o","ExitOnForwardFailure=yes","-o","StrictHostKeyChecking=yes","-o",f'UserKnownHostsFile="{known.as_posix()}"',
            "-i",str(identity),"-p",str(ssh_port),"-L",f"127.0.0.1:{port}:127.0.0.1:{endpoint}","tester@127.0.0.1",
            stdout=asyncio.subprocess.DEVNULL,stderr=asyncio.subprocess.PIPE)
        url=f"http://127.0.0.1:{port}"
        async with httpx.AsyncClient(trust_env=False,timeout=3) as h:
            for _ in range(100):
                if tunnel.returncode is not None:
                    raise RuntimeError((await tunnel.stderr.read()).decode(errors="replace"))
                try:
                    reply=await h.get(url+"/api/compute")
                except (httpx.ConnectError,httpx.TimeoutException):
                    await asyncio.sleep(.1)
                    continue
                reply.raise_for_status()
                assert reply.json()["provider"]=="vm"
                break
            else:raise TimeoutError("SSH tunnel did not become ready")
            env={**os.environ,"MODEL_SANDBOX_URL":url,"PYTHONUTF8":"1"}
            env.pop("PYTHONPATH",None)
            proc=StdioServerParameters(command=sys.executable,args=["-B","-m","sandbox.mcp_server"],cwd=str(kit),env=env)
            async with stdio_client(proc) as streams,ClientSession(*streams) as session:
                await session.initialize()
                async def tool(name,**args):
                    value=await session.call_tool(name,args)
                    if value.isError:raise RuntimeError(value.content)
                    return json.loads(value.content[0].text)
                res=await tool("compute_resources",verify=True)
                assert res["verified"] and res["selected"]=="cuda:0" and res["gpus"]
                reg=await tool("model_register",path=str(model_path))
                spec=dict(model=reg["key"],backend="native",prompt="a river flows",steps=2,seed=31,
                          capture=dict(profile="minimal",top_channels=4,precision="bf16"))
                job=(await tool("experiment_run",spec=spec,idem="vm-fixture"))["job"]
                assert (await tool("experiment_run",spec=spec,idem="vm-fixture"))["job"]==job
                for _ in range(240):
                    state=await tool("job_status",job=job)
                    if state["status"]=="complete":break
                    if state["status"] in ("failed","cancelled","interrupted"):raise RuntimeError(state["message"])
                    await asyncio.sleep(.25)
                assert state["status"]=="complete"
                record=json.loads((await session.read_resource("sandbox://runs/"+job)).contents[0].text)
                res=await tool("compute_resources",verify=True)
                assert record["device"]==res["loaded_model"]["device"]=="cuda:0"
                assert record["capture_format"]["ranking"]
            for name in ("ModelSandbox-Cloud.zip","ModelSandbox-Colab.ipynb"):
                download=await h.get(url+"/api/compute/files/"+name)
                download.raise_for_status()
                assert name in download.headers["content-disposition"]
        return dict(device=record["device"],gpu=res["gpus"][0]["name"],mcp_model=reg["key"],
                    tokens=len(record["ids"]),capture=record["capture_format"]["precision"],forwarded=True,job=job)
    finally:
        if tunnel and tunnel.returncode is None:
            tunnel.terminate()
            await tunnel.wait()
        server.close()
        await server.wait_closed()


def main():
    from verify_workbench import llama_fixture
    with tempfile.TemporaryDirectory(prefix="ms-cloud-test-") as temp:
        work=Path(temp);kit=work/"kit";kit.mkdir()
        with zipfile.ZipFile(ROOT/"release/ModelSandbox-Cloud.zip") as archive:
            assert not any(n.endswith((".safetensors",".gguf",".exe")) for n in archive.namelist())
            archive.extractall(kit)
        sys.path.insert(0,str(kit))
        from cloud.notebook import start_runtime
        model=work/"external-model";llama_fixture(model)
        old=work/"vm-state"
        vm=start_runtime(kit,old,port=free_port(),device="cuda:0",provider="vm")
        try:result=asyncio.run(via_ssh(kit,work,vm,model))
        finally:vm.close()
        vm=start_runtime(kit,old,port=free_port(),device="cuda:0",provider="vm")
        try:
            with httpx.Client(trust_env=False) as c:
                assert c.get(vm.url+"/api/jobs/"+result["job"]).raise_for_status().json()["status"]=="complete"
        finally:vm.close()

        nb=json.loads((kit/"cloud/ModelSandbox-Colab.ipynb").read_text(encoding="utf8"))
        cells={c["id"]:compile("".join(c["source"]),c["id"],"exec") for c in nb["cells"] if c["cell_type"]=="code"}
        # Use the actual notebook's start/register/submit/export/stop cells with local weights.
        # The Colab file picker, pip install and Drive are platform services outside this test.
        os.environ["MODEL_SANDBOX_MODEL_DIR"]=str(model)
        ns=dict(kit_root=kit,notebook_home=work,files=None,os=os,Path=Path)
        exec(cells["start"],ns)
        try:
            handle=ns["session"]
            exec(cells["start"],ns)
            assert ns["session"] is handle
            ns["notebook_home"]=work/"different-home"
            try:
                exec(cells["start"],ns)
            except RuntimeError as exc:
                assert str(handle.state) in str(exc) and handle.process.poll() is None
            else:raise AssertionError("running workspace was silently switched")
            ns["notebook_home"]=work
            for c in ("model","run","export"):exec(cells[c],ns)
            first=ns["job"];exec(cells["run"],ns);assert first==ns["job"]
            assert ns["resources"]["provider"]=="colab" and ns["record"]["device"]=="cuda:0"
            with zipfile.ZipFile(ns["destination"]) as z:
                manifest=json.loads(z.read("manifest.json"))
                assert manifest["run"]==ns["run"] and manifest["device"]=="cuda:0"
            result.update(notebook=True,export_bytes=ns["destination"].stat().st_size,persistent_status=True)
        finally:exec(cells["close"],ns)
        print("VERIFIED",json.dumps(result,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
