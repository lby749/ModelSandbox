"""Drive the portable service and MCP stdio entry point end to end with external weights."""
import asyncio
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time

import httpx
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client
from sandbox.sdk import Client

ROOT=Path(__file__).resolve().parent
PACKAGE=ROOT/"release/ModelSandbox"
PYTHON=PACKAGE/"runtime/python.exe"

def llama_fixture(folder):
    from transformers import LlamaConfig,LlamaForCausalLM,PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    import torch
    torch.manual_seed(31)
    tok=Tokenizer(WordLevel({"[UNK]":0,"<s>":1,"</s>":2,"a":3,"river":4,"flows":5},unk_token="[UNK]"))
    tok.pre_tokenizer=Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok,unk_token="[UNK]",bos_token="<s>",eos_token="</s>").save_pretrained(folder)
    cfg=LlamaConfig(vocab_size=6,hidden_size=16,intermediate_size=32,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=128)
    LlamaForCausalLM(cfg).save_pretrained(folder)

async def verify(state,url):
    client=Client(url)
    env={**os.environ,"MODEL_SANDBOX_STATE":str(state),"MODEL_SANDBOX_PORTABLE":"1","PYTHONNOUSERSITE":"1"}
    env.pop("MODEL_SANDBOX_URL",None)
    assert (state/"desktop-port.txt").read_text()==url.rsplit(":",1)[-1]
    params=StdioServerParameters(command=str(PYTHON),args=["-s",str(PACKAGE/"app/mcp_stdio.py")],cwd=str(PACKAGE/"app"),env=env)
    async with stdio_client(params) as streams,ClientSession(*streams) as session:
        await session.initialize()
        tools=[x.name for x in (await session.list_tools()).tools]
        async def invoke(name,**kw):
            r=await session.call_tool(name,kw)
            if r.isError:raise RuntimeError(r.content)
            return json.loads(r.content[0].text)
        async def job(name,**kw):
            result=await invoke(name,**kw)
            return client.wait(result["job"])
        llama=state/"independent-llama";llama_fixture(llama)
        imported=await invoke("model_register",path=str(llama))
        base=(await job("experiment_run",spec={"model":imported["key"],"prompt":"a river flows","backend":"native","capture":{"profile":"full"}}))["run"]
        source="L0N3";target="L1N7";p=1
        async def val(run,address):
            return (await invoke("activation_query",run=run,address=address,position=p))
        adjusted=(await job("activation_branch",run=base,address=source,position=p,value=2.0))["run"]
        assert (await val(adjusted,source))["after"]==2
        linked=(await job("connection_edit",run=adjusted,source=source,destination=target,value=.5))["run"]
        pair=await val(linked,target)
        assert math.isclose(pair["after"]-pair["before"],1.,abs_tol=2e-5),pair
        weights=await job("projection_connections",run=adjusted,address=source,position=p)
        edge=weights["edges"][0];axis=int(edge["destination"].split("R")[1])
        proj=(await job("connection_edit",run=adjusted,source=source,destination=edge["destination"],kind="projection",value=edge["value"]+.25))["run"]
        async def tensor(run):
            return (await invoke("cached_tensors",run=run,layer=0,position=p,start=axis))["tensors"]
        first,second=await tensor(adjusted),await tensor(proj)
        diff=second["ffn_output"]["values"][0]-first["ffn_output"]["values"][0]
        assert math.isclose(diff,.5,abs_tol=2e-5),diff
        assert "block_input" in first and "residual" in first
        kv=await job("cache_inspect",run=base,address=source,position=p)
        assert {"keys","values"}<=kv["tensors"].keys() and kv["probability_max_diff"]<1e-5
        lab=await invoke("neuron_label",run=base,address=source,position=p,tag="河流用词",note="验收用假设")
        assert lab["labels"][0]["run"]==base and client.call("GET",f"runs/{linked}/labels")[0]["tag"]=="河流用词"
        chat=await job("chat_submit",model=imported["key"],messages=[{"role":"user","content":"a river"}],max_tokens=3)
        transcript=await invoke("chat_result",job=chat["conversation"])
        record=await job("observe_chat",conversation=chat["conversation"])
        saved=client.call("GET","runs/"+record["run"])
        assert saved["capture_format"]["precision"]=="int8" and saved["stored_bytes"]<1024**2
        assert saved["ids"]==transcript["input_ids"]+transcript["output_ids"] and saved["prompt_length"]==len(transcript["input_ids"])
        assert transcript["reasoning"]==""
        ck=client.wait(client.call("POST","training",{"model":"tiny","method":"continue","texts":["河流穿过山谷。"],"steps":1})["job"])["checkpoint"]
        trained=client.wait(client.run({"model":ck,"prompt":"河流","capture":{"layers":[0]}}))["run"]
        changes=client.call("GET",f"runs/{trained}/parameter-changes",layer=0)
        assert changes["available"] and len(changes["channels"])>0
        events=client.call("GET","activity",limit=1000)
        assert any(x["actor"]=="MCP" and x["action"]=="connection_edit/结束" for x in events)
        return dict(passed=True,desktop_port_auto_discovery=True,native_webview_navigation=(state/"ready").read_text(),mcp_tool_count=len(tools),model="independent random Llama fixture",causal_delta=pair["after"]-pair["before"],projection_delta=diff,kv_max_difference=kv["probability_max_diff"],labeled_snapshot=lab["labels"],chat_input_tokens=saved["prompt_length"],chat_output_tokens=len(transcript["output_ids"]),changed_channels=len(changes["channels"]),procedure_events=len(events))

def main():
    with tempfile.TemporaryDirectory(prefix="ms-portable-") as tmp:
        state=Path(tmp)
        (state/"local-models.json").write_text(json.dumps({"tiny":str(ROOT.parent/"output/strict_budget_1m/model")}),encoding="utf8")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
        url=f"http://127.0.0.1:{port}"
        env={**os.environ,"MODEL_SANDBOX_PORTABLE":"1","MODEL_SANDBOX_STATE":str(state),"PYTHONUTF8":"1","PATH":str(PYTHON.parent)+";"+os.environ["WINDIR"]+"/System32"}
        env.pop("PYTHONPATH",None)
        with (ROOT/"workbench-verify-service.log").open("w",encoding="utf8") as log:
            exe=PACKAGE/"ModelSandbox.next.exe"
            if not exe.is_file():exe=PACKAGE/"ModelSandbox.exe"
            proc=subprocess.Popen([exe,"--port",str(port),"--state",state,"--ready-file",state/"ready"],cwd=PACKAGE,env=env,stdout=log,stderr=log)
            try:
                for _ in range(240):
                    if proc.poll() is not None:raise RuntimeError("packaged service exited")
                    try:
                        if (state/"ready").is_file() and httpx.get(url+"/api/models",timeout=2,trust_env=False).is_success:break
                    except (httpx.ConnectError,httpx.ConnectTimeout):pass
                    time.sleep(.25)
                assert (state/"ready").is_file(),(state/"desktop-service.log").read_text(errors="replace")[-900:]
                report=asyncio.run(verify(state,url))
                (ROOT/"evidence/desktop-workbench.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
                print(json.dumps(report,ensure_ascii=True))
            finally:
                # The Job Object also closes child processes if this isolated launcher is terminated.
                proc.terminate();proc.wait(timeout=30)
                for i in range(12):
                    try:
                        import shutil
                        shutil.rmtree(state/"WebView2",ignore_errors=False);break
                    except FileNotFoundError:break
                    except PermissionError:
                        if i==11:raise
                        time.sleep(.5)

if __name__=="__main__":main()
