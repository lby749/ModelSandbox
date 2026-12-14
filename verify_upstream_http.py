import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client
from sandbox.sdk import Client


async def main():
    c=Client()
    params=StdioServerParameters(command=sys.executable,args=["-m","sandbox.mcp_server"],cwd=str(Path.cwd()))
    receipt={}
    async with stdio_client(params) as streams,ClientSession(*streams) as session:
        await session.initialize()
        async def submit(name,spec):
            result=await session.call_tool(name,{"spec":spec})
            assert not result.isError,result.content
            job=json.loads(result.content[0].text)["job"]
            return c.wait(job,timeout=900)
        spec=dict(model="qwen",prompt="山川与河流。",rules=[dict(op="zero",address="L0N3")],capture={"profile":"full","layers":[0,23]})
        ref=c.wait(c.run({**spec,"backend":"native"}))["run"]
        for backend in ("auto","nnsight"):
            run=(await submit("experiment_run",{**spec,"backend":backend}))["run"]
            m=c.call("GET","runs/"+run)
            comp=c.call("GET","compare",a=ref,b=run,position=m["prompt_length"]-1)
            assert comp["total_variation"]==0
            receipt[backend]=dict(run=run,actual=m["backend"],comparison=comp)
        for name,s in [
            ("model_edit",dict(prompt="河流流向",target_new="大海",controls=["山脉的高度"])),
            ("model_compress",dict(prompts=["一座山","一条河"])),
            ("benchmark_run",dict(task="arc_easy",limit=4)),
            ("dose_search",dict(address="L0N1",prompts=["群山","河流"],holdout=["平原"],target=3,trials=2))]:
            receipt[name]=await submit(name,s)
        generated=c.wait(c.run({"prompt":"春天来了","steps":3}))["run"]
        receipt["inspect_evaluation"]=await submit("inspect_evaluation",{"targets":{generated:"树木发芽。"}})
        receipt["tools"]=[tool.name for tool in (await session.list_tools()).tools]
    Path("evidence/upstream-service-mcp.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding="utf8")


if __name__=="__main__":asyncio.run(main())
