import asyncio
import hashlib
import json
import sys
from pathlib import Path

import httpx
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client

from sandbox.sdk import Client

client=Client()


async def mcp_repeat(spec):
    params=StdioServerParameters(command=sys.executable,args=["-m","sandbox.mcp_server"],cwd=str(Path.cwd()))
    async with stdio_client(params) as streams,ClientSession(*streams) as session:
        await session.initialize()
        names=[t.name for t in (await session.list_tools()).tools]
        async def invoke(name,arguments):
            result=await session.call_tool(name,arguments)
            if result.isError:raise RuntimeError(result.content)
            return json.loads(result.content[0].text)
        job=(await invoke("experiment_run",{"spec":spec}))["job"]
        run=client.wait(job)["run"]
        a=await invoke("neuron_resolve",{"model":"tiny","address":" l1 : n3 "})
        val=await invoke("activation_query",{"run":run,"address":"L1N3","position":2})
        assert val["module_path"]==a["module_path"] and val["snapshot_id"]==a["snapshot_id"]
        state=await invoke("scene_read",{})
        updated=await invoke("replay_seek",{"scene":{"run":run,"address":"L1N3","position":2,"revision":state["revision"]}})
        assert updated==client.call("GET","scene")
        return run,names


def run():
    spec={"model":"tiny","prompt":"山河之间，河流穿过","steps":1,"seed":42,"capture":{"profile":"full"}}
    base=client.wait(client.run(spec))["run"]
    record=client.call("GET","runs/"+base)
    p=record["prompt_length"]-1
    addr=client.call("GET",f"runs/{base}/candidates",position=p)[0]["address"]
    pre=client.call("GET",f"runs/{base}/neuron",address=addr,position=p)
    branch=client.wait(client.run({**spec,"parent":base,"rules":[dict(op="zero",address=addr,position=p)]}))["run"]
    post=client.call("GET",f"runs/{branch}/neuron",address=addr,position=p)
    assert post["after"]==0 and post["before"]==pre["after"]!=0
    assert pre==client.call("GET",f"runs/{base}/neuron",address=addr,position=p)
    cmp=client.call("GET","compare",a=base,b=branch,position=p)
    assert cmp["total_variation"]>0
    repeat,names=asyncio.run(mcp_repeat(spec))
    equivalent=client.call("GET","compare",a=base,b=repeat,position=p)
    assert equivalent["total_variation"]==0
    tr=dict(model="tiny",texts=["群山之间有一条河流。","河流穿过平原。"],steps=1,lr=.0001)
    def train(options):
        return client.wait(client.call("POST","training",options)["job"])
    first=train(tr)
    resumed=train({**tr,"resume":first["checkpoint"]})
    full=train({**tr,"steps":2})
    def digest(key):
        return client.call("GET","model/"+key)["files"]["model.safetensors"]
    assert digest(full["checkpoint"])==digest(resumed["checkpoint"])
    diag=client.wait(client.run({**spec,"model":first["checkpoint"]}))["run"]
    before_after=client.call("GET","compare",a=base,b=diag,position=p)
    assert before_after["total_variation"]>0
    arguments={"model":"tiny","address":addr,"prompts":["群山相连","河水流入海洋"],"holdout":["远处是一片平原","冬天河面结冰"],"target":cmp["target"],"doses":[-1.,0.,1.]}
    study=client.wait(client.call("POST","studies",arguments)["job"])
    state=client.call("GET","scene")
    client.call("PUT","scene",{"run":base,"address":addr,"position":p,"revision":state["revision"]})
    doc=dict(base=base,branch=branch,address=addr,position=p,activation=[pre["after"],post["after"]],compare=cmp,
             mcp_run=repeat,mcp_tools=names,mcp_vs_sdk=equivalent,checkpoint=first["checkpoint"],
             resume_sha256=digest(full["checkpoint"]),checkpoint_run=diag,checkpoint_vs_baseline=before_after,
             research=study)
    Path("evidence/workflow.json").write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(doc,ensure_ascii=True)[:900])


if __name__=="__main__":run()
