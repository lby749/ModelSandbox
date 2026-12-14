from mcp.server.fastmcp import FastMCP

from .contracts import Alignment,CheckpointComparison,ComponentCall,Evaluation,Experiment,Fit,Hypothesis,LensQuery,Scene,Training,Study
from .contracts import Benchmark,Compression,DoseSearch,InspectEvaluation,WeightEdit
from .sdk import Client
from .contracts import ResidualControlExperiment

mcp=FastMCP("Model Sandbox")
client=Client()
from .sdk import tool_context
from functools import wraps
from uuid import uuid4
from pathlib import Path
MCP_SESSION="mcp-"+uuid4().hex
def observed_tool(**settings):
    def register(fn):
        @wraps(fn)
        def observed(*args,**kwargs):
            token=tool_context.set((fn.__name__,MCP_SESSION))
            try:return fn(*args,**kwargs)
            finally:tool_context.reset(token)
        return mcp.tool(**settings)(observed)
    return register


@observed_tool()
def model_list() -> list:
    """List local snapshots and numerical test status."""
    return client.call("GET","models")

@observed_tool()
def compute_resources(verify:bool=False) -> dict:
    """Inspect allocated devices and optionally execute a numerical test on the selected device."""
    return client.call("GET","compute",verify=verify)


@observed_tool()
def model_load(model:str) -> dict:
    return client.call("POST","model-load",{"model":model})


@observed_tool()
def intervention_validate(spec:Experiment) -> dict:
    return client.call("POST","validate",spec.model_dump())


@observed_tool()
def job_pause(job:str,paused:bool=True) -> dict:
    return client.call("POST",f"jobs/{job}/pause",paused=paused)


@observed_tool()
def model_inspect(model:str) -> dict:
    return client.call("GET","model/"+model)


@observed_tool()
def neuron_resolve(model:str,address:str) -> dict:
    return client.call("GET","resolve",model=model,address=address)


@observed_tool()
def experiment_run(spec:Experiment,idem:str|None=None) -> dict:
    """Queue real capture, generation, or ordered interventions. Poll job_status."""
    return {"job":client.run(spec.model_dump(),idem)}


@observed_tool()
def random_direction_run(spec:ResidualControlExperiment,idem:str|None=None) -> dict:
    """Run a calibrated seeded Gaussian residual control, applied to all prefill and decode positions."""
    return {"job":client.run(spec.model_dump(),idem)}


@observed_tool()
def activation_query(run:str,address:str,position:int) -> dict:
    return client.call("GET",f"runs/{run}/neuron",address=address,position=position)


@observed_tool()
def lens_decode(run:str,position:int,layer:int) -> dict:
    return client.call("GET",f"runs/{run}/frame",position=position,layer=layer)


@observed_tool()
def explanation_evidence(run:str,position:int,limit:int=8) -> list:
    return client.call("GET",f"runs/{run}/candidates",position=position,limit=limit)


@observed_tool()
def experiment_compare(a:str,b:str,position:int,target:int|None=None) -> dict:
    return client.call("GET","compare",a=a,b=b,position=position,target=target)


@observed_tool()
def training_submit(spec:Training,idem:str|None=None) -> dict:
    return client.call("POST","training",spec.model_dump(),idem=idem)


@observed_tool()
def inspect_evaluation(spec:InspectEvaluation) -> dict:
    return client.call("POST","inspect",spec.model_dump())


@observed_tool()
def dose_search(spec:DoseSearch) -> dict:
    return client.call("POST","search",spec.model_dump())


@observed_tool()
def model_edit(spec:WeightEdit) -> dict:
    return client.call("POST","weight-edits",spec.model_dump())


@observed_tool()
def model_compress(spec:Compression) -> dict:
    return client.call("POST","compression",spec.model_dump())


@observed_tool()
def benchmark_run(spec:Benchmark) -> dict:
    return client.call("POST","benchmarks",spec.model_dump())


@observed_tool()
def plugin_list() -> list:
    return client.call("GET","plugins")


@observed_tool()
def plugin_run(spec:ComponentCall) -> dict:
    return client.call("POST","components",spec.model_dump())


@observed_tool()
def checkpoint_compare(spec:CheckpointComparison) -> dict:
    return client.call("POST","checkpoint-comparisons",spec.model_dump())


@observed_tool()
def explanation_record(spec:Hypothesis) -> dict:
    return client.call("POST","hypotheses",spec.model_dump())


@observed_tool()
def tuned_lens_decode(spec:LensQuery) -> dict:
    return client.call("POST","lenses",spec.model_dump())


@observed_tool()
def evaluation_run(spec:Evaluation,idem:str|None=None) -> dict:
    return client.call("POST","evaluations",spec.model_dump(),idem=idem)


@observed_tool()
def analyzer_fit(spec:Fit,idem:str|None=None) -> dict:
    return client.call("POST","fits",spec.model_dump(),idem=idem)


@observed_tool()
def alignment_submit(spec:Alignment,idem:str|None=None) -> dict:
    return client.call("POST","alignment",spec.model_dump(),idem=idem)


@observed_tool()
def experiment_sweep(spec:Study,idem:str|None=None) -> dict:
    """Dose response, matched random control, attribution, ablation and recovery on independent prompts."""
    return client.call("POST","studies",spec.model_dump(),idem=idem)


@observed_tool()
def checkpoint_inspect(checkpoint:str) -> dict:
    return client.call("GET","checkpoints/"+checkpoint)


@observed_tool()
def job_status(job:str) -> dict:
    return client.call("GET","jobs/"+job)


@observed_tool()
def job_cancel(job:str) -> dict:
    return client.call("POST",f"jobs/{job}/cancel")


@observed_tool()
def scene_read() -> dict:
    return client.call("GET","scene")


@observed_tool()
def replay_seek(scene:Scene) -> dict:
    """Share the selected neuron, token and run with the browser using a revision."""
    return client.call("PUT","scene",scene.model_dump())


@mcp.resource("sandbox://runs/{run}")
def manifest(run:str) -> dict:
    return client.call("GET","runs/"+run)


@observed_tool()
def artifact_export(run:str) -> dict:
    client.call("GET","runs/"+run)
    return {"url":client.url+f"runs/{run}/export","type":"application/zip"}


@observed_tool(meta={"ui":{"resourceUri":"ui://model-sandbox/channel.html"}})
def scene_card() -> dict:
    """Open the interactive Model Sandbox neuron inspector in an MCP Apps host."""
    scene=client.call("GET","scene")
    if scene.get("run"):
        detail=client.call("GET",f"runs/{scene['run']}/neuron",address=scene["address"],position=scene["position"])
        return dict(scene=scene,value=detail["after"],stage=detail["tensor_stage"])
    return dict(scene=scene,status="请先打开一条运行记录")

@observed_tool()
def model_register(path:str)->dict:
    return client.call("POST","models/import",{"path":path})

@observed_tool()
def activation_branch(run:str,address:str,position:int,value:float,operation:str="clamp")->dict:
    m=client.call("GET","runs/"+run)
    layer=client.call("GET","resolve",run=run,address=address)["layer"]
    spec=m["spec"];spec["parent"]=run;spec["capture"]["layers"]=sorted(set([*m["layers"],layer]))
    spec["rules"].append(dict(op=operation,address=address,position=position,phase="prefill" if position<m["prompt_length"] else "decode",value=value,upper=value))
    return {"job":client.run(spec)}

@observed_tool()
def connection_edit(run:str,source:str,destination:str,value:float,kind:str="ffn_link")->dict:
    m=client.call("GET","runs/"+run);spec=m["spec"];spec["parent"]=run;spec["backend"]="native"
    existing=[e for e in spec.get("connections",[]) if (e["kind"],e["source"],e["destination"])!=(kind,source,destination)]
    spec["connections"]=[*existing,dict(kind=kind,source=source,destination=destination,value=value)]
    a=client.call("GET","resolve",run=run,address=source)
    b=client.call("GET","resolve",run=run,address=destination) if kind=="ffn_link" else a
    spec["capture"]["layers"]=sorted(set([*m["layers"],a["layer"],b["layer"]]))
    return {"job":client.run(spec)}

@observed_tool()
def cached_tensors(run:str,layer:int,position:int,start:int=0)->dict:
    return client.call("GET",f"runs/{run}/tensors",layer=layer,position=position,start=start)

@observed_tool()
def cache_inspect(run:str,address:str,position:int)->dict:
    return client.call("POST","diagnostic/kv",dict(run=run,address=address,position=position))

@observed_tool()
def projection_connections(run:str,address:str,position:int)->dict:
    return client.call("POST","diagnostic/weights",dict(run=run,address=address,position=position))

@observed_tool()
def observe_chat(conversation:str)->dict:
    return client.call("POST","observe-chat",dict(conversation=conversation))

@observed_tool()
def neuron_labels(run:str,address:str)->list:
    return client.call("GET",f"runs/{run}/labels",address=address)

@observed_tool()
def neuron_label(run:str,address:str,position:int,tag:str,level:str="假设",note:str="")->dict:
    return client.call("POST","labels",dict(run=run,address=address,position=position,tag=tag,level=level,note=note))

@observed_tool()
def chat_submit(model:str,messages:list[dict[str,str]],max_tokens:int=96,thinking:bool=False)->dict:
    return client.call("POST","chat",dict(model=model,messages=messages,max_tokens=max_tokens,thinking=thinking))

@observed_tool()
def chat_result(job:str)->dict:
    return client.call("GET","chat/"+job)

@observed_tool()
def activity_list(after:int=0,session:str|None=None)->list:
    return client.call("GET","activity",after=after,session=session)

@observed_tool()
def distributed_training(model:str,texts:list[str],steps:int=3)->dict:
    return client.call("POST","distributed-training",dict(model=model,texts=texts,steps=steps))


@mcp.resource("ui://model-sandbox/channel.html",mime_type="text/html;profile=mcp-app")
def channel_app() -> str:
    return (Path(__file__).parent/"channel_app.html").read_text(encoding="utf8")


if __name__=="__main__":
    mcp.run(transport="stdio")
