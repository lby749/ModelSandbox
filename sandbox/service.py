import json
import hashlib
import re
import shutil
import tempfile
import zipfile
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import jobs
from .compute import compute_status
from .contracts import Alignment,CheckpointComparison,ComponentCall,Evaluation,Experiment,Fit,Hypothesis,LensQuery,ModelLoad,Rule,Scene,Training,Study
from .contracts import Benchmark,Compression,DoseSearch,InspectEvaluation,WeightEdit
from .research import study
from .engine import probability_rows, arrays, execute, record, rules_for, run_dir
from .models import ROOT, SOURCE, STATE, describe, location, resolve,canonical,registered,import_model
from .training import train


@asynccontextmanager
async def lifespan(app):
    import os
    if os.environ.get("MODEL_SANDBOX_PORTABLE"):
        from .desktop_seed import seed_replay
        seed_replay()
    jobs.initialize()
    from .activity import initialize
    initialize()
    yield


app = FastAPI(title="Model Sandbox",version="1",lifespan=lifespan)
from .activity import Recorder,events as activity_events
app.add_middleware(Recorder)

@app.get("/api/compute")
def compute(verify:bool=False):
    return compute_status(jobs.runtime,verify)

@app.get("/api/compute/files/{name}")
def compute_file(name:str):
    from .cloud_bundle import cloud_file
    return cloud_file(name)

@app.get("/api/activity")
def activity_feed(after:int=0,limit:int=Query(96,ge=1,le=1000),session:str|None=None):
    return activity_events(after,limit,session)

@app.post("/api/activity/gesture")
def record_view(body:dict,request:Request):
    from .activity import FIELDS,emit
    action=body.get("action")
    if action not in ("检查通道","打开面板","回放位置","切换色标","相机取景","选择连接源","时间轴播放","时间轴暂停"):raise ValueError("不支持的界面操作")
    emit("GUI",request.headers.get("x-sandbox-session","local")[:80],action,{k:v for k,v in body.items() if k in FIELDS},{},200)
    return {"saved":True}
from .ddp import DistributedTraining,train_ddp

@app.post("/api/distributed-training")
def distributed_training(spec:DistributedTraining):
    return jobs.submit("distributed-training",spec,train_ddp)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=["localhost","127.0.0.1","testserver","[::1]"])


@app.exception_handler(ValueError)
async def invalid(request, exc):
    return JSONResponse({"detail":str(exc)},status_code=422)


@app.middleware("http")
async def local_origin(request:Request,call_next):
    if request.method not in ("GET","HEAD") and request.headers.get("origin") not in (None,str(request.base_url).rstrip("/")):
        return JSONResponse({"detail":"仅接受本地同源写入"},status_code=403)
    return await call_next(request)


@app.get("/api/models")
def models():
    items = []
    for key,path in {**SOURCE,**registered()}.items():
        if (path/"config.json").exists():
            cfg = json.loads((path/"config.json").read_text())
            evidence = ROOT/"evidence"/f"{key}.json"
            verified = json.loads(evidence.read_text(encoding="utf8")).get("passed",False) if evidence.exists() else False
            items.append(dict(key=key,name=path.name,path=str(path),family=cfg["model_type"],tested=verified))
    for path in sorted((STATE/"checkpoints").glob("ck-*/training.json")):
        items.append(dict(key=path.parent.name,path=str(path.parent),family="gpt2",tested=False))
    return items


@app.post("/api/models/import")
def register_folder(body:dict[str,str]):
    return import_model(body.get("path",""))


from .inspectors import Lookup,Annotation,annotate,labels,tensor_info,diagnostic
from .chat import Chat,generate,observe,conversation

@app.get("/api/runs/{run}/parameter-changes")
def parameter_changes(run:str,layer:int):
    from .inspectors import channel_changes
    rec=record(run);model=rec["model"]
    if not 0<=layer<model["layers"]:raise ValueError("层号越界")
    deltas=channel_changes(model["key"],model["snapshot"],layer)
    return {"layer":layer,"available":deltas is not None,"channels":[i for i,x in enumerate(deltas or []) if x>0]}
from .contracts import Contract,Capture

@app.get("/api/conversations")
def chat_history(model:str):
    from .chat import desktop_history
    return desktop_history(model)

class ConversationRef(Contract):
    conversation:str
    capture:Capture=Capture()

@app.post("/api/chat")
def chat_submit(spec:Chat):
    return jobs.submit("chat",spec,lambda j,s,p:generate(j,s,jobs.owned_runtime(s.model),p))

@app.get("/api/chat/{job}")
def chat_read(job:str):
    return conversation(job)

@app.post("/api/observe-chat")
def observe_chat(spec:ConversationRef):
    model=conversation(spec.conversation)["model"]
    return jobs.submit("observe-chat",spec,lambda j,s,p:observe(j,s.model_dump(),jobs.owned_runtime(model),p))

@app.post("/api/labels")
def label_change(spec:Annotation):
    return annotate(spec)

@app.get("/api/runs/{run}/labels")
def label_list(run:str,address:str|None=None):
    return labels(run,address)

@app.get("/api/runs/{run}/tensors")
def inspect_tensors(run:str,layer:int,position:int,start:int=Query(0,ge=0),limit:int=Query(12,ge=1,le=256)):
    return tensor_info(run,layer,position,start,limit)

@app.post("/api/diagnostic/{kind}")
def inspect_model(kind:str,spec:Lookup):
    if kind not in ("weights","kv"):raise ValueError("未知诊断项")
    key=record(spec.run)["model"]["key"]
    return jobs.submit("inspect-"+kind,spec,lambda j,s,p:diagnostic(j,s,jobs.owned_runtime(key),p,kind))


@app.get("/api/inventory")
def inventory():
    records=[]
    for p in sorted((ROOT/"evidence").glob("*.json")):
        doc=json.loads(p.read_text(encoding="utf8"))
        if isinstance(doc,dict) and "passed" in doc and ("model" in doc or "architecture" in doc):
            records.append(dict(id=p.stem,operation=doc.get("operation","原生 FFN 观测与干预"),evidence=doc))
    archive=ROOT/"docs/compatibility/historical-models.json"
    return dict(measured=records,historical=json.loads(archive.read_text(encoding="utf8")) if archive.exists() else [])


@app.get("/api/model/{key}")
def model(key:str):
    return describe(key)

@app.get("/api/settings/colors")
def palette_read():
    with jobs.db() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS ui_settings(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
        row=conn.execute("SELECT value FROM ui_settings WHERE key='colors'").fetchone()
    return json.loads(row[0]) if row else {}

@app.put("/api/settings/colors")
def palette_write(colors:dict[str,str]):
    keys={"background","panel","text","accent","canvas","grid","structure","low","zero","high","missing","training","activation","ablation","connection","view","tag"}
    if colors.keys()-keys or any(not re.fullmatch(r"#[0-9a-fA-F]{6}",v) for v in colors.values()):raise ValueError("颜色需要六位十六进制值")
    with jobs.db() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS ui_settings(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
        conn.execute("INSERT OR REPLACE INTO ui_settings(key,value) VALUES('colors',?)",(json.dumps(colors),))
    return colors

@app.get("/api/model/{key}/structure")
def model_structure(key:str):
    from .models import structure
    return structure(key)

from .contracts import CaptureSettings

@app.get("/api/settings/capture")
def capture_settings():
    with jobs.db() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS ui_settings(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
        row=conn.execute("SELECT value FROM ui_settings WHERE key='capture'").fetchone()
    return CaptureSettings.model_validate_json(row[0]) if row else CaptureSettings()

@app.put("/api/settings/capture")
def save_capture_settings(settings:CaptureSettings):
    with jobs.db() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS ui_settings(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
        conn.execute("INSERT OR REPLACE INTO ui_settings(key,value) VALUES('capture',?)",(settings.model_dump_json(),))
    return settings


@app.post("/api/model-load")
def model_load(spec:ModelLoad):
    return jobs.submit("load",spec,lambda j,s,p:jobs.owned_runtime(s.model).meta)


@app.post("/api/validate")
def validate(spec:Experiment):
    meta=describe(spec.model)
    from .engine import validate_residual_control
    validate_residual_control(spec,meta)
    addresses=[resolve(meta,rule.address) for rule in spec.rules]
    if spec.capture.layers and any(not 0<=i<meta["layers"] for i in spec.capture.layers):raise ValueError("采集层越界")
    return dict(model_snapshot=meta["snapshot"],addresses=addresses,order=list(range(len(addresses))),spec=spec.model_dump(),
                execution_validation="加载分词器后检查序列长度、来源切片、内存与干预位置")


@app.get("/api/resolve")
def address(address:str,model:str|None=None,run:str|None=None):
    if run is not None:return resolve(record(run)["model"],address)
    if model is None:raise ValueError("请选择模型或回放记录")
    return resolve(describe(model),address)


@app.post("/api/experiments")
def experiment(spec:Experiment,idem:str|None=None):
    location(spec.model)
    return jobs.submit("experiment",spec,lambda job,s,p: execute(job,s,jobs.owned_runtime(s.model,s.backend),p),idem)


@app.post("/api/training")
def training(spec:Training,idem:str|None=None):
    return jobs.submit("training",spec,train,idem)


@app.post("/api/studies")
def research(spec:Study,idem:str|None=None):
    return jobs.submit("study",spec,lambda job,s,p: study(job,s,jobs.owned_runtime(s.model),p),idem)


@app.post("/api/alignment")
def alignment(spec:Alignment,idem:str|None=None):
    from .alignment import isolated
    return jobs.submit("alignment",spec,isolated,idem)


@app.post("/api/search")
def optimized_search(spec:DoseSearch,idem:str|None=None):
    from .search import optimize
    return jobs.submit("search",spec,lambda j,s,p:optimize(j,s,jobs.owned_runtime(s.model),p),idem)


@app.post("/api/weight-edits")
def weight_edit(spec:WeightEdit,idem:str|None=None):
    from .upstream_tasks import edit
    return jobs.submit("EasyEdit",spec,edit,idem)


@app.post("/api/compression")
def compression(spec:Compression,idem:str|None=None):
    from .upstream_tasks import compress
    return jobs.submit("LLM Compressor",spec,compress,idem)


@app.post("/api/benchmarks")
def benchmark(spec:Benchmark,idem:str|None=None):
    from .upstream_tasks import benchmark
    return jobs.submit("LM Evaluation Harness",spec,benchmark,idem)


@app.post("/api/inspect")
def inspect_eval(spec:InspectEvaluation,idem:str|None=None):
    from .upstream_tasks import inspect_generations
    return jobs.submit("Inspect AI",spec,inspect_generations,idem)


@app.get("/api/plugins")
def plugins():
    from .analysis_plugins import registry
    from .extensions import catalog
    return [manifest for manifest,_ in registry().values()]+[dict(name=name,**{k:v for k,v in p.items() if k!="handler"}) for name,p in catalog().items()]


@app.post("/api/components")
def invoke_component(spec:ComponentCall,idem:str|None=None):
    from .extensions import component
    item=component(spec.name,spec.parameters)
    if item["category"] not in ("visualization","scorer","trainer","exporter"):raise ValueError("该组件通过模型或干预注册入口使用")
    return jobs.submit("component",spec,lambda j,s,p:item["handler"](s.parameters,p),idem)


@app.post("/api/checkpoint-comparisons")
def checkpoint_comparison(spec:CheckpointComparison):
    from .comparison import mechanism
    return jobs.submit("checkpoint-compare",spec,lambda j,s,p:mechanism(j,s,p,jobs.owned_runtime))


@app.post("/api/hypotheses")
def hypothesis(spec:Hypothesis):
    import uuid
    from .comparison import explain
    return explain(uuid.uuid4().hex,spec)


@app.post("/api/fits")
def analyze(spec:Fit,idem:str|None=None):
    from .analysis_plugins import fit,registry
    if spec.method not in registry():raise ValueError("分析插件未注册")
    return jobs.submit("fit",spec,lambda job,s,p:fit(job,s,jobs.owned_runtime(record(s.discovery[0])["model"]["key"]),p),idem)


@app.post("/api/evaluations")
def evaluation(spec:Evaluation,idem:str|None=None):
    from .evaluation import evaluate
    return jobs.submit("evaluation",spec,lambda j,s,p:evaluate(j,s,p,jobs.owned_runtime),idem)


@app.get("/api/runs/{run}/lenses")
def lenses(run:str,layer:int):
    snapshot=record(run)["model"]["snapshot"]
    items=[]
    for p in (STATE/"fits").glob("*/fit.json"):
        fit=json.loads(p.read_text(encoding="utf8"))
        if fit["snapshot"]==snapshot and fit["spec"]["method"]=="tuned_lens" and fit["spec"]["layer"]==layer:
            items.append(fit["fit"])
    return items


@app.post("/api/lenses")
def tuned(spec:LensQuery):
    from .analysis_plugins import decode_fitted
    return jobs.submit("lens",spec,lambda j,s,p:decode_fitted(j,s,jobs.owned_runtime(record(s.run)["model"]["key"]),p),
                       f"lens:{spec.fit}:{spec.run}:{spec.position}")


@app.post("/api/runs/{run}/track")
def track(run:str):
    """Mirror a completed record into the local MLflow tracking database."""
    from mlflow import MlflowClient
    m=record(run)
    client=MlflowClient(tracking_uri="sqlite:///"+(STATE/"mlflow.sqlite").as_posix())
    experiment=client.get_experiment_by_name("Model Sandbox")
    exp=experiment.experiment_id if experiment else client.create_experiment("Model Sandbox",artifact_location=(STATE/"mlflow-artifacts").as_uri())
    item=client.create_run(exp,tags={"sandbox_run":run,"snapshot":m["model"]["snapshot"]})
    key=item.info.run_id
    client.log_param(key,"model",m["model"]["key"])
    client.log_metric(key,"seconds",m["seconds"])
    client.log_metric(key,"recorded_positions",len(m["ids"]))
    client.log_artifact(key,str(run_dir(run)/"manifest.json"))
    client.set_terminated(key)
    return dict(tracking_id=key,experiment=exp,source_run=run)


@app.get("/api/jobs/{job}")
def job_status(job:str):
    return jobs.status(job)


@app.post("/api/jobs/{job}/cancel")
def cancel(job:str):
    with jobs.db() as con:
        con.execute("UPDATE jobs SET cancel=1 WHERE id=? AND status IN ('queued','running','paused')",(job,))
    return jobs.status(job)


@app.post("/api/jobs/{job}/pause")
def pause_compute(job:str,paused:bool):
    with jobs.db() as con:
        row=con.execute("SELECT kind FROM jobs WHERE id=?",(job,)).fetchone()
        if not row or row["kind"] not in ("experiment","study","training","fit","evaluation"):
            raise ValueError("当前 worker 未声明可暂停的计算边界")
        con.execute("UPDATE jobs SET pause=? WHERE id=? AND status IN ('queued','running','paused')",(int(paused),job))
    return jobs.status(job)


@app.get("/api/runs")
def runs(q:str=Query("",max_length=256),model:str|None=None,limit:int=Query(200,ge=1,le=200)):
    manifests = sorted((STATE/"runs").glob("*/manifest.json"),key=lambda p:p.stat().st_mtime,reverse=True)
    out = []
    query=q.strip().casefold()
    for p in manifests:
        m = record(p.parent.name)
        if model is not None and m["model"]["key"]!=model:continue
        row=dict(run=m["run"],prompt=m["spec"]["prompt"],model=m["model"]["key"],parent=m["spec"]["parent"])
        if query and query not in " ".join([row["run"],row["prompt"],row["model"],"分支" if row["parent"] else "基线"]).casefold():continue
        out.append(row)
        if len(out)==limit:break
    return out


@app.get("/api/runs/{run}")
def get_record(run:str):
    return record(run)


def check_position(m,position,layer=None):
    if not 0<=position<len(m["ids"]):
        raise ValueError("Token 位置越界")
    if layer is not None and layer not in m["layers"]:
        raise ValueError("该层未采集")


@app.get("/api/runs/{run}/frame")
def frame(run:str,position:int,layer:int):
    m = record(run)
    check_position(m,position,layer)
    if m["spec"]["capture"].get("profile")=="minimal":return dict(position=position,layer=layer,lens=None,final=None,sampling=None)
    row = probability_rows(run)[position]
    return dict(position=position,layer=layer,lens=row["lens"].get(str(layer)),final=row["final"],sampling=row["sampling"])


@lru_cache(maxsize=32)
def calibration_stats(run,layer):
    # Completed runs are immutable. Repeated seeks use the very same calibration.
    m=record(run)
    store=arrays(run);cols=getattr(store,"channels",None)
    if hasattr(store,"index"):
        ids=[store.channels_at(layer,p) for p in range(m["prompt_length"])]
        cols=np.unique(np.concatenate(ids))
    sample=store[f"pre/{layer}"][:m["prompt_length"],slice(None) if cols is None else cols].astype(np.float64)
    valid=np.isfinite(sample)
    count=valid.sum(0)
    mean=np.where(valid,sample,0).sum(0)/np.maximum(count,1)
    sd=np.sqrt(np.where(valid,(sample-mean)**2,0).sum(0)/np.maximum(count,1))
    usable=(count>=2)&(sd>0)
    if cols is None:return mean,sd,usable
    width=m["model"]["width"];mu=np.zeros(width);sigma=np.zeros(width);valid_cols=np.zeros(width,bool)
    mu[cols]=mean;sigma[cols]=sd;valid_cols[cols]=usable
    return mu,sigma,valid_cols


@app.get("/api/runs/{run}/colors")
def colors(run:str,position:int,baseline:bool=False,standardized:bool=False,compact:bool=False,layers:str|None=None,calibration:str|None=None,sampled:bool=False):
    m = record(run)
    check_position(m,position)
    store = arrays(run)
    total=m["model"]["layers"]
    if layers is not None and not compact:raise ValueError("按层取色需要 compact=true")
    selected=(m["layers"] if layers is None else sorted(set(map(int,layers.split(","))))) if compact else list(range(total))
    if not selected or min(selected)<0 or max(selected)>=total:raise ValueError("颜色切片层号越界")
    width=m["model"]["width"];cols=getattr(store,"channels",None) if compact and sampled else None
    if compact and sampled and hasattr(store,"index"):
        parts=[]
        source_id=calibration or m["spec"].get("parent") or run
        if standardized and source_id not in (run,m["spec"].get("parent")):raise ValueError("标定来源无效")
        source=record(source_id) if standardized else m
        for i in selected:
            ids=store.channels_at(i,position)
            values=store[f"{'pre' if baseline else 'post'}/{i}"][position,ids] if len(ids) else np.empty(0,np.float32)
            if standardized and len(ids):
                if i not in source["layers"]:values[:]=np.nan
                else:
                    avg,sd,valid=calibration_stats(source_id,i)
                    values=np.divide(values-avg[ids],sd[ids],where=valid[ids],out=np.full(len(ids),np.nan))
            parts.extend((np.asarray([len(ids)],"<u4").tobytes(),ids.astype("<u4").tobytes(),values.astype("<f4").tobytes()))
        return Response(b"".join(parts),media_type="application/octet-stream",headers={"X-Color-Format":"sparse-v2",
                        "X-Layer-Indices":",".join(map(str,selected)),"X-Channel-Count":str(width)})
    selector=slice(None) if cols is None else cols
    matrix = np.full((len(selected),width if cols is None else len(cols)),np.nan,dtype="<f4")
    for row,i in enumerate(selected):
        if i in m["layers"]:matrix[row] = store[f"{'pre' if baseline else 'post'}/{i}"][position,selector]
    if standardized:
        calibration=calibration or m["spec"].get("parent") or run
        if calibration not in (run,m["spec"].get("parent")):raise ValueError("标定运行须为当前运行或直接父运行")
        source=m if calibration==run else record(calibration)
        for row,i in enumerate(selected):
            if i not in source["layers"]:
                matrix[row]=np.nan
                continue
            mean,sd,usable=calibration_stats(source["run"],i)
            avg,spread,valid=mean[selector],sd[selector],usable[selector]
            matrix[row]=np.divide(matrix[row]-avg,spread,out=np.full_like(spread,np.nan),where=valid)
    headers={"X-Layer-Indices":",".join(map(str,selected)),"X-Channel-Count":str(width)}
    prefix=b""
    if cols is not None:
        headers["X-Color-Format"]="sparse-v1"
        prefix=np.asarray([len(cols)],dtype="<u4").tobytes()+cols.astype("<u4").tobytes()
    return Response(prefix+matrix.tobytes(),media_type="application/octet-stream",headers=headers)


@app.get("/api/runs/{run}/neuron")
def neuron(run:str,address:str,position:int):
    m = record(run)
    a = resolve(m["model"],address)
    i,n = a["layer"],a["flat_channel"]
    check_position(m,position,i)
    s = arrays(run)
    series = s[f"post/{i}"][:len(m["ids"]),n]
    valid=series[np.isfinite(series)]
    number=lambda v:float(v) if np.isfinite(v) else None
    execution="executed" if np.isfinite(series[position]) else "nonfinite"
    routes=None
    if a["expert"] is not None:
        if f"route_ids/{i}" in s:
            routes=s[f"route_ids/{i}"][position].tolist()
            if a["expert"] not in routes:execution="unrouted"
        elif not np.isfinite(series[position]):execution="route_not_recorded"
    cap=m["spec"]["capture"]
    if m.get("capture_format"):
        sampled=s.sampled(position,n,i)
    else:
        sampled=((cap.get("channels") is None or n in cap["channels"]) and
                 (cap.get("positions") is None or position in cap["positions"]) and position%cap.get("every",1)==0)
    if cap.get("statistics_only") or (not sampled and execution!="unrouted"):execution="not_captured"
    error_bound=(s.error_bound(i,position,n) if hasattr(s,"error_bound") else 0.) if execution=="executed" else None
    return dict(**a,importance=s.score(i,position,n) if sampled and hasattr(s,'score') else None,storage_error_bound=error_bound,before=number(s[f"pre/{i}"][position,n]),after=number(series[position]),series=[number(v) for v in series],
                execution=execution,route_ids=routes,mean=float(valid.mean()) if len(valid) else None,
                min=float(valid.min()) if len(valid) else None,max=float(valid.max()) if len(valid) else None)


@app.get("/api/runs/{run}/candidates")
def candidates(run:str,position:int,limit:int=Query(8,ge=1,le=100)):
    m = record(run)
    check_position(m,position)
    s = arrays(run)
    rows = []
    for i in m["layers"]:
        cols=s.channels_at(i,position) if hasattr(s,"channels_at") else None
        vals=s[f"post/{i}"][position,slice(None) if cols is None else cols]
        if hasattr(s,"score"):
            for n,v in zip(cols,vals):
                if np.isfinite(v):rows.append(dict(address=canonical(m["model"],i,int(n)),value=float(v),score=s.score(i,position,n)))
            continue
        for n in np.argsort(-np.abs(vals),kind="stable")[:limit]:
            if np.isfinite(vals[n]):rows.append(dict(address=canonical(m["model"],i,int(n if cols is None else cols[n])),value=float(vals[n])))
    return sorted(rows,key=lambda row:-row.get("score",abs(row["value"])))[:limit]


@app.get("/api/compare")
def compare(a:str,b:str,position:int,target:int|None=None):
    left,right = record(a),record(b)
    check_position(left,position)
    check_position(right,position)
    same_snapshot=left["model"]["snapshot"]==right["model"]["snapshot"]
    tokenizer=left["model"]["files"].get("tokenizer.json")
    if (not same_snapshot and (not tokenizer or tokenizer!=right["model"]["files"].get("tokenizer.json"))) or left["model"]["vocab"]!=right["model"]["vocab"]:
        raise ValueError("词表不匹配")
    first = next((i for i,(x,y) in enumerate(zip(left["ids"],right["ids"])) if x!=y),None)
    if first is not None and position>=first:
        raise ValueError(f"输入在位置 {first} 分叉，当前前缀不可比")
    if any(x["spec"]["capture"].get("profile")=="minimal" for x in (left,right)):
        return dict(target=target,before=None,after=None,delta=None,total_variation=None,probability_scope="极简仅保存通道峰值",first_divergence=first,position=position)
    if left.get("capture_format") or right.get("capture_format"):
        left_row=probability_rows(a)[position]["final"];right_row=probability_rows(b)[position]["final"]
        if target is None:target=left_row["top"][0]["id"]
        if not 0<=target<left["model"]["vocab"]:raise ValueError("目标词表 ID 越界")
        def saved_probability(manifest,row):
            if row.get("target")==target:return row["p"]
            for item in row["top"]:
                if item["id"]==target:return item["p"]
            if not manifest.get("capture_format"):return float(arrays(manifest["run"])["final"][position,target])
            return None
        px=saved_probability(left,left_row);py=saved_probability(right,right_row)
        return dict(target=target,before=px,after=py,delta=py-px if px is not None and py is not None else None,
                    total_variation=None,probability_scope="Top-8 与指定目标；完整总变差需双方完整记录",first_divergence=first,position=position)
    x,y = arrays(a)["final"][position],arrays(b)["final"][position]
    if target is None: target = int(x.argmax())
    if not 0<=target<len(x): raise ValueError("目标词表 ID 越界")
    return dict(target=target,before=float(x[target]),after=float(y[target]),delta=float(y[target]-x[target]),
                total_variation=float(np.abs(x-y).sum()/2),first_divergence=first,position=position)


@app.get("/api/runs/{run}/observation")
def observation(run:str,address:str,position:int,download:bool=False):
    current=record(run)
    child=neuron(run,address,position)
    parent_id=current["spec"].get("parent")
    parent=record(parent_id) if parent_id else None
    first=None
    reason=None
    reference=None
    prediction=None
    if parent:
        first=next((i for i,(a,b) in enumerate(zip(parent["ids"],current["ids"])) if a!=b),None)
        if parent["model"]["snapshot"]!=current["model"]["snapshot"]:reason="模型快照不同"
        elif position>=len(parent["ids"]):reason=f"父运行止于 Token {len(parent['ids'])-1}"
        elif first is not None and position>=first:reason=f"两条输入前缀从 Token {first} 开始不同"
        else:
            target=current["spec"].get("target")
            prediction=compare(parent_id,run,position,target)
            if prediction.get("target") is None:prediction["target_selection"]="未保存概率"
            else:prediction["target_selection"]="实验指定" if target is not None else "父运行概率最高的下一词"
            if child["layer"] in parent["layers"]:
                data=neuron(parent_id,address,position)
                reference={k:data[k] for k in ("before","after","execution","storage_error_bound")}
            else:reference={"before":None,"after":None,"execution":"layer_not_captured"}
    delta=None
    if reference and child["execution"]==reference["execution"]=="executed":
        delta=child["after"]-reference["after"]
    result=dict(run=run,address=child["address"],position=position,token=current["tokens"][position],
                parent=parent_id,first_divergence=first,reason=reason,current=child,reference=reference,
                activation_delta=delta,delta_error_bound=(child['storage_error_bound']+reference['storage_error_bound']) if delta is not None else None,prediction=prediction)
    if not download:return result
    def provenance(m):
        return {"run":m["run"],"snapshot":m["model"]["snapshot"],"model":m["model"]["key"],"files":m["model"]["files"],
                "backend":m["backend"],"spec":m["spec"],"token_ids_through_position":m["ids"][:position+1],
                "recorded_layers":m["layers"],"tensor_stage":m["model"]["stage"],"capture_format":m.get("capture_format") or m.get("full_storage",{"profile":"full","precision":"fp32"})}
    result.update(schema="model-sandbox.observation.v1",current_run=provenance(current),
                  parent_run=provenance(parent) if parent else None,labels=labels(run,child["address"]),
                  activation_delta_definition="child post minus direct parent post at identical prefix",
                  probability_definition="next-token probability from raw softmax",unit="one token position in one prompt")
    name=f"observation-{run[:12]}-{child['address']}-t{position}.json"
    return JSONResponse(result,headers={"Content-Disposition":f'attachment; filename="{name}"'})


@app.get("/api/studies/{study_id}/evidence")
def study_evidence(study_id:str):
    folder=STATE/"studies"/run_dir(study_id).name
    path=folder/"evidence.parquet"
    if not path.is_file():raise ValueError("找不到研究证据")
    return FileResponse(path,filename=f"study-{study_id}-evidence.parquet")


@app.get("/api/studies")
def saved_studies(model:str,address:str):
    found=[]
    for path in sorted((STATE/"studies").glob("*/study.json"),key=lambda p:p.stat().st_mtime,reverse=True):
        item=json.loads(path.read_text(encoding="utf8"))
        if item["spec"]["model"]==model and item["address"]["address"]==address:
            found.append({"study":item["study"],"snapshot":item["snapshot"],"target":item["spec"]["target"]})
        if len(found)==40:break
    return found


@app.get("/api/studies/{study_id}")
def saved_study(study_id:str):
    path=STATE/"studies"/run_dir(study_id).name/"study.json"
    if not path.is_file():raise ValueError("找不到研究记录")
    return json.loads(path.read_text(encoding="utf8"))


@app.get("/api/runs/{run}/events")
def events(run:str,after:int=-1,limit:int=Query(64,ge=1,le=512)):
    folder=run_dir(run)
    if (folder/"manifest.json").exists():
        if record(run)["spec"]["capture"].get("profile")=="minimal":return []
        source=folder/"events.parquet"
    elif (folder/"cursor.json").exists():
        cursor=json.loads((folder/"cursor.json").read_text())
        source=[folder/f"step-{step:03d}.parquet" for step in range(cursor["step"]+1)]
    else:
        jobs.status(run)
        return []
    table = pq.read_table(source,filters=[("seq",">",after)])
    return table.slice(0,limit).to_pylist()


@app.get("/api/live/{job}")
def live_frame(job:str):
    state=jobs.status(job)
    folder=run_dir(job)
    cursor=folder/"cursor.json"
    if not cursor.exists():return dict(status=state["status"],cursor=None)
    committed=json.loads(cursor.read_text(encoding="utf8"))
    if "frame" in committed:
        row=committed.pop("frame")
        return dict(status=state["status"],cursor=committed,final=row["final"],sampling=row["sampling"])
    rows=json.loads((folder/f"step-{committed['step']:03d}.json").read_text(encoding="utf8"))
    return dict(status=state["status"],cursor=committed,final=rows[-1]["final"],sampling=rows[-1]["sampling"])


@app.get("/api/runs/{run}/export")
def export(run:str):
    record(run)
    folder = Path(tempfile.mkdtemp(prefix="model-sandbox-export-"))
    archive = folder / f"{run}.zip"
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_STORED) as bundle:
        checksums={}
        for file in run_dir(run).rglob("*"):
            if file.is_file():
                name=file.relative_to(run_dir(run)).as_posix()
                bundle.write(file,name)
                with file.open("rb") as stream:checksums[name]=hashlib.file_digest(stream,"sha256").hexdigest()
        bundle.writestr("SHA256.json",json.dumps(checksums,indent=2))
    return FileResponse(archive,filename=archive.name,background=BackgroundTask(shutil.rmtree,folder))


@app.get("/api/scene")
def scene():
    with jobs.db() as con:
        row = con.execute("SELECT * FROM scene WHERE id=1").fetchone()
    return {**json.loads(row["data"]),"revision":row["revision"]}


@app.put("/api/scene")
def update_scene(state:Scene):
    m = record(state.run)
    a = resolve(m["model"],state.address)
    check_position(m,state.position,a["layer"])
    ranges=state.ranges or [(a["layer"],a["flat_channel"],a["flat_channel"])]
    if any(i not in m["layers"] or not 0<=start<=end<m["model"]["width"] for i,start,end in ranges):
        raise ValueError("选择区间超出采集层或快照通道范围")
    if state.focus is not None and state.focus>=m["model"]["layers"]:raise ValueError("聚焦层越界")
    if state.camera is not None and max(abs(v) for v in state.camera)>10000:raise ValueError("相机位置超出场景范围")
    data = dict(run=state.run,address=a["address"],position=state.position,ranges=ranges,camera=state.camera,focus=state.focus,layout=state.layout)
    with jobs.db() as con:
        if not con.execute("UPDATE scene SET revision=revision+1,data=? WHERE id=1 AND revision=?",(json.dumps(data),state.revision)).rowcount:
            raise HTTPException(409,"场景已更新，请刷新选择")
    return {**data,"revision":state.revision+1}


@app.get("/api/checkpoints/{key}")
def checkpoint(key:str):
    path = location(key)/"training.json"
    if not path.exists(): raise ValueError("该快照没有训练记录")
    return json.loads(path.read_text(encoding="utf8"))


if (ROOT/"apps/web/dist").exists():
    app.mount("/",StaticFiles(directory=ROOT/"apps/web/dist",html=True),name="web")
