"""Trusted installed extensions. The manifest is discoverable without running a job."""
from functools import lru_cache
from importlib.metadata import entry_points

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from .contracts import Evaluation,Training


def _summary(args,progress):
    from .engine import record
    m=record(args["run"])
    return dict(type="metrics",title="记录摘要",items=[
        {"label":"已采集层","value":len(m["layers"])},{"label":"事件数","value":m["events"]},
        {"label":"记录耗时（秒）","value":m["seconds"]}])


def _score(args,progress):
    import uuid
    from .evaluation import evaluate
    from .jobs import owned_runtime
    return evaluate(uuid.uuid4().hex,Evaluation.model_validate(args),progress,owned_runtime)


def _train(args,progress):
    import uuid
    from .training import train
    return train(uuid.uuid4().hex,Training.model_validate(args),progress)


def _export(args,progress):
    from .engine import record
    record(args["run"])
    return {"href":f"/api/runs/{args['run']}/export","media_type":"application/zip"}


def _scale(x,params):
    return x*params["factor"]


def descriptor(kind,schema,handler,**extra):
    return dict(category=kind,version="1",interface_version=1,license="local-project",input_schema=schema,
                output_schema={"type":"object"},requirements=["local worker"],determinism="依赖模型快照、数值后端与输入",
                resource_estimate="按模型与请求估算",handler=handler,**extra)


@lru_cache(maxsize=1)
def catalog():
    run={"type":"object","properties":{"run":{"type":"string","pattern":"^[a-f0-9]{32}$"}},"required":["run"],"additionalProperties":False}
    items={"run_summary":descriptor("visualization",run,_summary),
           "fixed_completion":descriptor("scorer",Evaluation.model_json_schema(),_score),
           "local_training":descriptor("trainer",Training.model_json_schema(),_train),
           "replay_zip":descriptor("exporter",run,_export),
           "channel_scale":descriptor("intervention",{"type":"object","properties":{"factor":{"type":"number"}},"required":["factor"],"additionalProperties":False},
                                      _scale,supports_gradient=True,tensor_stage="native FFN projection input",order="experiment list order")}
    for ep in entry_points(group="model_sandbox.components"):
        if ep.name in items:raise ValueError(f"重复的组件名 {ep.name}")
        item=ep.load()()
        required={"category","version","interface_version","license","input_schema","output_schema","handler","requirements","determinism","resource_estimate"}
        if required-set(item) or item["interface_version"]!=1 or not callable(item["handler"]):raise ValueError(f"无效的组件 {ep.name}")
        Draft202012Validator.check_schema(item["input_schema"])
        items[ep.name]=item
    return items


def component(name,parameters,kind=None):
    item=catalog().get(name)
    if not item or (kind and item["category"]!=kind):raise ValueError("组件未注册或类别不匹配")
    try:Draft202012Validator(item["input_schema"]).validate(parameters)
    except ValidationError as e:raise ValueError(e.message) from e
    return item
