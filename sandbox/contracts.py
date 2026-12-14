from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Rule(Contract):
    address: str
    op: Literal["zero", "add", "scale", "clamp", "replace", "mean","tk_z_median_add","residual_median_add","plugin"]
    algorithm:str|None=None
    parameters:dict=Field(default_factory=dict)
    value: float = 0
    upper: float = 1
    position: int | Literal["all", "last"] = "last"
    phase: Literal["prefill", "decode", "both"] = "prefill"
    source: str | None = None
    source_position: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def check(self):
        if isinstance(self.position, int) and self.position < 0:
            raise ValueError("Token 位置从零开始")
        if self.op == "clamp" and self.value > self.upper:
            raise ValueError("下限大于上限")
        if self.op in ("replace", "mean","tk_z_median_add","residual_median_add") and not self.source:
            raise ValueError("替换需要指定来源运行")
        return self


class CaptureSettings(Contract):
    profile:Literal["compact","minimal","full"]="compact"
    top_channels:int=Field(default=8,ge=1,le=64)
    precision:Literal["fp4","int8","fp16","bf16","fp32"]="int8"
    budget_kib:int=Field(default=128,ge=16,le=1024)

    @model_validator(mode="after")
    def full_precision(self):
        if self.profile=="full" and "precision" not in self.model_fields_set:self.precision="fp32"
        return self

class Capture(CaptureSettings):
    layers: list[int] | None = None
    channels: list[int] | None = Field(default=None,min_length=1,max_length=8192)
    positions: list[int] | None = Field(default=None,min_length=1,max_length=512)
    every: int=Field(default=1,ge=1,le=512)
    statistics_only:bool=False
    max_mib: int = Field(default=256, ge=1, le=1024)

    @model_validator(mode="after")
    def validate_peak_capture(self):
        if self.profile == "minimal" and self.statistics_only:
            raise ValueError("极简档需要保留峰值通道读数，仅统计请使用轻量档")
        return self


class ModelLoad(Contract):
    model:str


class ComponentCall(Contract):
    name:str=Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    parameters:dict=Field(default_factory=dict)


class Connection(Contract):
    kind:Literal["ffn_link","projection"]
    source:str
    destination:str
    value:float=Field(ge=-10000,le=10000)
    position:int|Literal["all"]= "all"


class ResidualDirection(Contract):
    """Seeded Gaussian control at the output of the dense FFN projection."""
    layer: int = Field(ge=0)
    source: str = Field(pattern=r"^[a-f0-9]{32}$")
    seed: int = Field(ge=0, le=2**32-1)
    dose: float = Field(description="The write norm is abs(dose) times the calibrated median.")


class Experiment(Contract):
    model: str = "tiny"
    backend:Literal["auto","native","transformerlens","nnsight"]="auto"
    prompt: str = Field(min_length=1, max_length=4096)
    input_ids:list[int]|None=Field(default=None,min_length=1,max_length=512)
    input_prompt_length:int|None=Field(default=None,ge=1,le=512)
    chat_source:str|None=None
    rules: list[Rule] = Field(default_factory=list, max_length=128)
    connections:list[Connection]=Field(default_factory=list,max_length=64)
    parent: str | None = None
    steps: int = Field(default=0, ge=0, le=32)
    seed: int = Field(default=42, ge=0, le=2**32-1)
    temperature: float = Field(default=1, gt=0, le=10)
    top_k: int = Field(default=40, ge=0)
    top_p: float = Field(default=1, gt=0, le=1)
    capture: Capture = Field(default_factory=Capture)
    target: int | None = Field(default=None, ge=0)
    max_seconds:int=Field(default=1800,ge=1,le=86400)
    residual_control: ResidualDirection | None = None

    @model_serializer(mode="wrap")
    def serialize_experiment(self, handler):
        data = handler(self)
        if self.residual_control is None:
            data.pop("residual_control", None)
        return data


class ResidualControlExperiment(Experiment):
    residual_control: ResidualDirection


class Training(Contract):
    model: str = "tiny"
    method: Literal["continue", "scratch", "freeze", "sft", "lora", "prune", "edit", "distill","nf4"] = "continue"
    texts: list[str] = Field(min_length=1,max_length=64)
    steps: int = Field(default=2, ge=1, le=100)
    lr: float = Field(default=.0001, gt=0, le=0.1)
    seed: int = 42
    resume: str | None = None
    address: str = "L0N0"
    amount: float = Field(default=.1, ge=0, le=1)
    training_rules:list[Rule]=Field(default_factory=list,max_length=32)
    capture_every:int=Field(default=1,ge=1,le=100)


class Scene(Contract):
    run: str
    address: str
    position: int = Field(ge=0)
    revision: int = Field(ge=0)
    ranges:list[tuple[int,int,int]]=Field(default_factory=list,max_length=8192)
    camera:tuple[float,float,float,float,float,float]|None=None
    focus:int|None=Field(default=None,ge=0)
    layout:Literal["horizontal-stack"]|None=None


class Study(Contract):
    model: str = "tiny"
    address: str
    prompts: list[str] = Field(min_length=1,max_length=48)
    holdout: list[str] = Field(default_factory=list,max_length=48)
    target: int = Field(ge=0)
    doses: list[float] = Field(default_factory=lambda:[-1.,0.,1.],min_length=1,max_length=16)
    seed: int = 17
    max_forwards: int = Field(default=400,ge=1,le=2000)

    @model_validator(mode="after")
    def split(self):
        texts=self.prompts+self.holdout
        if len(self.doses)!=len(set(self.doses)):
            raise ValueError("剂量值需唯一，同一提示的重复剂量不能计为独立样本")
        if len(texts)!=len(set(texts)) or any(not p.strip() for p in texts):
            raise ValueError("发现集和留出集需使用不重复的非空提示")
        if len(texts)*(len(self.doses)*2+3)>self.max_forwards:
            raise ValueError("超出指定前向次数预算")
        return self


class Alignment(Contract):
    model: Literal["tiny-bpe"]="tiny-bpe"
    method: Literal["sft","dpo","reward","grpo","qlora","distill"]
    samples: list[dict[str,str]]=Field(min_length=2,max_length=128)
    steps: int=Field(default=1,ge=1,le=64)
    lr: float=Field(default=.0001,gt=0,le=.01)
    seed:int=42

    @model_validator(mode="after")
    def fields(self):
        required={"sft":{"text"},"qlora":{"text"},"dpo":{"prompt","chosen","rejected"},
                  "reward":{"chosen","rejected"},"grpo":{"prompt","answer"},"distill":{"prompt"}}[self.method]
        for row in self.samples:
            if any(not row.get(k) for k in required) or any(len(v)>2048 for v in row.values()):
                raise ValueError(f"{self.method} 需要 {sorted(required)} 且每字段不超过 2048 字符")
        return self


class Fit(Contract):
    method: str=Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    discovery: list[str]=Field(min_length=1,max_length=32)
    holdout: list[str]=Field(min_length=1,max_length=32)
    layer: int=Field(ge=0)
    labels: dict[str,int]=Field(default_factory=dict)
    steps: int=Field(default=20,ge=1,le=200)
    features:int=Field(default=16,ge=2,le=128)
    seed:int=42


class LensQuery(Contract):
    run:str
    fit:str=Field(pattern=r"^[a-f0-9]{32}$")
    position:int=Field(ge=0)


class CheckpointComparison(Contract):
    model:str="tiny"
    checkpoint:str
    prompt:str=Field(min_length=1,max_length=2048)
    address:str
    target:int=Field(ge=0)


class Hypothesis(Contract):
    study:str=Field(pattern=r"^[a-f0-9]{32}$")
    text:str=Field(min_length=1,max_length=2000)
    author:str=Field(min_length=1,max_length=200)
    method:Literal["manual","agent"]
    generator_prompt:str|None=Field(default=None,max_length=4000)
    heldout_predictions:dict[str,float]=Field(min_length=1,max_length=48)


class DoseSearch(Study):
    trials:int=Field(default=4,ge=1,le=40)
    lower:float=-1.
    upper:float=1.

    @model_validator(mode="after")
    def search_budget(self):
        if not self.holdout or self.lower>=self.upper:raise ValueError("需要留出提示和有效剂量区间")
        if self.trials*len(self.prompts)+5*(len(self.prompts)+len(self.holdout))>self.max_forwards:raise ValueError("搜索与留出验证超过前向预算")
        return self


class WeightEdit(Contract):
    model:Literal["tiny-bpe"]="tiny-bpe"
    prompt:str=Field(min_length=1,max_length=1024)
    target_new:str=Field(min_length=1,max_length=128)
    controls:list[str]=Field(min_length=1,max_length=16)
    layer:int=Field(default=1,ge=0)
    steps:int=Field(default=2,ge=1,le=32)
    lr:float=Field(default=.0001,gt=0,le=.01)


class Benchmark(Contract):
    model:Literal["tiny-bpe"]="tiny-bpe"
    task:Literal["arc_easy"]="arc_easy"
    limit:int=Field(default=4,ge=1,le=2376)
    seed:int=42


class Compression(Contract):
    model:Literal["tiny-bpe"]="tiny-bpe"
    prompts:list[str]=Field(min_length=1,max_length=16)


class InspectEvaluation(Contract):
    targets:dict[str,str]=Field(min_length=1,max_length=64)


class Evaluation(Contract):
    model:str="tiny"
    compare_model:str|None=None
    prompts:list[str]=Field(min_length=1,max_length=64)
    completions:list[str]=Field(min_length=1,max_length=64)
    seed:int=42

    @model_validator(mode="after")
    def pairs(self):
        if len(self.prompts)!=len(self.completions) or len(self.prompts)!=len(set(self.prompts)):
            raise ValueError("每个独立提示需有一个对应的固定续写")
        return self
