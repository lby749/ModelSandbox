import json
import os
from typing import Literal
import torch
from transformers import TextStreamer,StoppingCriteria,StoppingCriteriaList
from .contracts import Contract,Field,Experiment
from .models import STATE
from .engine import execute,run_dir


class Message(Contract):
    role:Literal["user","assistant","system"]
    content:str=Field(min_length=1,max_length=16384)


class Chat(Contract):
    model:str
    messages:list[Message]=Field(min_length=1,max_length=64)
    max_tokens:int=Field(default=96,ge=1,le=2048)
    temperature:float=Field(default=.7,ge=0,le=3)
    seed:int=42
    thinking:bool=False
    desktop_history:bool=False


def split_output(text,implicit):
    if "<think>" in text:
        before,_,tail=text.partition("<think>");thought,end,after=tail.partition("</think>")
        return dict(reasoning=thought,answer=before+(after if end else ""),reasoning_complete=bool(end))
    if implicit:
        thought,end,answer=text.partition("</think>")
        return dict(reasoning=thought,answer=answer,reasoning_complete=bool(end))
    return dict(reasoning="",answer=text,reasoning_complete=True)


def conversation(job):
    run_dir(job)
    p=STATE/"conversations"/(job+".json")
    if not p.is_file():return dict(conversation=job,status="starting",answer="",reasoning="")
    return json.loads(p.read_text(encoding="utf8"))


def desktop_history(model):
    rows=[]
    for path in sorted((STATE/"conversations").glob("*.json"),key=lambda p:p.stat().st_mtime):
        entry=json.loads(path.read_text(encoding="utf8"))
        if entry["model"]==model and entry.get("desktop_history") and entry["status"]=="complete":
            rows.append(dict(id=entry["conversation"],user=entry["messages"][-1]["content"],answer=entry["answer"],reasoning=entry["reasoning"]))
    return rows


@torch.inference_mode()
def generate(job,s,r,progress):
    tok=r.tokenizer;messages=[m.model_dump() for m in s.messages]
    if messages[-1]["role"]!="user":raise ValueError("最后一条消息应来自用户")
    if getattr(tok,"chat_template",None):
        text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=s.thinking)
        ids=tok.encode(text,add_special_tokens=False);format_name="模型自带聊天模板"
    else:
        text="\n".join({"user":"用户","assistant":"助手","system":"系统"}[m["role"]]+"："+m["content"] for m in messages)+"\n助手："
        ids=r.encode(text);format_name="文本续写模板"
    if len(ids)+s.max_tokens>r.meta["context"]:raise ValueError("对话历史与回复长度超过模型上下文，请缩短历史或回复")
    root=STATE/"conversations";root.mkdir(exist_ok=True)
    target=root/(job+".json");tmp=root/(job+".tmp")
    partial=[];implicit=text.rstrip().endswith("<think>")
    def write(status,raw,output_ids):
        v=dict(conversation=job,status=status,model=s.model,snapshot=r.meta["snapshot"],template=format_name,
               messages=messages,desktop_history=s.desktop_history,raw=raw,rendered_prompt=text,input_ids=ids,output_ids=output_ids,**split_output(raw,implicit))
        tmp.write_text(json.dumps(v,ensure_ascii=False),encoding="utf8");os.replace(tmp,target);return v
    def decode(items):
        raw=tok.decode(items,skip_special_tokens=False)
        eos=r.model.generation_config.eos_token_id;eos=eos if isinstance(eos,list) else [eos]
        return tok.decode(items[:-1],skip_special_tokens=False) if items and items[-1] in eos else raw
    class Stream:
        def __init__(self):self.first=True
        def put(self,value):
            if self.first:self.first=False;return
            partial.extend(value.reshape(-1).tolist())
            write("generating",decode(partial),partial);progress(f"已生成 {len(partial)} Token")
        def end(self):pass
    write("generating","",[])
    kwargs={"temperature":s.temperature,"top_p":.95} if s.temperature else {}
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if r.device.startswith("cuda") else []):
        torch.manual_seed(s.seed)
        result=r.model.generate(input_ids=torch.tensor([ids],device=r.device),max_new_tokens=s.max_tokens,use_cache=True,
            do_sample=bool(s.temperature),streamer=Stream(),**kwargs)
    out=result[0,len(ids):].tolist();write("complete",decode(out),out)
    return dict(conversation=job,generated=len(out),snapshot=r.meta["snapshot"])


def observe(job,s,r,progress):
    v=conversation(s["conversation"])
    if v["status"]!="complete" or r.meta["snapshot"]!=v["snapshot"]:raise ValueError("需要完整对话及匹配的模型快照")
    ids=v["input_ids"]+v["output_ids"]
    if len(ids)>512:raise ValueError("本轮超过机制采集的 512 Token 上限。请生成较短回复后观察")
    spec=Experiment(model=v["model"],prompt=v["messages"][-1]["content"][:4096],input_ids=ids,input_prompt_length=len(v["input_ids"]),chat_source=v["conversation"],capture=s.get("capture",{}))
    return execute(job,spec,r,progress)
