import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import torch
from transformers import PreTrainedTokenizerFast

from .models import ROOT,STATE,Runtime,location


def bpe(path):
    tok=PreTrainedTokenizerFast(tokenizer_file=str(path/"tokenizer.json"))
    tok.pad_token=tok.convert_ids_to_tokens(0)
    tok.bos_token=tok.convert_ids_to_tokens(1)
    tok.eos_token=tok.convert_ids_to_tokens(2)
    tok.model_max_length=512
    return tok


def edit(job,spec,progress):
    from vendor.easyeditor.models.ft.ft_main import apply_ft_to_model
    from vendor.easyeditor.models.ft.ft_hparams import FTHyperParams
    r=Runtime(spec.model)
    path=location(spec.model)
    tok=bpe(path)
    if spec.layer>=len(r.blocks):raise ValueError("待编辑层越界")
    texts=[spec.prompt,*spec.controls]
    if any(not 0<len(tok.encode(x))<480 for x in texts) or len(tok.encode(spec.prompt+" "+spec.target_new))>510:
        raise ValueError("编辑输入超过上下文")
    def observe():
        with torch.no_grad():
            return [r.forward(r.encode(text))[-1].float().softmax(-1).cpu().clone() for text in texts]
    before=observe()
    hp=FTHyperParams(layers=[spec.layer],num_steps=spec.steps,lr=spec.lr,weight_decay=0,kl_factor=0,
                     norm_constraint=.01,rewrite_module_tmp="transformer.h.{}.mlp.c_proj.weight",
                     layer_module_tmp="transformer.h.{}",mlp_module_tmp="transformer.h.{}.mlp",
                     attn_module_tmp="transformer.h.{}.attn",ln_f_module="transformer.ln_f",lm_head_module="lm_head",
                     device=r.device,alg_name="FT",model_name="gpt2",objective_optimization="target_new",batch_size=1)
    progress("EasyEdit FT 定向编辑")
    apply_ft_to_model(r.model,tok,[{"prompt":spec.prompt,"target_new":spec.target_new}],hp)
    after=observe()
    delta=[float((a-b).abs().sum()/2) for a,b in zip(before,after)]
    key="ck-"+job
    dest=STATE/"checkpoints"/key
    tmp=dest.with_name(key+".partial")
    tmp.mkdir(parents=True)
    try:
        r.model.save_pretrained(tmp)
        shutil.copyfile(path/"tokenizer.json",tmp/"tokenizer.json")
        info=dict(checkpoint=key,backend="EasyEdit.apply_ft_to_model",source_snapshot=r.meta["snapshot"],spec=spec.model_dump(),
                  resumable=False,metrics=[dict(prompt=t,total_variation=v) for t,v in zip(texts,delta)])
        (tmp/"training.json").write_text(json.dumps(info,ensure_ascii=False),encoding="utf8")
        os.replace(tmp,dest)
        return info
    finally:
        if tmp.exists():shutil.rmtree(tmp)


def benchmark(job,spec,progress):
    import yaml
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    path=location(spec.model)
    data=ROOT/"benchmark-data/arc_easy_test.parquet"
    with data.open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest()!="4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177":
            raise ValueError("ARC-Easy 官方测试集校验不匹配")
    config=yaml.safe_load((Path(lm_eval.__file__).parent/"tasks/arc/arc_easy.yaml").read_text())
    config.update(dataset_path="parquet",dataset_name=None,dataset_kwargs={"data_files":{"test":str(data)}},training_split=None,validation_split=None)
    r=Runtime(spec.model)
    progress("LM Evaluation Harness · ARC-Easy")
    adapter=HFLM(pretrained=r.model,tokenizer=bpe(path),batch_size=1,device=r.device,max_length=512)
    out=lm_eval.simple_evaluate(model=adapter,tasks=[config],limit=spec.limit,num_fewshot=0,bootstrap_iters=0,log_samples=False,
                                random_seed=spec.seed,numpy_random_seed=spec.seed,torch_random_seed=spec.seed)
    result=dict(job=job,backend="lm_eval.simple_evaluate",task="arc_easy",limit=spec.limit,snapshot=r.meta["snapshot"],
                dataset_revision="210d026faf9955653af8916fad021475a3f00453",results=out["results"],samples=out["n-samples"])
    folder=STATE/"evaluations";folder.mkdir(exist_ok=True)
    (folder/(job+".json")).write_text(json.dumps(result,indent=2),encoding="utf8")
    return result


def worker_python(name):
    packaged=os.environ.get("MODEL_SANDBOX_WORKERS")
    env=Path(packaged)/name if packaged else ROOT/f".{name}-env"
    if os.name!="nt":return env/"bin/python"
    return env/"python.exe" if packaged else env/"Scripts/python.exe"


def compress(job,spec,progress):
    python=worker_python("compression")
    if not python.exists():raise ValueError("单独的 LLM Compressor 环境未安装")
    path=STATE/"compressed-models"/job
    path.mkdir(parents=True)
    (path/"request.json").write_text(json.dumps(dict(model=str(location(spec.model)),prompts=spec.prompts)),encoding="utf8")
    with (path/"worker.log").open("w",encoding="utf8") as log:
        child=subprocess.Popen([str(python),str(ROOT/"compression_worker.py"),str(path)],stdout=log,stderr=subprocess.STDOUT,
                               env={**os.environ,"PYTHONUTF8":"1","HF_HUB_OFFLINE":"1"},creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        try:
            while child.poll() is None:
                progress("LLM Compressor · W8A16 输出头压缩")
                time.sleep(.3)
            if child.returncode:raise ValueError((path/"worker.log").read_text(encoding="utf8")[-1500:])
        finally:
            if child.poll() is None:child.terminate();child.wait()
    return json.loads((path/"result.json").read_text(encoding="utf8"))


def inspect_generations(job,spec,progress):
    from .engine import record
    python=worker_python("inspect")
    if not python.is_file():raise ValueError("未安装独立 Inspect AI worker")
    folder=STATE/"inspect"/job
    folder.mkdir(parents=True)
    samples=[]
    for run,target in spec.targets.items():
        m=record(run)
        if not m["spec"]["steps"]:raise ValueError("Inspect 文本评分需要带生成步的实验记录")
        completion=m.get("generated_text")
        if completion is None:
            from .jobs import owned_runtime
            runtime=owned_runtime(m["model"]["key"])
            if runtime.meta["snapshot"]!=m["model"]["snapshot"]:raise ValueError("旧记录的分词器快照无法匹配")
            completion=runtime.tokenizer.decode(m["ids"][m["prompt_length"]:],skip_special_tokens=True)
        samples.append(dict(id=run,input=m["spec"]["prompt"],target=target,completion=completion,snapshot=m["model"]["snapshot"]))
    (folder/"samples.json").write_text(json.dumps(samples,ensure_ascii=False),encoding="utf8")
    progress("Inspect AI · 对冻结的真实生成记录评分")
    with (folder/"worker.log").open("w",encoding="utf8") as log:
        worker=subprocess.run([str(python),str(ROOT/"inspect_worker.py"),str(folder)],stdout=log,stderr=subprocess.STDOUT,
                              timeout=180,env={**os.environ,"PYTHONUTF8":"1"},creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    if worker.returncode:raise ValueError((folder/"worker.log").read_text(encoding="utf8")[-1200:])
    return json.loads((folder/"result.json").read_text(encoding="utf8"))
