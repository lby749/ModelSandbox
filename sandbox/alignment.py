import json
import os
import shutil
import subprocess
import sys
import threading
import time

import torch
from datasets import Dataset
from transformers import (AutoModelForCausalLM, AutoModelForSequenceClassification, BitsAndBytesConfig,
                          PreTrainedTokenizerFast, TrainerCallback, set_seed)
from trl import DPOConfig,DPOTrainer,DistillationConfig,DistillationTrainer,GRPOConfig,GRPOTrainer,RewardConfig,RewardTrainer,SFTConfig,SFTTrainer

from .models import STATE,describe,location


def align(job,spec,progress):
    path=location(spec.model)
    set_seed(spec.seed)
    tokenizer=PreTrainedTokenizerFast(tokenizer_file=str(path/"tokenizer.json"))
    tokenizer.pad_token=tokenizer.convert_ids_to_tokens(0)
    tokenizer.bos_token=tokenizer.convert_ids_to_tokens(1)
    tokenizer.eos_token=tokenizer.convert_ids_to_tokens(2)
    tokenizer.model_max_length=512
    reward=spec.method=="reward"
    key="ck-"+job
    parent=STATE/("reward-models" if reward else "checkpoints")
    dest=parent/key
    tmp=parent/(key+".partial")
    tmp.mkdir(parents=True)
    class Monitor(TrainerCallback):
        def on_step_begin(self,args,state,control,**kwargs):
            progress(f"{spec.method.upper()} · 优化器步 {state.global_step+1}")
    try:
        use_gpu=spec.method=="qlora"
        if use_gpu and not torch.cuda.is_available():
            raise ValueError("QLoRA 需要可用的 CUDA 设备与 bitsandbytes NF4")
        kwargs=dict(local_files_only=True,attn_implementation="eager",dtype=torch.float32)
        peft=None
        if use_gpu:
            from .compute import selected_device, load_dtype
            from peft import LoraConfig
            selected=selected_device()
            gpu=selected if selected.startswith("cuda") else f"cuda:{torch.cuda.current_device()}"
            kwargs.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=load_dtype("bfloat16",gpu)),device_map={"":gpu})
            peft=LoraConfig(r=4,lora_alpha=8,target_modules=["c_attn"],task_type="CAUSAL_LM")
        model=AutoModelForSequenceClassification.from_pretrained(path,num_labels=1,**kwargs) if reward else AutoModelForCausalLM.from_pretrained(path,**kwargs)
        model.config.pad_token_id=tokenizer.pad_token_id
        common=dict(output_dir=str(tmp/"trainer"),per_device_train_batch_size=2,gradient_accumulation_steps=1,
                    max_steps=spec.steps,learning_rate=spec.lr,seed=spec.seed,use_cpu=not use_gpu,bf16=False,fp16=False,
                    gradient_checkpointing=False,save_strategy="no",report_to="none",logging_steps=1,
                    disable_tqdm=True,dataloader_num_workers=0,dataloader_pin_memory=use_gpu)
        columns={"sft":["text"],"qlora":["text"],"dpo":["prompt","chosen","rejected"],
                 "reward":["chosen","rejected"],"grpo":["prompt","answer"],"distill":["prompt"]}[spec.method]
        data=Dataset.from_list([{k:row[k] for k in columns} for row in spec.samples])
        inputs=dict(model=model,train_dataset=data,processing_class=tokenizer,callbacks=[Monitor()])
        if spec.method in ("sft","qlora"):
            trainer=SFTTrainer(args=SFTConfig(**common,max_length=128),peft_config=peft,**inputs)
        elif spec.method=="dpo":
            reference=AutoModelForCausalLM.from_pretrained(path,**kwargs).eval().requires_grad_(False)
            trainer=DPOTrainer(args=DPOConfig(**common,max_length=128),ref_model=reference,**inputs)
        elif reward:trainer=RewardTrainer(args=RewardConfig(**common,max_length=128),**inputs)
        elif spec.method=="distill":
            teacher=model.eval().requires_grad_(False)
            inputs["model"]=AutoModelForCausalLM.from_config(teacher.config)
            trainer=DistillationTrainer(args=DistillationConfig(**common,max_completion_length=4,use_vllm=False),
                                        teacher_model=teacher,**inputs)
        else:
            def exact_match(completions,answer,**kwargs):
                return [float(x.strip()==y.strip()) for x,y in zip(completions,answer)]
            trainer=GRPOTrainer(args=GRPOConfig(**common,num_generations=2,max_completion_length=4,
                        use_vllm=False),reward_funcs=[exact_match],**inputs)
        trainer.train()
        if use_gpu:
            from peft import PeftModel
            trainer.model.save_pretrained(tmp/"adapter")
            full=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.float32)
            final=PeftModel.from_pretrained(full,tmp/"adapter").merge_and_unload()
            final.save_pretrained(tmp)
        else:trainer.model.save_pretrained(tmp)
        shutil.copyfile(path/"tokenizer.json",tmp/"tokenizer.json")
        result=dict(checkpoint=key,path=str(dest),source_snapshot=describe(spec.model)["snapshot"],spec=spec.model_dump(),
                    metrics=trainer.state.log_history,resumable=False,backend=type(trainer).__name__,head="reward" if reward else "causal-lm")
        (tmp/"training.json").write_text(json.dumps(result,ensure_ascii=False),encoding="utf8")
        os.replace(tmp,dest)
        return result
    finally:
        if tmp.exists():shutil.rmtree(tmp)


def isolated(job,spec,progress):
    work=STATE/"workers"/job
    work.mkdir(parents=True)
    (work/"request.json").write_text(spec.model_dump_json(),encoding="utf8")
    env={**os.environ,"PYTHONUTF8":"1","PYTHONIOENCODING":"utf-8","HF_HUB_OFFLINE":"1"}
    with (work/"worker.log").open("w",encoding="utf8") as log:
        p=subprocess.Popen([sys.executable,"-m","sandbox.alignment",job],env=env,stdout=log,stderr=subprocess.STDOUT,
                           creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        try:
            while p.poll() is None:
                time.sleep(.5)
                msg=work/"progress.txt"
                progress(msg.read_text(encoding="utf8") if msg.exists() else "正在加载独立训练器")
            if p.returncode:
                raise ValueError((work/"worker.log").read_text(encoding="utf8")[-1000:])
        finally:
            if p.poll() is None:
                p.terminate()
                p.wait()
    return json.loads((work/"result.json").read_text(encoding="utf8"))


if __name__=="__main__":
    from .contracts import Alignment
    job=sys.argv[1]
    directory=STATE/"workers"/job
    request=Alignment.model_validate_json((directory/"request.json").read_text(encoding="utf8"))
    result=align(job,request,lambda text:(directory/"progress.txt").write_text(text,encoding="utf8"))
    (directory/"result.json").write_text(json.dumps(result,ensure_ascii=False),encoding="utf8")
