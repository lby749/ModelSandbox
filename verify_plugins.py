import gc
import json
import traceback
import uuid
from pathlib import Path

from sandbox.contracts import Alignment,Training


def main():
    from sandbox.alignment import isolated
    from sandbox.training import train
    from sandbox.models import Runtime
    examples=[dict(prompt="天空的颜色是",chosen="蓝色",rejected="方形",answer="蓝色",text="天空的颜色是蓝色。"),
              dict(prompt="冰融化会变成",chosen="水",rejected="石头",answer="水",text="冰融化会变成水。")]
    dest=Path("evidence/plugin-tasks.json")
    out=json.loads(dest.read_text(encoding="utf8")) if dest.exists() else {}
    for method in ["sft","dpo","reward","grpo","qlora","prune","edit","lora","distill","scratch","freeze","nf4"]:
        if out.get(method,{}).get("passed"):continue
        try:
            job=uuid.uuid4().hex
            if method in ("sft","dpo","reward","grpo","qlora"):
                result=isolated(job,Alignment(method=method,samples=examples),lambda x:None)
            else:
                result=train(job,Training(method=method,steps=1,texts=[x["text"] for x in examples]),lambda x:None)
            evidence={"checkpoint":result["checkpoint"],"metrics":result["metrics"]}
            if method!="reward":
                r=Runtime(result["checkpoint"])
                ids=r.encode("山川")
                logits=r.forward(ids)
                assert logits.isfinite().all()
                evidence["diagnostic_top_id"]=int(logits[-1].argmax())
                del r,logits
            else:
                from transformers import AutoModelForSequenceClassification
                import torch
                rm=AutoModelForSequenceClassification.from_pretrained(result["path"],local_files_only=True)
                scores=rm(input_ids=torch.tensor([[1,32,2],[1,54,2]])).logits
                evidence["reward_scores"]=scores.flatten().tolist()
                assert scores.shape==(2,1) and scores.isfinite().all()
                del rm
            out[method]={"passed":True,**evidence}
        except Exception:
            out[method]={"passed":False,"error":traceback.format_exc()[-3200:]}
        print(method,out[method]["passed"],out[method].get("error","")[-500:],flush=True)
        dest.write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding="utf8")
        gc.collect()


if __name__=="__main__":main()
