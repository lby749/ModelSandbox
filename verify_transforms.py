import json
from pathlib import Path

import torch
from sandbox.models import Runtime


@torch.inference_mode()
def main():
    tasks=json.loads(Path("evidence/plugin-tasks.json").read_text(encoding="utf8"))
    results={}
    for method in ("edit","prune","nf4","lora","qlora","distill","scratch","freeze","sft","dpo","grpo"):
        item=tasks[method]
        assert item["passed"]
        model=Runtime(item["checkpoint"])
        from sandbox.models import location
        config=json.loads((location(item["checkpoint"])/"training.json").read_text(encoding="utf8"))
        base=Runtime(config["spec"]["model"])
        rows=[]
        for text in ("河水流入海洋。","春天来了，树木发芽。","def square(x):"):
            ids=base.encode(text)
            assert ids==model.encode(text)
            left=base.forward(ids)[-1].float().softmax(-1).cpu()
            right=model.forward(ids)[-1].float().softmax(-1).cpu()
            assert torch.isfinite(right).all()
            rows.append(dict(prompt=text,total_variation=float((left-right).abs().sum()/2),
                             before_top=int(left.argmax()),after_top=int(right.argmax())))
        results[method]=dict(snapshot=model.meta["snapshot"],source=base.meta["snapshot"],file_bytes=sum(x.stat().st_size for x in location(item["checkpoint"]).glob("*.safetensors")),
                             baseline_file_bytes=sum(x.stat().st_size for x in location(config["spec"]["model"]).glob("*.safetensors")),rows=rows)
        del model,base
    Path("evidence/transform-comparison.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf8")


if __name__=="__main__":main()
