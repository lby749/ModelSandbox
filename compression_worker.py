"""Dedicated upstream environment. Kept separate from the primary Transformers runtime."""
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import torch
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from transformers import AutoModelForCausalLM,PreTrainedTokenizerFast


def main(folder):
    request=json.loads((folder/"request.json").read_text(encoding="utf8"))
    source=Path(request["model"])
    model=AutoModelForCausalLM.from_pretrained(source,dtype=torch.float32,local_files_only=True).eval()
    tokenizer=PreTrainedTokenizerFast(tokenizer_file=str(source/"tokenizer.json"))
    tokenizer.pad_token=tokenizer.convert_ids_to_tokens(0)
    torch.set_num_threads(4)
    ids=[[1]+tokenizer.encode(t,add_special_tokens=False) for t in request["prompts"]]
    if any(len(x)>512 for x in ids):raise ValueError("诊断提示过长")
    def distributions(m):
        with torch.no_grad():
            return [m(torch.tensor([x]),use_cache=False).logits[0,-1].float().softmax(-1).cpu() for x in ids]
    baseline=distributions(model)
    recipe=QuantizationModifier(targets=["lm_head"],scheme="W8A16")
    dest=folder/"snapshot"
    oneshot(model=model,tokenizer=tokenizer,recipe=recipe,output_dir=str(dest),save_compressed=True)
    reloaded=AutoModelForCausalLM.from_pretrained(dest,dtype=torch.float32,local_files_only=True).eval()
    after=distributions(reloaded)
    weights=sorted(dest.glob("*.safetensors"))
    assert weights and (dest/"config.json").exists()
    digests={}
    for p in weights:
        with p.open("rb") as stream:digests[p.name]=hashlib.file_digest(stream,"sha256").hexdigest()
    result=dict(backend="llmcompressor.oneshot",version=version("llmcompressor"),torch=torch.__version__,transformers=version("transformers"),
                recipe="W8A16",targets=["lm_head"],snapshot=str(dest),weight_sha256=digests,
                original_bytes=(source/"model.safetensors").stat().st_size,compressed_bytes=sum(p.stat().st_size for p in weights),
                prompt_total_variation=[float((a-b).abs().sum()/2) for a,b in zip(baseline,after)])
    (folder/"result.json").write_text(json.dumps(result,indent=2),encoding="utf8")


if __name__=="__main__":main(Path(sys.argv[1]))
