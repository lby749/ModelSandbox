import hashlib
import json
import os
import re
import sqlite3
import sys
from importlib.metadata import entry_points
from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
from .compute import selected_device, load_dtype

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
STATE = Path(os.environ.get("MODEL_SANDBOX_STATE", ROOT / "state")).resolve()
STATE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(WORKSPACE))
from fixed_tokenizer import load_tokenizer

SOURCE = {} if os.environ.get("MODEL_SANDBOX_PORTABLE") else {
    "tiny": WORKSPACE / "output/strict_budget_1m/model",
    "tiny-bpe": WORKSPACE/"output/tiny_text_10m/text_v1/best",
    "qwen": WORKSPACE / "research/reference_only/Qwen2.5-0.5B",
    "gpa": Path("E:/gpa_assets/GPA-v1.5"),
    **{f"qwen35-{size}": Path("E:/gpa_assets") / f"Qwen3.5-{size}" for size in ("0.8B","2B","4B")},
    "granite-moe": ROOT/"models/granite-moe",
    "gemma3-4b": ROOT/"models/gemma-3-4b-it",
}
if (ROOT/"local-models.json").is_file():
    SOURCE.update({k: Path(v) for k,v in json.loads((ROOT/"local-models.json").read_text(encoding="utf8")).items()})
if (STATE/"local-models.json").is_file():
    SOURCE.update({k:Path(v) for k,v in json.loads((STATE/"local-models.json").read_text(encoding="utf8")).items()})
torch.set_num_threads(min(6, torch.get_num_threads()))


@lru_cache(maxsize=1)
def adapters():
    return {ep.name:ep.load() for ep in entry_points(group="model_sandbox.adapters")}


def location(key):
    if key in SOURCE:
        return SOURCE[key]
    local=registered()
    if key in local:return local[key]
    if re.fullmatch(r"ck-[a-f0-9]{32}", key):
        path = STATE / "checkpoints" / key
        if (path / "training.json").exists():
            return path
    raise ValueError(f"未知模型快照 {key}")


def registered():
    with sqlite3.connect(STATE/"catalog.sqlite") as con:
        con.execute("CREATE TABLE IF NOT EXISTS models(key TEXT PRIMARY KEY,path TEXT UNIQUE NOT NULL)")
        return {k:Path(p) for k,p in con.execute("SELECT key,path FROM models")}


DENSE_FAMILIES={"gpt2","qwen2","arkasr","qwen3_5","gemma3","granitemoe","llama","mistral","qwen3"}


def import_model(raw):
    if not raw.strip() or raw.startswith(("\\\\","//")):raise ValueError("请选择本机模型目录")
    root=Path(raw.strip().strip('"')).expanduser().resolve()
    cfg_file=root/"config.json"
    if not cfg_file.is_file():raise ValueError("请选择含 config.json 的本地 Hugging Face 权重目录；GGUF 使用独立运行器")
    cfg=json.loads(cfg_file.read_text(encoding="utf8"))
    family=cfg.get("model_type")
    if family not in DENSE_FAMILIES and family not in adapters():raise ValueError(f"{family} 暂无原生 FFN 适配器，可通过 model_sandbox.adapters 扩展")
    if not (root/"model.safetensors").is_file():
        index=root/"model.safetensors.index.json"
        if not index.is_file():raise ValueError("缺少完整 safetensors 权重或分片索引")
        shards=set(json.loads(index.read_text())["weight_map"].values())
        if not shards or any(Path(s).name!=s or not (root/s).is_file() for s in shards):raise ValueError("模型权重分片不完整")
    if not any((root/f).is_file() for f in ("tokenizer.json","tokenizer.model","vocab.json")):raise ValueError("目录中缺少分词器")
    key=next((k for k,p in SOURCE.items() if p.resolve()==root),None)
    if key is None:
        key="local-"+hashlib.sha256(os.path.normcase(str(root)).encode()).hexdigest()[:20]
        registered()
        with sqlite3.connect(STATE/"catalog.sqlite") as con:con.execute("INSERT OR IGNORE INTO models VALUES(?,?)",(key,str(root)))
    return dict(key=key,path=str(root),family=family,name=root.name)


def digest(path):
    stat=path.stat()
    key=(str(path.resolve()),stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
    con=sqlite3.connect(STATE/"fingerprints.sqlite",timeout=30)
    try:
        con.execute("CREATE TABLE IF NOT EXISTS digests(path TEXT,size INTEGER,mtime INTEGER,ctime INTEGER,sha TEXT,PRIMARY KEY(path,size,mtime,ctime))")
        hit=con.execute("SELECT sha FROM digests WHERE path=? AND size=? AND mtime=? AND ctime=?",key).fetchone()
        if hit:return hit[0]
        with path.open("rb") as stream:
            sha=hashlib.file_digest(stream,"sha256").hexdigest()
        if path.stat().st_mtime_ns!=stat.st_mtime_ns:
            raise ValueError("权重在校验时发生变化")
        with con:
            con.execute("INSERT OR REPLACE INTO digests VALUES(?,?,?,?,?)",(*key,sha))
        return sha
    finally:
        con.close()


def _text_config(path):
    cfg = json.loads((path / "config.json").read_text())
    family = cfg["model_type"]
    cfg = cfg.get("text_config",cfg)
    if family=="gemma3":
        cfg=AutoConfig.from_pretrained(path,local_files_only=True).get_text_config().to_dict()
    return family,cfg


def _layout_fields(family,cfg):
    gpt=family=="gpt2"
    return dict(layers=cfg["n_layer"] if gpt else cfg["num_hidden_layers"],
                width=(cfg.get("n_inner") or 4*cfg["n_embd"]) if gpt else cfg["intermediate_size"]*cfg.get("num_local_experts",1),
                experts=cfg.get("num_local_experts",1),expert_width=cfg.get("intermediate_size") if family=="granitemoe" else None)


def structure(key):
    path=location(key);family,cfg=_text_config(path)
    if family in DENSE_FAMILIES:return dict(key=key,family=family,**_layout_fields(family,cfg))
    meta=describe(key)
    return {k:meta[k] for k in ("key","family","layers","width","experts","expert_width") if k in meta}


def describe(key):
    path = location(key)
    files = sorted(path.glob("*.safetensors")) + [path / name for name in ["config.json", "tokenizer.json","tokenizer_config.json","vocab.json","merges.txt","special_tokens_map.json","model.safetensors.index.json"] if (path/name).exists()]
    return _describe(key, tuple((p, p.stat().st_size, p.stat().st_mtime_ns) for p in files))


@lru_cache(maxsize=32)
def _describe(key, identity):
    path = location(key)
    family,cfg=_text_config(path)
    gpt=family=="gpt2"
    files = {p.name: digest(p) for p, _, _ in identity}
    if family not in DENSE_FAMILIES:
        if family not in adapters():raise ValueError("未登记的模型结构")
        meta=adapters()[family].describe(path,files)
        required={"layers","width","vocab","context","stage","adapter","dtype","quantization","read_only"}
        if required-set(meta):raise ValueError("第三方适配器缺少模型契约字段")
        return dict(**meta,key=key,family=family,files=files,path=str(path),
                    snapshot=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())
    return dict(key=key, snapshot=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),
                files=files, family=family, **_layout_fields(family,cfg),
                vocab=cfg["vocab_size"],
                context=cfg["n_positions"] if gpt else cfg["max_position_embeddings"], path=str(path),
                stage="post_gelu" if gpt else ("geglu_product" if family=="gemma3" else "swiglu_product"), adapter="eager-native-v1",
                dtype="bfloat16" if family in ("qwen3_5","gemma3","granitemoe") else "float32",
                quantization=cfg.get("quantization_config"),read_only=not key.startswith("ck-") and key not in ("tiny","tiny-bpe"))


def resolve(meta, address):
    if meta["family"] in adapters():return adapters()[meta["family"]].resolve(meta,address)
    match = re.fullmatch(r"\s*L\s*(\d+)\s*:?\s*(?:E\s*(\d+)\s*:?\s*)?N\s*(\d+)\s*", address, re.I)
    if not match:
        raise ValueError("请输入零基稠密 FFN 地址，例如 L1N3。专家地址需要 MoE 适配器")
    layer,expert,channel=match.groups()
    layer,channel=int(layer),int(channel)
    expert=int(expert) if expert is not None else None
    if (expert is None)!=(meta.get("experts",1)==1):
        raise ValueError("MoE 请使用 L层E专家N通道，稠密模型使用 L层N通道")
    if expert is not None and expert>=meta["experts"]: raise ValueError("专家号越界")
    width=meta.get("expert_width") or meta["width"]
    if not (layer < meta["layers"] and channel < width):
        raise ValueError(f"地址越界。层 0–{meta['layers']-1}，通道 0–{meta['width']-1}")
    module = f"transformer.h.{layer}.mlp.c_proj" if meta["family"]=="gpt2" else f"model.layers.{layer}.mlp.down_proj"
    if meta["family"]=="gemma3":module=f"model.language_model.layers.{layer}.mlp.down_proj"
    if expert is not None:module=f"model.layers.{layer}.block_sparse_moe.experts.down_proj[{expert}]"
    flat=channel+(expert or 0)*width
    return dict(address=canonical(meta,layer,flat), snapshot_id=meta["snapshot"], layer=layer, channel=channel,
                flat_channel=flat,expert=expert, module_path=module, tensor_stage=meta["stage"], adapter=meta["adapter"], index_base=0)


def canonical(meta,layer,n):
    width=meta.get("expert_width")
    return f"L{layer}E{n//width}N{n%width}" if width else f"L{layer}N{n}"


class SnapshotUnembed(torch.nn.Module):
    """Bridge the upstream Lens API to the exact snapshot's head and output transform."""
    def __init__(self,runtime):
        super().__init__()
        self.runtime=runtime
        self.unembedding=runtime.model.lm_head

    def unembedding_hash(self):
        from tuned_lens.utils import tensor_hash
        return tensor_hash(self.unembedding.weight.detach().cpu().float().numpy())

    def forward(self,h):
        return self.runtime.head_logits(h)


class Runtime:
    def __new__(cls,key):
        family=describe(key)["family"]
        if family in adapters():return adapters()[family].load(describe(key),selected_device())
        return super().__new__(cls)

    def __init__(self, key):
        self.meta = describe(key)
        path = location(key)
        self.device = selected_device()
        self._token_labels={}
        loader = AutoModelForCausalLM
        options = {}
        if self.meta["quantization"]:
            if os.environ.get("MODEL_SANDBOX_PROVIDER") in ("vm","colab") and not self.device.startswith("cuda"):
                raise ValueError("此量化快照需要 CUDA，请在云工作区选择 --device cuda 或 cuda:N")
            if not torch.cuda.is_available():raise ValueError("此 NF4 快照需要 CUDA")
            if not self.device.startswith("cuda"):self.device=f"cuda:{torch.cuda.current_device()}"
            options["device_map"]={"":self.device}
        if self.meta["family"]=="granitemoe":
            options["experts_implementation"]="eager"
        if self.meta["family"] == "arkasr":
            loader = Qwen2ForCausalLM
            options["config"] = Qwen2Config.from_json_file(path / "config.json")
        self.model, info = loader.from_pretrained(path, dtype=load_dtype(self.meta["dtype"],self.device), local_files_only=True,
                         trust_remote_code=False, use_safetensors=True, attn_implementation="eager",
                         output_loading_info=True, **options)
        if info["missing_keys"] or info["mismatched_keys"]:
            raise ValueError("文本主干权重不完整: " + str(info["missing_keys"])[:400])
        self.model = self.model.to(self.device).eval()
        self.gpt = self.meta["family"] == "gpt2"
        self.local_ids=False
        if self.gpt:
            tok_json=path/"tokenizer.json"
            fixed=tok_json.is_file() and json.loads(tok_json.read_text(encoding="utf8")).get("type")=="fixed_gb2312_utf8"
            self.local_ids=fixed or (tok_json.is_file() and self.model.config.bos_token_id==1 and self.model.config.eos_token_id==2 and not (path/"tokenizer_config.json").exists())
            self.tokenizer=load_tokenizer(tok_json) if self.local_ids else AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
            self.blocks = self.model.transformer.h
            self.norm = self.model.transformer.ln_f
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
            trunk=self.model.model.language_model if self.meta["family"]=="gemma3" else self.model.model
            self.blocks = trunk.layers
            self.norm = trunk.norm

    def projection(self, layer):
        mlp = self.blocks[layer].mlp
        return mlp.c_proj if self.gpt else mlp.down_proj

    def encode(self, text):
        return [1] + self.tokenizer.encode(text).ids if self.local_ids else self.tokenizer.encode(text,add_special_tokens=False)

    def token(self, index):
        label=self._token_labels.get(index)
        if label is None:
            label=self.tokenizer.decode([index],skip_special_tokens=False)
            if len(self._token_labels)>=8192:self._token_labels.clear()
            self._token_labels[index]=label
        return label

    def head_logits(self, residual):
        logits = self.model.lm_head(self.norm(residual))
        cap = getattr(self.model.config, "final_logit_softcapping", None)
        if cap:
            logits = (logits / cap).tanh() * cap
        if self.meta["family"]=="granitemoe":
            logits=logits/self.model.config.logits_scaling
        return logits.float()

    def lens(self,residual):
        from vendor.tuned_lens_core.logit import LogitLens
        if not hasattr(self,"_logit_lens"):self._logit_lens=LogitLens(SnapshotUnembed(self))
        return self._logit_lens(residual,0)

    def fitted_lens(self):
        from tuned_lens.nn.lenses import TunedLens,TunedLensConfig
        config=TunedLensConfig(base_model_name_or_path=self.meta["key"],d_model=self.model.config.get_text_config().hidden_size,
                               num_hidden_layers=1,base_model_revision=self.meta["snapshot"])
        # One upstream translator per fit. The physical layer is bound by our Fit manifest.
        return TunedLens(SnapshotUnembed(self),config).to(self.device)

    def forward(self, ids):
        return self.model(input_ids=torch.tensor([ids],device=self.device), use_cache=False).logits[0]

    def bridge_forward(self,ids,layers,observe_input,observe_output):
        from transformer_lens import TransformerBridge
        if not hasattr(self,"_bridge"):
            self._bridge=TransformerBridge.boot_transformers(str(location(self.meta["key"])),hf_model=self.model,
                tokenizer=self.tokenizer,device=self.device,dtype=self.model.lm_head.weight.dtype)
        def post(layer):
            def hook(z,hook):
                result=observe_input(layer)(None,(z,))
                return result[0] if result is not None else z
            return hook
        def residual(layer):
            def hook(h,hook):
                observe_output(layer)(None,(),h)
                return h
            return hook
        hooks=[]
        for layer in layers:
            hooks.extend([(f"blocks.{layer}.mlp.hook_post",post(layer)),(f"blocks.{layer}.hook_resid_post",residual(layer))])
        token_ids=torch.tensor([ids],device=self.device)
        return self._bridge.run_with_hooks(token_ids,fwd_hooks=hooks,prepend_bos=False)[0]

    def nnsight_forward(self,ids,layers,observe_input,observe_output):
        from nnsight import NNsight
        if not hasattr(self,"_nnsight"):self._nnsight=NNsight(self.model)
        traced=self._nnsight
        token_ids=torch.tensor([ids],device=self.device)
        with traced.trace(input_ids=token_ids,use_cache=False):
            for layer in layers:
                projection=traced.model.layers[layer].mlp.down_proj
                original=projection.input
                replacement=observe_input(layer)(None,(original,))
                if replacement is not None:
                    original.copy_(replacement[0])
                observe_output(layer)(None,(),traced.model.layers[layer].output)
            logits=traced.output.logits.save()
        return logits[0]
