import json
import sys
import uuid
from pathlib import Path

from sandbox.contracts import Benchmark,Compression,WeightEdit
from sandbox.upstream_tasks import benchmark,compress,edit


if __name__=="__main__":
    methods={"easyedit":(edit,WeightEdit(prompt="河流流向",target_new="大海",controls=["春天的树木","山脉的高度"])),
             "harness":(benchmark,Benchmark(limit=4)),"compressor":(compress,Compression(prompts=["河流穿过群山。","树木覆盖山坡。"]))}
    for key in sys.argv[1:] or methods:
        handler,args=methods[key]
        out=handler(uuid.uuid4().hex,args,lambda msg:None)
        Path(f"evidence/{key}.json").write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding="utf8")
        print(key,"complete")
