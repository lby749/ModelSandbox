import json
import tempfile
import uuid
from pathlib import Path

import numpy as np
import torch

from sandbox import engine
from sandbox.contracts import Capture,Experiment,Rule
from sandbox.jobs import Cancelled
from sandbox.models import Runtime,resolve


def main():
    r=Runtime("tiny")
    ids=r.encode("群山与河流。")
    clean=r.forward(ids).detach()
    spec=Experiment(prompt="群山与河流。",steps=2,
                    rules=[Rule(address="L0N3",op="add",value=4,position="all",phase="decode")])
    hooks=lambda:sum(len(m._forward_hooks)+len(m._forward_pre_hooks) for m in r.model.modules())
    original=hooks()
    with tempfile.TemporaryDirectory() as d:
        engine.STATE=Path(d)
        for reason in (Cancelled,RuntimeError):
            run=uuid.uuid4().hex
            def stop(message):
                if "生成步 1" in message:raise reason("induced exit after committed prefill")
            try:engine.execute(run,spec,r,stop)
            except reason:pass
            else:raise AssertionError("expected interruption")
            folder=engine.run_dir(run)
            cursor=json.loads((folder/"cursor.json").read_text())
            assert cursor["step"]==0 and not (folder/"manifest.json").exists()
            assert hooks()==original and torch.equal(clean,r.forward(ids))
        run=uuid.uuid4().hex
        engine.execute(run,spec,r,lambda m:None)
        z=engine.arrays(run)
        change=z["post/0"][:]-z["pre/0"][:]
        assert np.all(change[:len(ids)]==0)
        assert np.allclose(change[len(ids):,3],4) and np.count_nonzero(change)==2
        ordered=spec.model_copy(update={"steps":0,"rules":[Rule(address="L1N3",op="add",value=1),Rule(address="L1N3",op="scale",value=2)]})
        run=uuid.uuid4().hex
        engine.execute(run,ordered,r,lambda m:None)
        z=engine.arrays(run)
        assert z["post/1"][-1,3]==(z["pre/1"][-1,3]+1)*2
        assert torch.equal(clean,r.forward(ids))
    trace=dict(hooks_before=original,hooks_after=hooks(),cancel_and_exception_logits_max_error=0.,
               completed_step_retained=True,decode_only_positions=2,ordered_add_then_scale=True)
    Path("evidence/hook-lifecycle.json").write_text(json.dumps(trace,indent=2),encoding="utf8")


if __name__=="__main__":main()
