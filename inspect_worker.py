"""Run Inspect's evaluator and scorer against immutable, previously generated completions."""
import json
import sys
from importlib.metadata import version
from pathlib import Path

from inspect_ai import Task,eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelAPI,ModelOutput,modelapi
from inspect_ai.scorer import match
from inspect_ai.solver import solver


@modelapi(name="model-sandbox")
class RecordedModel(ModelAPI):
    async def generate(self,input,tools,tool_choice,config):
        raise RuntimeError("此评测使用已冻结的真实生成记录")


@solver
def replay():
    async def solve(state,generate):
        state.output=ModelOutput.from_content(model="model-sandbox/replay",content=state.metadata["completion"])
        return state
    return solve


def main(path):
    rows=json.loads((path/"samples.json").read_text(encoding="utf8"))
    samples=[Sample(id=r["id"],input=r["input"],target=r["target"],metadata={"completion":r["completion"],"snapshot":r["snapshot"]}) for r in rows]
    task=Task(name="sandbox_recorded_exact",dataset=samples,solver=replay(),scorer=match(location="exact"))
    logs=eval(task,model="model-sandbox/replay",log_dir=str(path/"logs"),display="none")
    log=logs[0]
    if log.status!="success":raise ValueError(str(log.error))
    result=dict(backend="inspect_ai.eval",version=version("inspect-ai"),inputs=[r["id"] for r in rows],
                scores=log.results.model_dump(mode="json"),log=log.location)
    (path/"result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")


if __name__=="__main__":main(Path(sys.argv[1]))
