# Model Sandbox

本机机制研究实验台。浏览器、Python SDK、MCP 共用实验、权重快照、后台任务与选中状态。打开 [本地实验台](http://127.0.0.1:8764/) 或 [交互式 API 文档](http://127.0.0.1:8764/docs)。

各上游框架的实际调用点、使用方式和数值结果见[直接整合清单](docs/research/direct_integrations.md)。两套历史校准方法按用户决定保留原名，详见[配方与原始脚本对照](docs/research/calibration_recipes.md)。

跨架构验收及源码整合后的实测结果见[验收报告](验收报告.md)。颜色切片支持按可见层传输，算法、对照方法与测量边界见[优化说明](docs/architecture/optimization.md)。

## 在这台 Windows 电脑启动

在本目录打开 PowerShell 7，运行：

~~~powershell
pwsh -File .\start.ps1
~~~

默认模型计算使用 CPU。需要 CUDA 的独立会话可用 `pwsh -File .\start.ps1 -Device cuda`。同一份 state 只运行一个服务。已构建的网页在 apps/web/dist，正常启动不需要网络、Node 或重新下载权重。关闭启动终端即可结束前台服务。

开发环境基于 D:/mamda/python.exe 的 Python 3.13.13、PyTorch 2.9.1+cu128，以及工程下的 .venv。复建时先准备相同 Windows CUDA PyTorch 环境，再执行：

~~~powershell
& D:/mamda/python.exe -m venv --system-site-packages .venv
& ./.venv/Scripts/python.exe -m pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
npm --prefix apps/web ci
npm --prefix apps/web run build
~~~

若需在新环境复建 LLM Compressor 和 Inspect AI 的隔离运行器，再执行 `pwsh -File .\setup-research-workers.ps1`。两个环境及 ARC‑Easy 测试分片已在当前电脑安装或校验。EasyEdit 及 Transformer Debugger 的精选源码随工程保留，来源和许可见 docs/research/selected-source.json。

包版本与许可证取自本机实际发行包。整套全新 Windows 裸机安装仍需单独验收。项目继续使用上一级工作区的 fixed_tokenizer.py 与自建模型。新增 Gemma 和 Granite 独立保存在 models 下。

## 从真实激活到反事实

1. 左侧选择本地快照，输入提示，点击“运行实验”。生成数为 0 时，只计算已有提示上的下一 Token 分布。首次加载大模型需读取权重，期间可查阅已有记录。
2. 输入稠密地址 L1N3，或在 Granite 模型中输入 L1E8N111。输入多个地址或 L0N1..8 可建立选择集。Ctrl 点击可多选，在聚焦层内 Shift 拖动可框选。相机总览使用空间分块均值，聚焦层显示单个真实通道。
3. 在“神经元”查看投影输入的实际数值及跨 Token 曲线。在“预测”查看对应残差位置的 Logit Lens、最终原始分布和采样分布。已在该快照及层上拟合的 Tuned Lens 可单独解码。
4. 选择置零或加性调整等操作，创建干预分支。子运行保留父引用。差值模式及同步双视图采用同一基线色标。“基线提示逐通道 z 分数”以基线提示中各位置为校准，方差为零或观测不足时保留缺失。
5. 在底栏选择 Token、慢放、倒放或导出。回放位置和计算暂停是两个独立操作，计算暂停在 worker 的安全边界生效。“研究”面板可提交明确的多通道、替换、剂量扫描、拟合、对齐及固定续写评测配置。
6. 在“训练”提交两个小模型优化器步，选择产生的 ck- 快照重跑同一提示。使用“研究”或 SDK 可指定更完整的训练配置、留出样本或外部训练器。

实验库、分块数据和产物位于 state。实验按目录不可变发布。暂停、取消与异常的数值核对记录在 evidence。约束与实测覆盖见 [模型能力表](docs/compatibility/model_capabilities.md)。

## Python SDK

从工程目录运行，服务须先启动。

~~~python
from sandbox.sdk import Client
c = Client()
spec = {"model":"tiny","prompt":"山河之间","steps":0}
base = c.wait(c.run(spec))["run"]
m = c.call("GET", "runs/"+base)
p = m["prompt_length"]-1
addr = c.call("GET", f"runs/{base}/candidates", position=p)[0]["address"]
branch = c.wait(c.run({**spec, "parent":base, "rules":[
    {"address":addr, "op":"zero", "position":p}
]}))["run"]
print(c.call("GET", "compare", a=base, b=branch, position=p))
~~~

输入替换使用 `op="replace", source=<来源 run>, source_position=<Token>`；均值使用 `op="mean"`。规则按数组顺序执行，覆盖批次 0，位置可选整数、all 或 last，阶段可选 prefill、decode、both。按快照拒绝不匹配的替换数据。小型模型可在训练任务中配置 training_rules，记录梯度裁剪前范数、优化器步、参数更新范数、Token 吞吐、显存与实际采样位置。

## MCP

使用 MCP 宿主的标准 stdio 配置。以下 JSON 是当前路径示例，服务需先启动。

~~~json
{
  "mcpServers": {
    "model-sandbox": {
      "command": "D:/Desktop/New folder (9)/model-sandbox/.venv/Scripts/python.exe",
      "args": ["-m", "sandbox.mcp_server"],
      "env": {
        "PYTHONPATH": "D:/Desktop/New folder (9)/model-sandbox",
        "MODEL_SANDBOX_URL": "http://127.0.0.1:8764",
        "PYTHONUTF8": "1"
      }
    }
  }
}
~~~

用 model_list、model_load、neuron_resolve、intervention_validate 和 experiment_run 提交实验，job_status 查询运行。activation_query 返回指定通道的切片，lens_decode 查询已保存的诊断；tuned_lens_decode 使用匹配的训练产物。scene_read/replay_seek 共享选中位置；revision 冲突返回 409。任务还提供暂停、恢复、取消、分支比较、剂量抽样、训练、分析器和结果导出。MCP 资源 `sandbox://runs/{run}` 返回快照与实验定义。

## 复现与文件

| 文件 | 可复现的内容 |
|---|---|
| verify_models.py | 稠密模型真值对照、单点干预、局部投影与最终 logits |
| verify_moe.py | 真实专家路由、未路由状态、专家通道归零和概率改变 |
| verify_embedding.py | GGUF 向量模型的真实前向和重复性 |
| verify_recipe.py | 本机原研究代码与校准插件在同前缀下的数值比较 |
| verify_backends.py | NNsight、TransformerLens 对同一 Qwen 模型的平行比较 |
| verify_workflow.py | SDK、真实 MCP 客户端、分支不变性、精确续训和检查点诊断 |
| verify_research.py | 留出探针、SAE、仿射 Lens、评测、追踪、取消及导出校验 |
| verify_plugins.py | SFT、DPO、奖励建模、GRPO、LoRA、QLoRA、剪枝、编辑、蒸馏与 NF4 代表任务 |
| verify_acceptance.py | 新增两种架构通过统一 API 完成干预，采样范围、暂停恢复与匹配 Lens |
| verify_lifecycle.py | 已进入前向后的异常与取消、Hook 回收、生成阶段掩码和组合顺序 |

可运行 `./.venv/Scripts/python.exe verify_models.py tiny qwen gpa qwen35-0.8B qwen35-2B qwen35-4B gemma3-4b`；不同验证脚本按表中所需资源分别运行。验收脚本会新建实验、检查点或覆盖**本项目 evidence 目录下的同名验收报告**。不会覆盖原研究权重。回滚平台本身只需关闭本地服务；原工作区和 E 盘的模型仍由原项目管理。
