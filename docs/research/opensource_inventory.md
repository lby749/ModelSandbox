# 复用判断

本轮的三个只读调研分工使用 gpt-6-luna，分别核查 Hook 后端、训练与记录组件、已有模型与研究代码。浏览器实测使用 gpt-6.1-terra。主模型编写平台、接入模型并执行数值验收。候选广度沿用输入规格第四章，实际安装版本以 integration_matrix.csv 为准。

| 用途 | 采用或核查的组件 | 核查位置与决定 |
|---|---|---|
| 执行与干预 | PyTorch、Transformers、NNsight、TransformerLens、pyvene | Qwen2 正常运行可选 NNsight.trace 和 TransformerBridge.run_with_hooks，auto 默认 TransformerLens。来源替换和均值替换直接使用并入工程的 pyvene interchange 内核 |
| 三维与交互 | React、React Three Fiber、Three.js、OpenAI Transformer Debugger | Canvas、InstancedMesh 与 OrbitControls；Token 热图复用 Transformer Debugger 的颜色插值和分词显示源码，适配固定色标和缺失值 |
| 训练与压缩 | Transformers、PEFT、TRL、bitsandbytes、torch.nn.utils.prune | 独立模型训练；原生 Trainer、LoRA、NF4、SFTTrainer、DPOTrainer、RewardTrainer、GRPOTrainer；已跑任务见 evidence/plugin-tasks.json |
| 数据与记录 | Datasets、Zarr、PyArrow、SQLite、MLflow | Dataset.from_list、create_array、Parquet 与 MlflowClient。MLflow 通过显式登记完成的运行启用 |
| 外部接口 | 官方 MCP Python SDK、FastAPI、pluggy | stdio 协议协商、FastMCP tools/resources、插件入口点 model_sandbox.analyzers |
| 解释 | SAELens、Tuned Lens、原生梯度和因果实验 | StandardTrainingSAE.training_forward_pass 以及 encode/decode 承担 SAE。LogitLens 和 TunedLens 负责逐层解码，适配器处理各模型实际的输出变换 |
| 编辑、压缩、搜索与评测 | EasyEdit、LLM Compressor、Optuna、LM Evaluation Harness | apply_ft_to_model 定点编辑 GPT‑2，oneshot 压缩后重载；TPESampler 在发现集搜索，ARC‑Easy 调用 lm_eval.simple_evaluate |
| 其他执行器 | LLaMA Factory、Axolotl、LitGPT、Unsloth、TorchTitan、vLLM、llama.cpp | EmbeddingGemma 实际走本地 llama.cpp；其余没有当成已验证的运行器 |
| 辅助界面候选 | Model Explorer、NeuronDump、Drei、MCP Apps | 通过现有三维界面和标准 MCP 提供主流程；这些候选不列为已集成 |
| 行为记录评测 | Inspect AI 0.3.291 | 独立运行器调用 eval、Task、Sample 与 match，读回完成样本数、评分和原生 eval 日志 |
| 许可待核 | ADAG/circuits、NEURALESE | 未复制代码或分发 |

上游入口见 [Transformers](https://github.com/huggingface/transformers)、[NNsight](https://github.com/ndif-team/nnsight)、[TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)、[Three.js](https://threejs.org/docs/pages/InstancedMesh.html)、[TRL](https://github.com/huggingface/trl)、[MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk)。
