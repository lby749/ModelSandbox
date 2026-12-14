# 文档第四节的直接整合

本表记录平台正常入口实际调用的上游代码。最初的 PyTorch 原型只对比了两种 Hook 后端，SAE 和仿射解码器也由本地组件计算。随后按执行规格将对应的已验证路径切到具体上游实现，保留 PyTorch 原生前向作对照。

| 规格项目 | 在实验台中如何使用 | 实际调用与验收 |
|---|---|---|
| Transformers、PyTorch | 选择本地快照，提交真实前向、训练、诊断或干预 | AutoModelForCausalLM、GPT‑2/Qwen/Gemma/Granite 真实层模块。稠密、混合架构、专家路由与向量模型分别测试 |
| TransformerLens 4.4.0 | 选择 Qwen2.5‑0.5B，干预后端使用默认 auto | sandbox/models.py 的 bridge_forward 调用 TransformerBridge.boot_transformers 和 run_with_hooks。hooks 覆盖 hook_post 与 hook_resid_post，结果直接交给统一记录器 |
| NNsight 0.8.3 | 同一快照将后端切到 nnsight | NNsight.trace 在真实 down_proj 输入及层输出读取、施加同一规则，记录 run_id；每个模型实例只由一个后端持有 |
| pyvene 0.1.8 | 研究面板或 MCP 提交 replace、mean | 将上游 intervention_utils.py 原样并入 vendor/pyvene_core，已解析的通道切片直接进入 interchange 核心。VanillaIntervention 保留作独立的数值与梯度对照 |
| Tuned Lens 0.2.0 | “预测”显示 Logit Lens；“研究”拟合指定层的 Tuned Lens，随后使用匹配产物解码 | 高频 Logit Lens 将上游四个推理方法直接并入 vendor/tuned_lens_core。训练与匹配解码继续调用上游 TunedLens、layer_translators 和 forward。SnapshotUnembed 负责模型实际的最终归一化和输出变换 |
| SAELens 6.56.1 | “研究 → 探针、SAE 与 Tuned Lens”，method 取 sae | StandardTrainingSAE.training_forward_pass 使用上游的训练损失，encode/decode 处理留出数据，保存特征权重、上游配置与重建误差 |
| OpenAI Transformer Debugger | “神经元 → 按 Token 查看激活” | 从固定提交选择性引入 colors.ts 与 tokenRendering.tsx。TokenProfile 移植 tokenHeatmap 的展示方式，改用本机固定正负色标、原生提示及空值状态 |
| React、R3F、Three.js | 水平层板、立方块、选择、双视图、镜头和回放 | 实际 Canvas、InstancedMesh、OrbitControls，已通过 Edge 软件和 RTX 5070 硬件渲染测量 |
| Transformers、PEFT、TRL、bitsandbytes | “训练”及“研究 → 对齐、奖励与 QLoRA” | LoRA 适配器可保存与合并。SFTTrainer、DPOTrainer、RewardTrainer、GRPOTrainer、DistillationTrainer 和 QLoRA 作业产出真实权重或奖励头。TRL 蒸馏任务在 tiny-bpe 上共享师生词表 |
| EasyEdit | “研究 → EasyEdit 局部知识编辑”，或 MCP model_edit | 固定提交的 apply_ft_to_model、FTHyperParams 与原 util 模块，按输入请求更新 GPT‑2 的指定 MLP 投影。在原提示和两个对照提示上测最终分布，保存新快照 |
| LLM Compressor 0.15.0 | “研究 → LLM Compressor 压缩”，或 MCP model_compress | 独立 CPU worker 调用 oneshot 和 QuantizationModifier，将 lm_head 压为 W8A16、保存、重新加载并运行同组文本。权重文件从 40,205,240 减至 33,979,480 字节 |
| HF Datasets、LM Evaluation Harness 0.4.13 | “研究 → ARC-Easy 标准评测”，或 MCP benchmark_run | HFLM 和 simple_evaluate 使用框架自带的 ARC-Easy 任务模板，读取固定提交的官方测试集 Parquet。已执行 4 题、16 个候选打分；可提高 limit |
| Optuna 5.1.0 | “研究 → Optuna 剂量搜索”，或 MCP dose_search | create_study、TPESampler、Study.optimize 与 SQLite 试验记录。搜索使用发现集，固定最优剂量后再跑独立留出提示 |
| Inspect AI | “研究 → Inspect AI 生成结果评分”，或 MCP inspect_evaluation | 独立环境通过 inspect_ai.eval、Task、Sample 与 exact match scorer 对已经冻结的真实模型生成记录评分，写 Inspect 原生日志 |
| Zarr、PyArrow、MLflow | 激活切片、事件与结果导出，“登记到本地 MLflow” | 实际分块数组、Parquet、MlflowClient 运行和产物。SQLite 负责场景并发与作业状态 |
| MCP Python SDK、pluggy | 标准 stdio 工具、资源、可信插件 | 使用官方 FastMCP、ClientSession 和 pluggy 入口点。SDK 与网页都调用同一 HTTP 服务 |
| llama.cpp | 已有 Google EmbeddingGemma 的 GGUF 验证 | 调用本机现成 llama-server 的 embeddings 接口，记录文件哈希、真实向量维数与重复运行差异 |

数值与真实任务记录在 evidence/upstream-integration.json、easyedit.json、compressor.json、harness.json、trl-distillation.json 及 upstream-service-mcp.json。浏览器端实际调起 ARC‑Easy 和逐 Token 热图的验收见 evidence/upstream-ui.json。具体源码移植路径、固定提交和散列在 selected-source.json。EasyEdit 的原始根许可、工具源文件及 Transformer Debugger 的 MIT 文本分别保存在 vendor/easyeditor 和 apps/web/src/upstream。

## 文档中列为可选、替代或待核的部分

| 项目 | 本机决定 |
|---|---|
| Drei、Google Model Explorer、NeuronDump | 当前场景直接使用 R3F、Three.js 和官方 OrbitControls。未接入这三个项目 |
| LLaMA Factory、Axolotl、LitGPT、TorchTitan、Unsloth、vLLM | 现有小模型、全参、对齐、蒸馏与低比特任务走已验证的本地训练器。上述替代或分布式框架未接入 |
| MCP Apps SDK | 已交付标准 MCP 工具与独立网页。宿主内嵌面板未接入 |
| ADAG/circuits、NEURALESE | 保留为待核候选，未复制项目源码 |

## 离线复跑

从工程目录运行 verify_upstream.py，可独立复跑两套 Hook 后端、pyvene、SAELens、Tuned Lens 及 Optuna。verify_external_tasks.py 运行 EasyEdit、LLM Compressor 和 LM Evaluation Harness。服务启动后运行 verify_upstream_http.py，通过真正的 MCP 客户端重复关键任务。

LLM Compressor 的独立环境使用 Torch 2.10.0+cpu 和 Transformers 5.21.0；主研究服务使用 Torch 2.9.1+cu128 和 Transformers 5.22.1。Inspect AI 也有独立环境。其完整包锁分别为 compression-worker.lock.txt、inspect-worker.lock.txt。ARC-Easy 读取 allenai/ai2_arc 的提交 210d026faf9955653af8916fad021475a3f00453，许可 CC‑BY‑SA‑4.0，本地文件经上游 LFS SHA‑256 校验。
