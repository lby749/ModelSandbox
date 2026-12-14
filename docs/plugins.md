# 接入分析器和模型

可信 Python 包可注册 model_sandbox.analyzers 入口点。入口对象使用 pluggy.HookimplMarker("model_sandbox") 标记 analyzers 方法，返回名称到 (manifest, calculate) 的字典。manifest 列出算法、版本、协议、资源和来源。注册名必须唯一。calculate 接收拟合定义、绑定模型、发现集、独立留出集和进度回调，返回可保存为 safetensors 的 PyTorch 模块与 JSON 的证据结果。现成例子在 sandbox/analysis_plugins.py。研究服务只执行本机安装的可信插件。

数据集中的每个运行都绑定快照和层，重复输入前缀不能同时出现在发现与留出集合。探针要求两类训练标签，SAE 的地址空间属于 fit ID。拟合后用 /api/lenses 提交指定位置的 Tuned Lens 解码。可在界面“研究”中编辑相同 JSON 定义。模型读取通过明确的家族适配，GGUF 向量模型使用独立运行器。外部模型路径可在工程根 local-models.json 中登记为本地 key 到目录的映射；仅列出已实现且实际模型结构匹配的 adapter，注册新家族需要添加数值验收。

训练后端走现有 TRL、PEFT 和 Transformers。/api/alignment 当前在具有标准 BPE 分词器的 tiny-bpe 实验模型上运行；/api/training 使用独立小模型及其检查点。QLoRA 与 NF4 需要 CUDA 和 bitsandbytes，奖励头有独立目录，无法充当词表解码头。训练精确恢复需要 optimizer.pt 与对应训练配置、RNG 和数据游标。TRL 的权重导出只作为新任务初始化或诊断快照，保存模式由结果 resumable 字段标识。

通用组件通过发行包入口点 model_sandbox.components 注册。入口函数返回 category、version、interface_version、license、input_schema、output_schema、requirements、determinism、resource_estimate 和 handler。可视化、评分、训练和导出组件接收 (parameters, progress)；干预算子接收 (selected_tensor, parameters)，在规则中使用 op=plugin、algorithm 和 parameters。GET /api/plugins 可读取元数据；POST /api/components 提交通用任务。run_summary 为真实记录生成指标面板，fixed_completion、local_training、replay_zip 和 channel_scale 演示其他类别。

第三方模型适配器通过 model_sandbox.adapters 登记，以 config.json 的 model_type 命名。适配器提供 describe(path,files)、resolve(metadata,address) 和 load(metadata,device)。load 返回符合 Runtime 执行契约的对象，承担 token 编解码、投影、层、Lens 和模型前向。新家族必须先核查其原生张量及最终归一化。当前已实测的家族均在工程内，第三方发布包的兼容性取决于实现。
