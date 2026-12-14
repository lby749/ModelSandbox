# 来源与对应关系

输入规格为 D:/Downloads/Model_Sandbox_完整方案与执行提示词.md。原工作区的 fixed_tokenizer.py 仍负责自建模型的固定字符/字节映射；现有 BPE tokenizer.json 使用 tokenizers 直接读取。Qwen2.5 参考权重沿用 research/reference_only/Qwen2.5-0.5B/REFERENCE_ONLY.json 的身份与约束。

Qwen3.5 和 GPA 来自 E:/gpa_assets。GPA 的 modeling_arkasr.py 继承 Qwen2ForCausalLM 并增加音频模块，平台仅加载其文本支路并检查缺失权重。Qwen3.5-0.8B 本地单文件完整，遗留 index 指向旧分片名；Transformers 选择实际存在的完整单文件。2B、4B 按本地分片加载。测试记录含所用文件哈希。

历史研究位于 D:/Desktop/New folder (8)。Qwen35_EvilNeuron/method.md 与 src/steer.py 对应残差范数，tk/core.py 的 calibrate_medians 对应投影输入范数。按用户确认，两种配方保留各自原名。平台分别登记 residual_median_add 与 tk_z_median_add。verify_recipe.py 在普通中文提示上直接调用两份原始校准和 Steering，与平台同位置干预作数值比较。逐项口径见 calibration_recipes.md。

已有 WorkbenchV3_Delivery_20261118 的 START_HERE_ZH.md 将其适用范围限定为历史 CPU 审计与固定玩具模型，本项目保留该边界。Google EmbeddingGemma 使用 D:/Desktop/New folder (11) 下现有 GGUF 和配套 llama-server；完整命令、量化文件哈希和维数见 evidence/embeddinggemma.json。

新下载的模型位于 models 下。Gemma 两片分别由发布方元数据核对，Granite 使用固定 Hugging Face 提交。直接并入的 EasyEdit、Transformer Debugger、Tuned Lens、pyvene 文件及方法由 sync_upstream.py 按固定提交或固定发行包同步。selected-source.json 保存原路径、版本、SHA‑256、落地位置与改动说明，许可证紧邻对应源码。其余依赖通过已锁定发行包或隔离 worker 调用。
