# 实验服务与模型适配

浏览器、stdio MCP 与 Python SDK 都向同一个本地 FastAPI 服务提交实验。SQLite 保存任务、幂等键和带修订号的场景。一个串行 worker 持有可变模型，TRL 作业使用独立 Python 进程。只启动一个服务进程。模型文件独立于工作区中的运行记录。

## 数值契约

GPT‑2 观察 GELU 后、Conv1D 输出投影前的中间通道。Qwen2 和 Qwen3.5 观察 SwiGLU 乘积。Gemma 3 观察门控 GELU 乘积，沿多模态外壳进入文本层。GPA 的文本支路使用该项目继承的 Qwen2 主干和 GPA 自身权重；语音编码器不在这条路径上。

Granite MoE 使用 Transformers eager 的实际路由与专家投影。实验期间在专家函数范围内观察 PyTorch linear 调用，按选中行和专家权重指针建立映射。保存路由选中的 ID、权重及实际执行通道的值。若切换融合后端导致目标投影未经过观察器，执行报错。存储使用展平轴，用户地址始终保留专家号。

Qwen2 的 auto 模式直接调用 TransformerBridge。实验定义可指定 nnsight 或 native；每次前向只使用一种 Hook 管理系统。其他家族继续采用 PyTorch 作用域 Hook 以保留投影、混合注意力及专家路由语义。独立对照见 evidence/backend-comparison.json；正常实验的原生激活、干预后激活、残差及最终分布对照见 evidence/upstream-integration.json。

## 解码和回放

每个位置保存最终全词表概率、实际温度和截断后的采样摘要，以及每个采集层的 Logit Lens 摘要。层输入 t 预测 t+1。按模型实际输出变换解码，Granite 包括 logits 缩放；Top 8 保留全词表归一化后的概率。训练所得 Tuned Lens 绑定快照、层和权重，结果独立于原始 Logit Lens。

生成采用完整前缀重算。保留 prefill 阶段与后来 decode 各 Token 的位置掩码，重算历史前缀时在同一位置重施规则。历史规范、张量、预测与父子关系独立保存。两次输入前缀有分叉时，比较服务报告第一个不匹配的位置。

每个完整生成步先落 Zarr 数值和 Parquet 事件，再原子推进 cursor.json。外部读者只认已提交的游标。完成运行的 manifest.json 最后发布。服务重启时把未完成作业登记为 interrupted。浏览已经保存的实验不依赖模型常驻内存。

## 地址和数据

稠密地址使用 L1N3，专家地址使用 L1E8N111。地址还包括 snapshot_id、module_path、tensor_stage、expert、channel 与 index_base=0。对于分片权重，快照标识来自所有权重分片、配置与分词文件的 SHA‑256。服务在本机缓存指纹，文件大小或时间戳改变即重新计算。

实验定义、捕获范围与规则模型在 sandbox/contracts.py；完整 HTTP Schema 可从运行服务的 /openapi.json 读取。运行目录的 pre、post、residual、final、route_ids 和 route_weights 使用 Zarr；事件包含 run 目录所标识的运行、seq、step、phase、position 和 layer。最终 ZIP 附逐文件 SHA‑256。
