# 工作包状态与证据

| 工作包 | 目前可核对的产物 |
|---|---|
| 环境与已有资产 | evidence/environment.json，docs/research/source_provenance.md，历史 9B 路径与本机模型表 |
| 开源评估 | docs/research 下的清单、版本、许可证与来源，evidence/backend-comparison.json |
| 参考模型与地址 | evidence 下的 tiny、qwen、三个 qwen35、gpa、gemma3-4b、granite-moe 和 embeddinggemma |
| 实验协议与服务 | sandbox/contracts.py、服务 /openapi.json、SQLite 作业与场景，SDK/MCP/浏览器共用数据 |
| 干预与研究配方 | 原生单点、联合、替换、校准与作用域；evidence/hook-lifecycle.json、original-recipe.json |
| 解码与回放 | Zarr、Parquet、不可变 manifest、生成步提交游标、概率摘要与导出校验；evidence/platform-acceptance.json |
| 三维交互 | 浏览器实际拾取、飞行、范围选择、MoE 子板、双视图与 Top 8，见 evidence/ui-acceptance.json |
| 解释与评测 | 剂量、归因、匹配随机对照、恢复、按提示的 bootstrap 区间、留出探针/SAE/Lens；evidence/research-workflow.json |
| 训练与修改 | evidence/plugin-tasks.json、workflow.json；训练器、检查点、奖励头、权重与 README 的使用路径 |
| 多入口验收 | evidence/workflow.json、ui-acceptance.json、platform-acceptance.json；包含使用不同架构的服务端真实实验 |

用户已决定保留两种配方各自的原名。对应原始代码、统计量和执行范围见 research/calibration_recipes.md。9B 只有历史证据，本轮按用户指示补下的是 Gemma‑3‑4B 和小型 MoE。

公开扩展入口分别覆盖模型适配器、分析器和通用组件。通用组件包含干预、评分、训练、导出与指标面板。分布式训练、宿主内嵌 MCP Apps、第三方自行编写的浏览器代码与长时间压测尚未验收。操作级范围以模型表和实测报告为准。
