# 两种校准配方

按用户确认，实验台保留以下两个原研究入口与各自名称。选择模型和校准运行后，在“神经元 → 选中通道干预”中选择相应配方，或通过 SDK 的规则字段指定。平台在分支 manifest 的 resolved_rules 中记录实际注入值，在 spec.rules 中保留剂量、来源运行、阶段及位置。

| 界面来源名称 | 规则 ID | 校准行为 |
|---|---|---|
| tk/core.py · 投影输入范数 | tk_z_median_add | 在指定层收集 down_proj 实际输入向量的 L2 范数。多 Token 提示丢弃首 Token，单 Token 使用该位置。原脚本使用 torch.median。界面配方作用于选中位置 |
| src/steer.py · 层输出残差范数 | residual_median_add | 采用原脚本 calibrate_medians 的 hidden_states[L+1]。跳过少于三个 Token 的输入，去掉首 Token 后使用 NumPy 中位数。界面对应 Steering 的 mode=in，在所有位置生效。最后一层按实际 hidden_states 语义处理最终归一化 |

两者都使用用户给出的相对剂量、相应中位数及所选输出投影列的范数求得加性注入量。原始代码位于 D:/Desktop/New folder (8)/Qwen35_EvilNeuron。两份脚本的隐藏状态、统计口径和位置选择分别记录，同一个数值剂量不能当成同一项实验。

verify_recipe.py 在 Qwen3.5‑0.8B 和普通中文提示上直接执行两个本地脚本的校准、注入及前向。证据位于 evidence/original-recipe.json 和 evidence/residual-recipe.json。验收覆盖源算子与同一输入的输出对照，未将这些结果外推到旧项目所有行为实验或其他模型。

### 等范数随机方向对照（MCP）

`random_direction_run` 使用与 `experiment_run` 相同的请求和任务查询方式，并要求填写 `spec.residual_control`。其中 `layer` 为从零开始的层号，`source` 为同一模型快照的精确、无干预校准记录，`seed` 固定高斯方向，`dose` 的绝对值决定写入范数。请求使用原生稠密 FFN，并将目标层列入采集。

每次前向在该层输出投影之后，对所有提示和生成位置加入同一向量。写入前向量会转为模型激活精度。记录中的 `resolved_residual_control` 提供校准中位数、方向摘要、目标范数、转换后的范数、首位置实际变化范数和执行次数。零剂量可用于检验无效应。

比较单通道和随机方向时，两者填写同一个校准记录。当前接口读取一条校准运行。本轮 0.5B 使用既有的 116 Token 主实验校准。原始 Stage B 对六段文本各自前向、分别去掉首 Token，再合并位置范数取中位数，两种校准口径需在报告中区分。
