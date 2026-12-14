# 从上游代码到实验台的常用路径

Tuned Lens 的 Logit Lens 推理只需要最终投影。sync_upstream.py 从固定发行包提取 Lens.__init__ 和 LogitLens 的构造、transform_hidden、forward 四个原始方法，保留 MIT 许可。查看普通逐层预测时只加载这一小段代码。拟合训练和读取匹配权重仍用完整 TunedLens。

pyvene 的通道位置在平台层已解析。replace 和 mean 直接使用随工程保存的原版 interchange 内核，源标量使用张量广播视图，每一步不再构造新的 VanillaIntervention 模块。verify_vendored.py 在 CPU 和 CUDA 上，用多种位置数量、FP32 与 BF16 对照原版模块的输出及反向梯度。

逐层解码采用有内存上限的分块。Qwen2 FP32 合并输出投影和概率统计；自建 GPT‑2 和 BF16 模型沿用逐位置的输出投影，再批量计算 Top 8、熵、目标概率和排名。一次模型运行复用最多 8,192 个 Token 显示标签。这个选择源于 GPT‑2 测试：将该模型的所有投影直接合并，熵误差曾达到约 9.9e‑5，超过本次预先设定的 1e‑5 门槛。

网页按当前显示层请求颜色数据。返回头 X-Layer-Indices 指明行对应的真实层号，X-Channel-Count 指明通道宽度。已有客户端继续使用完整矩阵。前端以运行、位置、层号和色标模式为键，最多保留 16 MiB 数值切片，差值视图使用独立缓冲。服务端最多缓存 32 个不可变运行与层的校准统计，回放时无需逐帧重新计算基线均值和方差。

verify_optimization.py 读取相同的已保存残差，在同一 CPU 和相同模型权重上比较原版逐 Token 路径与工程内路径。它交替执行两种方法，取七轮耗时中位数。按模型核对 Top 8 ID、目标排名、概率、剩余概率和熵。Granite 额外比较完整与按层二进制接口，包括标准化与未路由 NaN。实测值在 evidence/optimization.json 和 evidence/interchange-optimization.json，时间仅代表对应样本和测量范围。
