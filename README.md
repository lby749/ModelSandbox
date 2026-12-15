# ModelSandbox

[GitHub Release / 版本发布页](https://github.com/lby749/ModelSandbox-Public/releases/tag/engineering-2026-12-14) · [ATLAS bilingual papers / ATLAS 双语论文](https://github.com/lby749/ATLAS-Public/releases/tag/preprint-2026-12-14) · [中文使用说明](README.zh-CN.md)

ModelSandbox is the observation and experiment workbench for ATLAS. It supports inspecting activation traces and expert routing, comparing baseline and intervention runs, and keeping experiment state and records accessible through a web workbench, Python SDK and MCP interface. The repository documents Windows setup, integrations and acceptance evidence. Model weights and the local virtual environment are separate.

ModelSandbox 是 ATLAS 的观测与实验工作台，用于查看激活轨迹和专家路由、比较干预前后的运行，并通过网页工作台、Python SDK 和 MCP 访问实验状态及记录。仓库提供 Windows 启动说明、框架集成和验收记录，模型权重与本地虚拟环境另行准备。

[Examples / 示例](examples/) · [Integration guide / 框架集成](docs/research/direct_integrations.md) · [Calibration notes / 校准说明](docs/research/calibration_recipes.md) · [Rendering benchmarks / 渲染实测](docs/architecture/optimization.md)

## Start on Windows

Prepare the Python environment using the [dependency lock](requirements.lock.txt). The original environment used Python 3.13.13 and PyTorch 2.9.1+cu128. Model weights and the virtual environment are separate.

Run one service per state directory in PowerShell 7. The default device is CPU. Append -Device cuda for GPU execution.

~~~powershell
pwsh -File ./start.ps1
~~~

Open the [workbench](http://127.0.0.1:8764/) or [API reference](http://127.0.0.1:8764/docs). Close the terminal to stop the foreground service.

## Research records

[Framework integrations](docs/research/direct_integrations.md) · [Calibration recipes](docs/research/calibration_recipes.md) · [Rendering benchmarks](docs/architecture/optimization.md) · [Acceptance report in Chinese](验收报告.md)
