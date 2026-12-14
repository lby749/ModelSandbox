# ModelSandbox

[中文说明](README.zh-CN.md) · [Examples](examples/) · [Desktop](desktop/) · [Cloud](cloud/) · [Documentation](docs/) · [Evidence](evidence/)

Inspect activations, compare interventions and explore expert routing. The browser, Python SDK and MCP interface share experiment state, weight snapshots and background jobs.

## Start on Windows

Prepare the Python environment using the [dependency lock](requirements.lock.txt). The original environment used Python 3.13.13 and PyTorch 2.9.1+cu128. Model weights and the virtual environment are separate.

Run one service per state directory in PowerShell 7. The default device is CPU. Append -Device cuda for GPU execution.

~~~powershell
pwsh -File ./start.ps1
~~~

Open the [workbench](http://127.0.0.1:8764/) or [API reference](http://127.0.0.1:8764/docs). Close the terminal to stop the foreground service.

## Research records

[Framework integrations](docs/research/direct_integrations.md) · [Calibration recipes](docs/research/calibration_recipes.md) · [Rendering benchmarks](docs/architecture/optimization.md) · [Acceptance report in Chinese](验收报告.md)
