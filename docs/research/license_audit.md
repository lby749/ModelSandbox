# 第三方源码、权重和许可

requirements.lock.txt 和 apps/web/package-lock.json 固定本机使用的 Python 与前端依赖。record_environment.py 从对应已安装发行包收集 LICENSE、COPYING、NOTICE 以及 dist-info/licenses，写入 licenses。integration_matrix.csv 列出直接依赖的来源与实际文件。仓库内的前端构建引用这些库，随包保留相应声明。

模型权重和训练数据适用各自发布条款。Google Gemma 使用 Gemma Terms；本地下载来源为 ModelScope 的 google/gemma-3-4b-it 公开分发库，两片 SHA‑256 与 Google Hugging Face 发行元数据交叉核验。Granite 来源是 IBM 官方 Hugging Face 发布，标注 Apache‑2.0。两者各有 snapshot-source.json。只读研究模型和自建模型的原文件继续由原项目管理。

Unsloth 的 Studio/CLI 与核心代码存在不同许可，MCP Apps 文档与代码也分别授权。本平台没有打包其源码。未确认许可的软件和本地实验代码不随本项目另行分发；本地研究源码用于核对和复现实验。运行导出包存配置、数值和权重引用，不复制整个模型。尚未进行面向外部发布的完整法律审查或外部发布。

[Gemma 条款](https://ai.google.dev/gemma/terms) · [Granite 模型卡](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-instruct) · [Unsloth](https://github.com/unslothai/unsloth) · [MCP Apps](https://github.com/modelcontextprotocol/ext-apps)。

EasyEdit 与 OpenAI Transformer Debugger 的精选源码采用其固定提交附带的 MIT 许可，原文紧邻引入文件。LLM Compressor 的 LICENSE 和 NOTICE、Inspect AI 的 LICENSE 位于各自隔离环境中的发行包。ARC 测试集作者、许可、提交与分片校验见 benchmark-data/SOURCE.md 和 setup-research-workers.ps1。
