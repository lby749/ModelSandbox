# 云 GPU 工作区

云端运行推理、采集和任务队列。模型目录和记录目录都位于计算主机。首次连接可在「计算资源」查看实际分配的显卡、显存、PyTorch 构建和当前模型设备，并运行一次数值验证。

## 带 SSH 的 Linux GPU 主机

使用已分配的 NVIDIA GPU 和带 CUDA 的 PyTorch 环境，推荐 Python 3.12。解压 ModelSandbox-Cloud.zip，在解压目录运行：

```sh
python -m pip install -r cloud/requirements.txt
python -m sandbox.cloud_runtime --provider vm --device cuda:0 --state ~/model-sandbox-state --port 8764
```

将状态目录放在支持 SQLite 文件锁的持久磁盘。可在 tmux 中启动服务，让本地电脑断开后云端任务继续运行。服务进程或虚拟机重启后，原来正在计算的任务会显示「已中断」。保留状态目录和模型文件，可以重新读取已经完成的记录。多卡主机通过 `cuda:N` 选择运行时可见的第 N 张卡。自动精度在缺少原生 BF16 的 CUDA 卡上以 FP32 加载原 BF16 模型，显存需求将相应增加。

在桌面电脑用已有 SSH 别名建立本地转发：

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18764:127.0.0.1:8764 my-gpu
```

在实验台「计算资源」中输入本机转发端口 18764 后打开云工作区，也可用浏览器打开 http://127.0.0.1:18764 。模型通过「接入模型」登记云端绝对路径。重新连到同一服务即可恢复查看任务。在远程会话使用的 MCP 客户端设置 `MODEL_SANDBOX_URL=http://127.0.0.1:18764`，继续使用桌面包的 `app/mcp_stdio.py`。在云主机直接运行 stdio 时也可用 `python -m sandbox.mcp_server`。

## Google Colab

在 Colab 上传本包内的 `cloud/ModelSandbox-Colab.ipynb`，选择可用的 GPU 运行时，再按单元执行。笔记本检验实际设备，在运行时内调用同一套实验 API，提供生成、状态查询与记录导出。下载模型前可改用自己的云端目录。Colab 的计算单元余额和费率请在 Colab 的资源面板查看；实际分配设备由平台决定。

运行时回收会丢失临时磁盘。结束前下载记录，需跨重启使用的模型和结果可自行放在持久存储。笔记本最后一个单元可以关闭该实验服务，释放 Colab 计算资源还需在 Colab 中断开并删除运行时。

基础依赖覆盖本地模型登记、原生推理、激活干预、采集回放、SDK 与 MCP。压缩、Inspect 等独立工作器使用相应平台的 Python 环境。Windows 便携运行时与模型权重另行管理。
