"""Device selection shared by the model loader and the compute status endpoint."""
import os
import platform

import torch


def selected_device():
    requested = os.environ.get("MODEL_SANDBOX_DEVICE", "cpu").strip().lower()
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        device = torch.device(requested)
    except (ValueError, RuntimeError) as exc:
        raise ValueError(f"未知的计算设备 {requested!r}") from exc
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("请求了 CUDA，但当前 PyTorch 未检测到可用 GPU。请检查运行时类型、驱动和 PyTorch 构建。")
        index = torch.cuda.current_device() if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError(f"请求 cuda:{index}，运行时只分配了 {torch.cuda.device_count()} 个可见 GPU")
        return f"cuda:{index}"
    return str(device)


def load_dtype(preferred,device):
    requested=os.environ.get("MODEL_SANDBOX_DTYPE","auto")
    if requested not in ("auto","float32","float16","bfloat16"):
        raise ValueError(f"未知的模型加载精度 {requested!r}")
    dtype=preferred if requested=="auto" else requested
    if dtype=="bfloat16" and torch.device(device).type=="cuda" and torch.cuda.get_device_capability(device)[0]<8:
        if requested=="bfloat16":
            raise ValueError("所选 GPU 不支持原生 BF16。请选 auto 或 float32。")
        dtype="float32"
    return getattr(torch,dtype)


def compute_status(runtime=None, verify=False):
    result = dict(service="model-sandbox", protocol=1, pid=os.getpid(),
                  instance=os.environ.get("MODEL_SANDBOX_INSTANCE"),
                  provider=os.environ.get("MODEL_SANDBOX_PROVIDER", "local"),
                  requested=os.environ.get("MODEL_SANDBOX_DEVICE", "cpu"),
                  platform=platform.system(), torch=str(torch.__version__),
                  cuda_build=torch.version.cuda, gpus=[], ready=False, verified=False)
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        result["gpus"].append(dict(device=f"cuda:{i}", name=props.name, total_bytes=props.total_memory))
    try:
        selected = selected_device()
        result["selected"] = selected
        dtype = load_dtype("float32",selected)
        result["probe_dtype"] = str(dtype)
        if verify:
            values = torch.tensor([2., 3.], device=selected, dtype=dtype)
            if values.square().sum().item() != 13.:
                raise RuntimeError("设备数值校验失败")
            result["verified"] = True
        result["ready"] = True
    except (ValueError, RuntimeError) as exc:
        result["error"] = str(exc)
    if runtime is not None:
        parameter = next(runtime.model.parameters(), None)
        result["loaded_model"] = {"key":runtime.meta["key"],
                                  "device":str(parameter.device) if parameter is not None else str(runtime.device),
                                  "dtype":str(getattr(runtime.model,"dtype",getattr(parameter,"dtype","unknown")))}
    return result
