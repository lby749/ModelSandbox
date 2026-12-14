"""Start a loopback-only Model Sandbox on an allocated VM or in a notebook."""
import argparse
import os
import socket
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("vm", "colab"), default="vm")
    parser.add_argument("--device", default="cuda", help="cuda, cuda:N, auto or cpu")
    parser.add_argument("--dtype", choices=("auto","float32","float16","bfloat16"),default="auto")
    parser.add_argument("--port", type=int, default=8764)
    parser.add_argument("--state", type=Path, required=True)
    args = parser.parse_args()
    state = args.state.expanduser().resolve()
    os.environ.update(MODEL_SANDBOX_DEVICE=args.device, MODEL_SANDBOX_DTYPE=args.dtype, MODEL_SANDBOX_PROVIDER=args.provider,
                      MODEL_SANDBOX_STATE=str(state), MODEL_SANDBOX_PORTABLE="1")
    from .compute import compute_status
    from filelock import FileLock, Timeout
    import uvicorn
    status = compute_status(verify=True)
    if not status["ready"]:
        parser.exit(2, status["error"] + "\n")
    if status["selected"].startswith("cuda"):
        import torch
        torch.cuda.set_device(status["selected"])
    state.mkdir(parents=True, exist_ok=True)
    lock = FileLock(state/".cloud-runtime.lock")
    try:
        lock.acquire(timeout=0)
    except Timeout:
        parser.exit(2, f"工作区已有运行中的云端服务：{state}\n")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", args.port))
            listener.listen(128)
            print(f"Model Sandbox · {args.provider} · {status['selected']} · 127.0.0.1:{listener.getsockname()[1]}",flush=True)
            server = uvicorn.Server(uvicorn.Config("sandbox.service:app",access_log=False))
            server.run(sockets=[listener])
            if not server.started:
                raise RuntimeError("计算服务未成功启动")
    finally:
        lock.release()


if __name__ == "__main__":
    main()
