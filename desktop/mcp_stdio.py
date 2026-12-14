"""Start the local MCP server against the desktop window's active workspace."""
import os
import sys
from pathlib import Path

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
if "MODEL_SANDBOX_URL" not in os.environ:
    state=Path(os.environ.get("MODEL_SANDBOX_STATE",Path(os.environ.get("LOCALAPPDATA",Path.home()/".local/share"))/"ModelSandbox"))
    port=int((state/"desktop-port.txt").read_text(encoding="ascii"))
    os.environ["MODEL_SANDBOX_URL"]=f"http://127.0.0.1:{port}"
from sandbox.mcp_server import mcp
mcp.run()
