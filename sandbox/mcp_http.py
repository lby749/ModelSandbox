"""Loopback transport for MCP Apps hosts. stdio remains available independently."""
import os
import uvicorn
from starlette.middleware.cors import CORSMiddleware
from .mcp_server import mcp


if __name__=="__main__":
    origins=os.environ.get("MODEL_SANDBOX_HOST_ORIGINS","http://localhost:8080,http://127.0.0.1:8080").split(",")
    app=CORSMiddleware(mcp.streamable_http_app(),allow_origins=origins,allow_methods=["GET","POST","DELETE","OPTIONS"],
                       allow_headers=["*"],expose_headers=["mcp-session-id","mcp-protocol-version"])
    uvicorn.run(app,host="127.0.0.1",port=int(os.environ.get("MODEL_SANDBOX_MCP_PORT","3001")))
