import os
import time

import httpx
from contextvars import ContextVar

tool_context=ContextVar("sandbox_tool",default=None)


class Client:
    def __init__(self,url=None):
        self.url=(url or os.environ.get("MODEL_SANDBOX_URL","http://127.0.0.1:8764")).rstrip("/")+"/api/"

    def call(self,method,path,body=None,**params):
        ctx=tool_context.get()
        headers={"x-sandbox-actor":"SDK"} if ctx is None else {"x-sandbox-tool":ctx[0],"x-sandbox-session":ctx[1]}
        r=httpx.request(method,self.url+path,json=body,headers=headers,params={k:v for k,v in params.items() if v is not None},timeout=180,trust_env=False)
        if r.is_error:
            raise ValueError(f"{r.status_code}: {r.text[:1200]}")
        return r.json()

    def run(self,spec,idem=None):
        return self.call("POST","experiments",spec,idem=idem)["job"]

    def wait(self,job,timeout=600):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            item=self.call("GET","jobs/"+job)
            if item["status"]=="complete":return item["result"]
            if item["status"] in ("failed","cancelled","interrupted"):raise RuntimeError(item["message"])
            time.sleep(.25)
        raise TimeoutError(job)
