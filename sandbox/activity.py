"""Append-only procedure history. Stores semantic actions and result references, never frames."""
import json
import time
from urllib.parse import parse_qs
from contextvars import ContextVar
from .jobs import db
origin=ContextVar("procedure_origin",default=None)
FIELDS={"run","job","model","address","layer","position","parent","rules","connections","capture","seed","steps","target","method","revision","ranges","focus","camera","tag","level","remove","conversation","a","b","lr","max_tokens","thinking","temperature","backend","task","limit","start","fit","checkpoint","panel","mode","sequence"}


def initialize():
    with db() as c:
        c.executescript("""
    CREATE TABLE IF NOT EXISTS activity(seq INTEGER PRIMARY KEY,ts REAL,actor TEXT,session TEXT,action TEXT,params TEXT,outcome TEXT,status INTEGER,job TEXT);
    CREATE TABLE IF NOT EXISTS labels(snapshot TEXT,address TEXT,tag TEXT,level TEXT,note TEXT,run TEXT,PRIMARY KEY(snapshot,address,tag));
    """)
        if "position" not in {r[1] for r in c.execute("PRAGMA table_info(labels)")}:
            c.execute("ALTER TABLE labels ADD COLUMN position INTEGER")


def emit(actor,session,action,params,outcome,status,job=None):
    with db() as c:c.execute("INSERT INTO activity(ts,actor,session,action,params,outcome,status,job) VALUES(?,?,?,?,?,?,?,?)",
                  (time.time(),actor,session,action,json.dumps(params,ensure_ascii=False),json.dumps(outcome,ensure_ascii=False),status,job))


def events(after=0,limit=96,session=None):
    with db() as c:
        sql="""SELECT a.*,j.status AS job_status,j.message AS job_message,j.result AS job_result,j.spec AS job_spec
               FROM activity a LEFT JOIN jobs j ON a.job=j.id WHERE seq>?"""
        values=[after]
        if session:sql+=" AND session=?";values.append(session)
        sql+=" ORDER BY seq LIMIT ?";values.append(limit)
        rows=[dict(x) for x in c.execute(sql,values)]
    for x in rows:
        x["params"]=json.loads(x["params"]);x["outcome"]=json.loads(x["outcome"])
        details=json.loads(x.pop("job_result") or "null") or {}
        spec=json.loads(x.pop("job_spec") or "{}")
        phase=x["outcome"].get("phase")
        if x["job"] and phase!="complete":
            for k in ("parent","model","run","address"):
                if spec.get(k) is not None:x["params"].setdefault(k,spec[k])
            details={}
        x["artifacts"]={k:details[k] for k in ("run","checkpoint","study","fit","evaluation","conversation","cache_id") if k in details}
        x["display_status"]=phase or ("已提交" if x["outcome"].get("job") else ("完成" if x["status"]<400 else "失败"))
    return rows


class Recorder:
    def __init__(self,app):self.app=app
    async def __call__(self,scope,receive,send):
        if scope["type"]!="http":return await self.app(scope,receive,send)
        path=scope["path"];method=scope["method"];headers=dict(scope["headers"])
        tool=headers.get(b"x-sandbox-tool",b"").decode()[:100]
        quiet=path.startswith(("/api/activity","/api/live/")) or (path.startswith("/api/jobs/") and method=="GET")
        if not path.startswith("/api/") or quiet or method=="OPTIONS" or (method=="GET" and not tool):
            return await self.app(scope,receive,send)
        request=bytearray();response=bytearray();status=500
        async def rx():
            msg=await receive()
            if msg["type"]=="http.request":request.extend(msg.get("body",b"")[:max(0,131072-len(request))])
            return msg
        async def tx(msg):
            nonlocal status
            if msg["type"]=="http.response.start":status=msg["status"]
            if msg["type"]=="http.response.body":response.extend(msg.get("body",b"")[:max(0,65536-len(response))])
            await send(msg)
        actor="MCP" if tool else headers.get(b"x-sandbox-actor",b"API").decode()[:36]
        session=headers.get(b"x-sandbox-session",b"local").decode()[:80]
        token=origin.set((actor,session,tool or path.removeprefix("/api/")))
        try:await self.app(scope,rx,tx)
        finally:
            origin.reset(token)
            try:p=json.loads(request or b"{}")
            except (ValueError,UnicodeError):p={"body_bytes":len(request)}
            try:o=json.loads(response or b"{}")
            except (ValueError,UnicodeError):o={}
            if not isinstance(p,dict):p={"input":p}
            p={**p,**{k:v[-1] for k,v in parse_qs(scope["query_string"].decode()).items()}}
            parts=path.split("/")
            if len(parts)>3 and parts[2]=="runs":p.setdefault("run",parts[3])
            if len(parts)>3 and parts[2]=="jobs":p.setdefault("job",parts[3])
            p={k:v for k,v in p.items() if k in FIELDS}
            summary={k:o[k] for k in ("job","run","address","revision","position","key","tag","conversation") if isinstance(o,dict) and k in o}
            if status>=400:summary["error"]=f"HTTP {status}"
            if not (summary.get("job") and method=="POST" and not path.startswith("/api/jobs/")):
                emit(actor,session,tool or path.removeprefix("/api/"),p,summary,status,summary.get("job") or p.get("job"))
