import json
import sqlite3
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

from .models import STATE


@contextmanager
def db():
    con = sqlite3.connect(STATE/"sandbox.sqlite",timeout=15)
    con.row_factory = sqlite3.Row
    try:
        with con:
            yield con
    finally:
        con.close()


def initialize():
    with db() as con:
        con.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, kind TEXT, spec TEXT, status TEXT, message TEXT, result TEXT, cancel INTEGER DEFAULT 0, ts REAL, idem TEXT UNIQUE);
        CREATE TABLE IF NOT EXISTS scene(id INTEGER PRIMARY KEY,revision INTEGER,data TEXT);
        INSERT OR IGNORE INTO scene VALUES(1,0,'{}');
        UPDATE jobs SET status='interrupted',message='服务上次退出，任务未完成' WHERE status IN ('queued','running');
        """)
        if "pause" not in {row[1] for row in con.execute("PRAGMA table_info(jobs)")}:
            con.execute("ALTER TABLE jobs ADD COLUMN pause INTEGER DEFAULT 0")
        con.execute("UPDATE jobs SET status='interrupted',message='服务上次退出' WHERE status='paused'")


pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix="model-owner")
runtime = None


def owned_runtime(model,variant="native"):
    global runtime
    if runtime is None or runtime.meta["key"]!=model or runtime.execution_variant!=variant:
        runtime = None
        from .models import Runtime
        runtime = Runtime(model)
        runtime.execution_variant=variant
    return runtime


class Cancelled(Exception):
    pass


def submit(kind, spec, handler, idem=None):
    key = uuid.uuid4().hex
    body = spec.model_dump_json()
    with db() as con:
        inserted = con.execute("INSERT OR IGNORE INTO jobs(id,kind,spec,status,message,ts,idem) VALUES(?,?,?,'queued','等待计算资源',?,?)",
                               (key,kind,body,time.time(),idem)).rowcount
        if not inserted:
            row = con.execute("SELECT * FROM jobs WHERE idem=?",(idem,)).fetchone()
            if row["spec"]!=body or row["kind"]!=kind:
                raise ValueError("幂等键已用于其他实验")
            return {"job":row["id"]}
    def work():
        started=time.monotonic()
        previous=[None]
        def progress(message):
            if who and previous[0]!=message:
                import re
                observed=re.search(r"记录第 (\d+) 层，生成步 (\d+)",message)
                phase={"layer":int(observed[1]),"generation_step":int(observed[2])} if observed else {}
                emit(who[0],who[1],who[2]+"/进度",{"job":key,**phase},{"phase":message[:256]},200,key)
                previous[0]=message
            while True:
                with db() as con:
                    row=con.execute("SELECT cancel,pause FROM jobs WHERE id=?",(key,)).fetchone()
                    if row["cancel"]:raise Cancelled("已在计算边界取消")
                    if time.monotonic()-started>getattr(spec,"max_seconds",86400):raise Cancelled("已达到任务时间预算")
                    if not row["pause"]:
                        con.execute("UPDATE jobs SET status='running',message=? WHERE id=?",(message,key))
                        return
                    con.execute("UPDATE jobs SET status='paused',message=? WHERE id=?",("计算暂停于 "+message,key))
                time.sleep(.25)
        result = None
        try:
            progress("加载模型与配置")
            result = handler(key,spec,progress)
            status,msg = "complete","计算完成"
        except Cancelled as exc:
            status,msg = "cancelled",str(exc)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            status,msg = "failed",f"{type(exc).__name__}: {exc}"
        with db() as con:
            con.execute("UPDATE jobs SET status=?,message=?,result=? WHERE id=?",(status,msg,json.dumps(result,ensure_ascii=False),key))
        if who:
            refs={k:v for k,v in (result or {}).items() if k in ("run","checkpoint","conversation","cache_id","study","fit","evaluation")}
            emit(who[0],who[1],who[2]+"/结束",{"job":key},{**refs,"phase":status},200 if status=="complete" else 409,key)
    from .activity import origin,emit,FIELDS
    who=origin.get()
    if who:emit(who[0],who[1],who[2],{k:v for k,v in spec.model_dump().items() if k in FIELDS},{"job":key},200,key)
    pool.submit(work)
    return {"job":key}


def status(key):
    with db() as con:
        row = con.execute("SELECT id,kind,status,message,result,ts,cancel,pause FROM jobs WHERE id=?",(key,)).fetchone()
    if row is None:
        raise ValueError("任务不存在")
    return {**dict(row),"result":json.loads(row["result"] or "null")}
