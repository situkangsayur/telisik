"""Telisik web server (FastAPI). Used by both the web mode and the desktop window.

Set ``TELISIK_TOKEN`` to require a token for every API call (web deployment). The desktop
mode binds to 127.0.0.1 with a random per-session token, so other local users cannot reach it.
"""
from __future__ import annotations

import io
import json
import os
import secrets
import sqlite3
import threading
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from . import __version__, detector

DATA = Path(os.environ.get("TELISIK_DATA", Path.home() / ".local" / "share" / "telisik"))
STATIC = Path(__file__).resolve().parent / "static"
MAX_WORDS = int(os.environ.get("TELISIK_MAX_WORDS", 50000))
IDLE_MIN = float(os.environ.get("TELISIK_IDLE_UNLOAD_MIN", 15))  # 0 keeps the model loaded
_lock = threading.Lock()  # one GPU job at a time
_last_use = time.time()


def _idle_unloader():
    import logging
    while True:
        time.sleep(30)
        if IDLE_MIN > 0 and time.time() - _last_use > IDLE_MIN * 60:
            with _lock:
                if time.time() - _last_use > IDLE_MIN * 60 and detector.unload():
                    logging.getLogger("telisik").warning("model unloaded after %.0f idle minutes", IDLE_MIN)


threading.Thread(target=_idle_unloader, daemon=True).start()

app = FastAPI(title="Telisik", version=__version__)


def token() -> str | None:
    return os.environ.get("TELISIK_TOKEN") or None


@app.exception_handler(Exception)
async def json_errors(request: Request, exc: Exception):
    import logging
    logging.getLogger("telisik").exception("request failed")
    msg = "GPU kehabisan memori; coba lagi atau pakai window lebih kecil." if "out of memory" in str(exc).lower() \
        else f"Kesalahan server: {type(exc).__name__}"
    return JSONResponse({"detail": msg}, status_code=500)


@app.middleware("http")
async def auth(request: Request, call_next):
    t = token()
    if t and request.url.path.startswith("/api/") and request.url.path != "/api/info":
        got = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not secrets.compare_digest(got, t):
            return JSONResponse({"detail": "token salah atau tidak ada"}, status_code=401)
    return await call_next(request)


def db():
    DATA.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DATA / "history.db")
    con.execute("""create table if not exists checks(id integer primary key, created real, title text,
                   backend text, window text, words int, ai real, assisted real, human real, result text,
                   ref_name text, ref_ai real)""")
    return con


class CheckIn(BaseModel):
    text: str
    title: str | None = None
    backend: str | None = None
    window: str = "default"


def _run(text: str, title: str | None, backend: str | None, window: str) -> dict:
    text = text.strip()
    n = len(text.split())
    if n < 50:
        raise HTTPException(400, "Teks terlalu pendek; minimal 50 kata.")
    if n > MAX_WORDS:
        raise HTTPException(400, f"Teks terlalu panjang; maksimal {MAX_WORDS} kata.")
    avail = detector.available_backends()
    backend = backend or next(iter(avail), None)
    if backend not in avail:
        raise HTTPException(400, f"Model '{backend}' belum tersedia di mesin ini.")
    global _last_use
    with _lock:
        t0 = time.time()
        try:
            res = detector.analyze(text, backend, window)
        finally:
            _last_use = time.time()
        res["seconds"] = round(time.time() - t0, 1)
    title = title or " ".join(text.split()[:10]) + "…"
    with db() as con:
        cur = con.execute("insert into checks(created,title,backend,window,words,ai,assisted,human,result)"
                          " values(?,?,?,?,?,?,?,?,?)",
                          (time.time(), title, res["backend"], window, res["words"], res["share"]["ai"],
                           res["share"]["ai_assisted"], res["share"]["human"], json.dumps(res)))
        res["id"] = cur.lastrowid
    res["title"] = title
    return res


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/info")
def info():
    return {"name": "Telisik", "version": __version__, "auth": bool(token())}


@app.get("/api/backends")
def backends():
    return detector.available_backends()


@app.post("/api/check")
def check(inp: CheckIn):
    return _run(inp.text, inp.title, inp.backend, inp.window)


def extract_text(name: str, data: bytes) -> str:
    n = name.lower()
    if n.endswith((".txt", ".md", ".tex")):
        return data.decode("utf-8", errors="ignore")
    if n.endswith(".pdf"):
        from pypdf import PdfReader
        return "\n\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
    if n.endswith(".docx"):
        import docx
        return "\n\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs)
    raise HTTPException(400, "Format didukung: .txt, .md, .tex, .pdf, .docx")


@app.post("/api/check-file")
async def check_file(file: UploadFile = File(...), backend: str | None = Form(None), window: str = Form("default")):
    return _run(extract_text(file.filename or "", await file.read()), file.filename, backend, window)


@app.get("/api/history")
def history():
    keys = ["id", "created", "title", "backend", "window", "words", "ai", "assisted", "human", "ref_name", "ref_ai"]
    with db() as con:
        rows = con.execute(f"select {','.join(keys)} from checks order by id desc limit 200").fetchall()
    return [dict(zip(keys, r)) for r in rows]


@app.get("/api/history/{cid}")
def history_item(cid: int):
    with db() as con:
        r = con.execute("select title,result,ref_name,ref_ai from checks where id=?", (cid,)).fetchone()
    if not r:
        raise HTTPException(404)
    res = json.loads(r[1])
    res.update(id=cid, title=r[0], ref_name=r[2], ref_ai=r[3])
    return res


class RefIn(BaseModel):
    ref_name: str = "Pangram"
    ref_ai: float


@app.post("/api/history/{cid}/reference")
def set_reference(cid: int, inp: RefIn):
    with db() as con:
        con.execute("update checks set ref_name=?, ref_ai=? where id=?", (inp.ref_name, inp.ref_ai, cid))
    return {"ok": True}


@app.delete("/api/history/{cid}")
def history_delete(cid: int):
    with db() as con:
        con.execute("delete from checks where id=?", (cid,))
    return {"ok": True}
