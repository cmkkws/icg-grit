"""One HTTPS attempt per reservation. Only successful, durable responses may replay."""
import hashlib
import http.client
import json
import os
import sqlite3
import subprocess
import time
from functools import lru_cache

PROJECT = "gen-lang-client-0830503589"
MODELS = {"vertex": "gemini-4-neon", "deepseek": "deepseek-flash"}
# USD per million tokens in tenths of a dollar. No cache or off-peak discount.
RATES = {"vertex": (30, 150), "deepseek": (3, 12)}
LIMITS = {"vertex": 25, "deepseek": 4}
MAX_OUT = 4096
UNIT = 10_000_000


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def payload(provider, messages, schema, mode):
    structured = mode == "json"
    if provider == "vertex":
        config = dict(maxOutputTokens=MAX_OUT, thinkingConfig={"thinkingLevel": "LOW"})
        if structured:
            config.update(responseMimeType="application/json", responseJsonSchema=schema)
        parts = lambda m: [{"text": m["content"]}]
        body = dict(contents=[dict(role="user" if m["role"]=="user" else "model", parts=parts(m))
                              for m in messages if m["role"] != "system"], generationConfig=config)
        system = [p for m in messages if m["role"]=="system" for p in parts(m)]
        if system:
            body["systemInstruction"] = {"parts": system}
        return body
    if provider != "deepseek":
        raise ValueError(provider)
    msgs = [dict(m) for m in messages]
    body = dict(model=MODELS[provider], messages=msgs, thinking={"type":"enabled"},
                reasoning_effort="low", max_tokens=MAX_OUT, stream=False)
    if structured:
        body["response_format"] = {"type":"json_object"}
        # DeepSeek JSON mode has no schema parameter.
        instruction = "Return only JSON matching this schema: " + encode(schema).decode()
        if msgs[0]["role"]=="system":
            msgs[0]["content"] += "\n" + instruction
        else:
            msgs.insert(0,dict(role="system",content=instruction))
    return body


@lru_cache(maxsize=1)
def token(period):
    return subprocess.check_output(["gcloud.cmd" if os.name=="nt" else "gcloud",
                                    "auth","print-access-token"],text=True,timeout=45).strip()


def credentials(provider):
    if provider == "vertex":
        key = token(int(time.time()//900))
    else:
        key = os.getenv("DEEPSEEK_API_KEY","").strip()
    if not key or not key.isascii() or any(c.isspace() for c in key):
        raise RuntimeError("Missing or invalid credential: "+provider)
    return key


def send(provider, data, key):
    headers = {"Authorization":"Bearer "+key,"Content-Type":"application/json"}
    if provider == "vertex":
        host = "aiplatform.googleapis.com"
        path = f"/v1beta1/projects/{PROJECT}/locations/global/publishers/google/models/gemini-4-neon:generateContent"
        headers["x-goog-user-project"] = PROJECT
    else:
        host,path = "api.deepseek.com","/chat/completions"
    conn = http.client.HTTPSConnection(host,timeout=300)
    try:
        conn.request("POST",path,data,headers)
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError(f"HTTP {res.status}. Stopped without retry.")
        return json.loads(res.read())
    finally:
        conn.close()


def decode(provider,d):
    if provider=="vertex":
        u=d["usageMetadata"]
        item=d["candidates"][0]
        content="".join(p.get("text","") for p in item.get("content",{}).get("parts",[]) if not p.get("thought"))
        n=u["promptTokenCount"]
        out=u["totalTokenCount"]-n
        reason=u.get("thoughtsTokenCount",0)
        stop=item["finishReason"]
        model=d["modelVersion"]
        valid=model.startswith("gemini-4-neon") and not d.get("continuationToken")
    else:
        u=d["usage"]
        item=d["choices"][0]
        content=item["message"].get("content") or ""
        n,out=u["prompt_tokens"],u["completion_tokens"]
        reason=(u.get("completion_tokens_details") or {}).get("reasoning_tokens")
        stop=item["finish_reason"]
        model=d["model"]
        valid=model.lower().startswith(("deepseek-flash","deepseek-v4.1-flash"))
    if not valid or type(n)!=int or type(out)!=int or n<=0 or out<0 or out>MAX_OUT:
        raise RuntimeError("Unexpected model, continuation or usage. Review ledger.")
    if stop not in ("STOP","stop","length","MAX_TOKENS"):
        raise RuntimeError("Unexpected finish reason: "+stop)
    return dict(raw=content, actual_model=model, finish_reason=stop,
                truncated=stop in ("length","MAX_TOKENS"),prompt_tokens=n,sent_input_tokens=n,
                completion_tokens=out,reasoning_tokens=reason)


class Ledger:
    def __init__(self,path,provider,limit):
        if not 0 < limit <= LIMITS[provider]*UNIT:
            raise ValueError("Invalid budget")
        self.provider,self.limit=provider,limit
        self.db=sqlite3.connect(path,timeout=2)
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS calls(slot TEXT PRIMARY KEY, digest TEXT, charge INTEGER, response TEXT, elapsed REAL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS settings(id INTEGER PRIMARY KEY, provider TEXT, cap INTEGER)")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO settings VALUES(1,?,?)",(provider,limit))
        if self.db.execute("SELECT provider,cap FROM settings").fetchall()!=[(provider,limit)]:
            self.db.close()
            raise RuntimeError("Provider or budget changed")

    def spent(self):
        return self.db.execute("SELECT coalesce(sum(charge),0) FROM calls").fetchone()[0]

    def request(self,slot,body):
        data=encode(body)
        digest=hashlib.sha256(data).hexdigest()
        a,b=RATES[self.provider]
        reserve=(len(data)+2048)*a+MAX_OUT*b
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self.db.execute("SELECT 1 FROM calls WHERE response IS NULL").fetchone():
                raise RuntimeError("Unresolved request. No automatic resend, including on resume.")
            if self.spent()>self.limit:
                raise RuntimeError("Budget exceeded")
            prior=self.db.execute("SELECT digest,response,elapsed FROM calls WHERE slot=?",(slot,)).fetchone()
            if prior:
                if digest!=prior[0]:
                    raise RuntimeError("Request drift")
                return dict(decode(self.provider,json.loads(prior[1])),elapsed_sec=prior[2])
            if self.spent()+reserve>self.limit:
                raise RuntimeError("Pre-call budget stop")
            key=credentials(self.provider)
            self.db.execute("INSERT INTO calls VALUES(?,?,?,NULL,NULL)",(slot,digest,reserve))
        start=time.monotonic()
        result=send(self.provider,data,key)
        elapsed=round(time.monotonic()-start,4)
        # Persist before interpreting responses, including unexpected model replies.
        with self.db:
            self.db.execute("UPDATE calls SET response=?,elapsed=? WHERE slot=?",(encode(result),elapsed,slot))
        row=decode(self.provider,result)
        charge=row["prompt_tokens"]*a+row["completion_tokens"]*b
        with self.db:
            self.db.execute("UPDATE calls SET charge=? WHERE slot=?",(charge,slot))
        if charge>reserve:
            raise RuntimeError("Reservation exceeded")
        return dict(row,elapsed_sec=elapsed)

