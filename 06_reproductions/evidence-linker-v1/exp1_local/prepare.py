"""Local-only Exp 1 environment. No server startup, benchmark reads or network."""
import argparse
from pathlib import Path
import hashlib
import struct
import json
import sys
import importlib.util

HERE=Path(__file__).resolve().parent
LOCAL=Path.home()/"Desktop/data_auto/.local"
BIN=LOCAL/"llama.cpp-b13019"
MODELS=LOCAL/"models"
SERVER={
    "llama-server.exe":"ab1369b51a8ea64e166e2b4b7e96ec77fa77274f7a6bf84aec50a12cd9f06e5d",
    "llama-server-impl.dll":"61c2607d2b750098be817b6a8999ce2ab2f996546eeb67e9dbd4a53de57e9b44",
}
CTX=32768
def digest(f):
    with f.open("rb") as h:
        return hashlib.file_digest(h,"sha256").hexdigest()

def metadata(path):
    with path.open("rb") as fh:
        def number(fmt="Q"):
            return struct.unpack("<"+fmt,fh.read(struct.calcsize("<"+fmt)))[0]
        def string():
            n=number()
            if n>16_000_000:
                raise ValueError("Unreasonable GGUF string size")
            return fh.read(n).decode("utf8",errors="replace")
        def value(kind):
            if kind==8:
                return string()
            if kind==9:
                sub,n=number("I"),number()
                if n>10_000_000 or sub==9:
                    raise ValueError("Unexpected GGUF array")
                if sub==8:
                    for _ in range(n):
                        fh.seek(number(),1)
                else:
                    fh.seek(n*struct.calcsize("<"+"BbhhIif?xxQqd"[sub]),1)
                return None
            return number("BbHhIif?xxQqd"[kind])
        if fh.read(4)!=b"GGUF" or number("I")!=3:
            raise ValueError("Expected GGUF v3")
        tensors,count=number(),number()
        out={}
        for _ in range(count):
            key=string()
            out[key]=value(number("I"))
        architecture=out["general.architecture"]
        template=out.get("tokenizer.chat_template") or ""
        return dict(name=out.get("general.name"),architecture=architecture,tensors=tensors,
                    context=out[architecture+".context_length"],template_sha256=hashlib.sha256(template.encode()).hexdigest(),
                    thinking_toggle="enable_thinking" in template,effort_in_template="reasoning_effort" in template,
                    template_chars=len(template))

def provision():
    pins=json.loads((HERE.parent.parent/"model-comparison-v1/models.json").read_bytes())
    for file,expected in SERVER.items():
        if digest(BIN/file)!=expected:
            raise ValueError("Server mismatch: "+file)
    for name in ["llama","ggml","ggml-base","ggml-cuda"]:
        if not (BIN/(name+".dll")).is_file():
            raise FileNotFoundError(name)
    for pkg in ("torch","transformers","yaml","numpy","huggingface_hub"):
        if not importlib.util.find_spec(pkg):
            raise ImportError(pkg)
    models={}
    for alias in ("minicpm5","qwen27b","qwen8b"):
        if alias=="qwen8b":
            item=dict(path="Qwen3-8B-Q4_K_M.gguf",size=5027783488,
                      sha256="d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785")
            source="https://huggingface.co/Qwen/Qwen3-8B-GGUF"
        else:
            item=pins[alias]["files"][0]
            source="model-comparison-v1/models.json#"+alias
        root=MODELS/"model-comparison-v1/minicpm5" if alias=="minicpm5" else MODELS
        path=root/item["path"]
        if path.stat().st_size!=item["size"] or digest(path)!=item["sha256"]:
            raise ValueError("File mismatch: "+alias)
        info=metadata(path)
        if info["context"]<CTX or not info["template_chars"]:
            raise ValueError((alias,info))
        if alias=="qwen27b":
            sys.path.insert(0,str(HERE.parent/"exp_plan_v8"))
            import inference
            base,opts=inference.profile("low",4096)
            flags=base["recommended_server_args"]
        else:
            flags=["--n-gpu-layers","99","--flash-attn","on","-ctk","q8_0","-ctv","q8_0",
                   "--reasoning","on","--reasoning-budget","-1","--no-context-shift","--reasoning-format","deepseek"]
            opts=dict(model=alias,temperature=0,seed=42,max_tokens=4096,stream=False)
            if info["thinking_toggle"]:
                opts["chat_template_kwargs"]={"enable_thinking":True}
        models[alias]=dict(path=str(path),size=item["size"],sha256=item["sha256"],source=source,
             metadata=info,reasoning="low" if alias=="qwen27b" else "on",
             server_args=["--model",str(path),"--alias",alias,"--host","127.0.0.1","--parallel","1",
                          "--ctx-size",str(CTX),*flags],request_options=opts)
        print(alias,info,flush=True)
    return dict(models=models,server=str(BIN/"llama-server.exe"),server_sha256=SERVER,
                executable=sys.executable,context=CTX,max_tokens=4096,allow_sd_derivation=False,
                server_started=False,live_validated=False,auto_execute=False,split=None)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init",action="store_true")
    args=parser.parse_args()
    cfg=provision()
    dest=HERE/"local_profiles.json"
    if args.init and not dest.exists():
        with dest.open("x",encoding="utf8") as stream:
            json.dump(cfg,stream,indent=2,ensure_ascii=False)
    if cfg!=json.loads(dest.read_bytes()):
        raise ValueError("Profile drift")
    print("Verified offline local profiles. No server launched.")
