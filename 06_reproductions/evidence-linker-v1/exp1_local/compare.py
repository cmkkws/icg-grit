"""Run local A/B on Yun Dev-66 and ICG Dev-54 only."""
import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import uuid

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"exp_plan_v8"))
import sources as s
import inference as net
import retrieval
import metrics
import run
from sources import sha,compact,cfg,yun

PROFILES=json.loads((HERE/"local_profiles.json").read_bytes())

PLANS={"A":cfg.Run(2,"L0","L0"),"B":cfg.Run(5,"bundle","L2-L3","R3",8192,"low",True)}
MODELS=["minicpm5","qwen8b","qwen27b"]

def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def check(path,digest):
    with Path(path).open("rb") as f:
        require(hashlib.file_digest(f,"sha256").hexdigest()==digest,str(path))

class Options(dict):
    # Existing Client checks this field when counting reasoning tokens.
    def __missing__(self,key):
        if key=="reasoning_effort":
            return None
        raise KeyError(key)

class Client(net.Client):
    def measure(self,messages):
        if not self.url or "reasoning_effort" in self.opts:
            return super().measure(messages)
        prompt=net.local._http_json(self.url+"/apply-template",payload={
            "messages":messages,"chat_template_kwargs":self.opts["chat_template_kwargs"],
            "add_generation_prompt":True})["prompt"]
        return self.tokens(prompt)

@contextmanager
def session(key,folder,counter,dry):
    spec=PROFILES["models"][key]
    opts=Options(spec["request_options"])
    ctx=PROFILES["context"]
    if dry:
        yield Client(None,opts,counter,ctx)
        return
    flags=spec["server_args"]
    base=dict(files=[dict(local_relpath=spec["path"])],
              recommended_server_args=flags[flags.index("--n-gpu-layers"):])
    if "-lv" not in base["recommended_server_args"]:
        base["recommended_server_args"].extend(["-lv","4"])
    require(net.local.resolve_gguf(key,base)==Path(spec["path"]),"Incorrect GGUF")
    server=net.local.ServerSession(key,base,net.local.find_free_port(),folder/"server.log",ctx_size=ctx)
    try:
        server.__enter__()
        props=net.local._http_json(server.base_url+"/props")
        log=server.log_path.read_text(encoding="utf8",errors="replace")
        loaded=re.search(r"offloaded (\d+)/(\d+) layers to GPU",log)
        require(loaded and int(loaded[1]) and loaded[1]==loaded[2],"Check GPU placement")
        require(props["default_generation_settings"]["n_ctx"]==ctx,"Context changed")
        run.save(folder/"runtime.json",dict(command=server.proc.args,offload=loaded[0],request=opts))
        yield Client(server.base_url,opts,counter,ctx)
    finally:
        server.__exit__(None,None,None)

def prior_rows(meta, dev):
    parent=s.ROOT/"05_outputs"/"exp1_local_dev"/"live_20261220T103438_79c2112182"
    old=json.loads((parent/"config.json").read_bytes())
    expected=dict(meta,script_sha256="65c07391b0bd087ae83aede7bdb39da3cb8fe8006da379dda0be3f46c8f9dd1c",dry_run=False)
    if meta["dry_run"]:
        expected["retrieval_versions"]=old["retrieval_versions"]
    require(old==json.loads(compact(expected)),"Prior run settings or inputs changed")
    digests={"A":"7c7e61f5aba6397d71540983dbb9309307dd4488df19374d17a0e69221035eee",
             "B":"8bb837aa2b55488224cb7fc77b7345a551e2751a77888d167ee0dc8a34cdad28"}
    cache={}
    roster=[(b,q) for b,cases in dev.items() for q in cases]
    for label,digest in digests.items():
        raw=(parent/"minicpm5"/label/"checkpoint.jsonl").read_bytes()
        require(sha(raw)==digest,"Checkpoint changed")
        records=list(map(json.loads,raw.splitlines()))
        require([(r["benchmark"],r["question_id"]) for r in records]==roster[:120 if label=="A" else 12],"Unpaired checkpoint")
        for r in records:
            require(not r["dry_run"] and r["model"]==Path(PROFILES["models"]["minicpm5"]["path"]).stem
                    and r["source_xml_sha256"]==meta["xml"][r["pmcid"]],"Invalid prior row")
            cache["minicpm5",label,r["question_id"]]=r
    meta["continuation"]=dict(parent=parent.name,sha256=digests,reused=len(cache))
    return cache

def resume_run(meta, dev, name):
    require(re.fullmatch(r"live_\d{8}T\d{6}_[a-f0-9]{10}",name),"Invalid Dev run")
    base=s.ROOT/"05_outputs"/"exp1_local_dev"
    parent=base/name
    require(parent.resolve().parent==base.resolve(),"Invalid parent")
    old=json.loads((parent/"config.json").read_bytes())
    old.pop("continuation",None)
    fixed="live_20261220T121859_c8eb1cf263"
    expected=dict(meta,dry_run=False)
    if name==fixed:
        expected["script_sha256"]="797035b851a21f7c85fe72d4e3ec58ef86f876169a91478002d83807bc6ab80d"
    if meta["dry_run"]:
        expected["retrieval_versions"]=old["retrieval_versions"]
    require(old==json.loads(compact(expected)),"Prior settings or inputs changed")
    digests={}
    saved={}
    roster=[(k,l,b,q) for k in MODELS for l in PLANS for b,cs in dev.items() for q in cs]
    for key in MODELS:
        spec=PROFILES["models"][key]
        for label in PLANS:
            file=parent/key/label/"checkpoint.jsonl"
            if not file.exists():
                continue
            raw=file.read_bytes()
            digests[key+"/"+label]=sha(raw)
            for line in raw.splitlines(keepends=True):
                if not line.endswith(b"\n"):
                    break
                r=json.loads(line)
                q=r["question_id"]
                require(roster[len(saved)]==(key,label,r["benchmark"],q),"Unexpected checkpoint order")
                require(not r["dry_run"] and r["model"]==Path(spec["path"]).stem and
                        r["thinking"]==spec["reasoning"] and r["pmcid"]==dev[r["benchmark"]][q]["pmcid"] and
                        r["source_xml_sha256"]==meta["xml"][r["pmcid"]],"Prior row mismatch")
                saved[key,label,q]=r
    if name==fixed:
        require(len(saved)==268 and digests=={
          "minicpm5/A":"4607668e9ed9a9d94e5f18b6b20d5d48244c5a851d54fc4cd6a098cdab09ae81",
          "minicpm5/B":"82f603d209a851002e42fee05cbd3dd5cd06fbe8bf986104775b82ea85bda2a8",
          "qwen8b/A":"acca726b246e296b8c6c303ff333cbd8908599c769efe3a6a3d3b831be672981"},"Checkpoint drift")
    require(0<len(saved)<len(roster),"No partial evaluation")
    meta["continuation"]=dict(parent=name,sha256=digests,reused=len(saved))
    print("Verified",len(saved),"Next",roster[len(saved)],flush=True)
    return saved

def main():
    p=argparse.ArgumentParser()
    m=p.add_mutually_exclusive_group(required=True)
    m.add_argument("--dry-run",action="store_true")
    m.add_argument("--execute",action="store_true")
    restart=p.add_mutually_exclusive_group()
    restart.add_argument("--resume-132",action="store_true")
    restart.add_argument("--resume-run")
    args=p.parse_args()
    dry=args.dry_run
    dev=s.load_dev()
    all_cases={**dev["yun"],**dev["icg"]}
    require(len(all_cases)==120,"Dev split mismatch")
    counter=net.Counter()
    papers={pmc:s.load_paper("yun" if "task" in c else "icg",c)
            for pmc,c in {c["pmcid"]:c for c in all_cases.values()}.items()}
    root=s.ROOT/"05_outputs"/"exp1_local_dev"/(("dry_" if dry else "live_")+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_")+uuid.uuid4().hex[:10])
    root.mkdir(parents=True)
    print(root,flush=True)
    require(net.local.SERVER_EXE==Path(PROFILES["server"]),"Server path drift")
    if not dry:
        for filename,digest in PROFILES["server_sha256"].items():
            check(net.local.SERVER_EXE.with_name(filename),digest)
        for key in MODELS:
            spec=PROFILES["models"][key]
            check(spec["path"],spec["sha256"])
    meta=dict(dry_run=dry,models=MODELS,profiles=PROFILES,allow_sd_derivation=False,
        splits={b:list(cases) for b,cases in dev.items()},modules=run.module_hashes(),
        script_sha256=sha(Path(__file__).read_bytes()),tokenizer=counter.version,
        data={p.name:sha(p.read_bytes()) for p in (s.icg.DEFAULT_DEV_JSON,yun.DEV_CASES,yun.YUN_JSONL)},
        xml={k:v.xml_sha256 for k,v in papers.items()},
        retrieval_versions=retrieval.model_versions("R3",dry),
        plans={k:asdict(v) for k,v in PLANS.items()},automatic_retry=False)
    cache=prior_rows(meta,dev) if args.resume_132 else {}
    if args.resume_run:
        cache=resume_run(meta,dev,args.resume_run)
    run.save(root/"config.json",meta)
    if dry:
        metrics.scorer_smoke(dev,root/"smoke")
    inp=retrieval.Inputs(all_cases,papers,dry,counter)
    inp.prepare(PLANS["B"])
    print("Retrieval prepared",flush=True)
    final={}
    for key in MODELS:
        model=root/key
        model.mkdir()
        spec=PROFILES["models"][key]
        baseline={}
        result={}
        done=all((key,label,q) in cache for label in PLANS for q in all_cases)
        with (nullcontext() if done and not dry else session(key,model,counter,dry)) as client:
            for label,plan in PLANS.items():
                folder=model/label
                folder.mkdir()
                inp.prepare(plan)
                run.save(folder/"config.json",dict(model=key,profile=spec,condition=asdict(plan),
                    thinking=spec["reasoning"],dry_run=dry,allow_sd_derivation=False))
                totals={}
                with (folder/"checkpoint.jsonl").open("x",encoding="utf8") as cp, (folder/"predictions.jsonl").open("x",encoding="utf8") as pred:
                    for bench,cases in dev.items():
                        data={}
                        grades=[]
                        for q,c in cases.items():
                            saved=cache.get((key,label,q))
                            if saved is not None and not dry:
                                row=saved
                                if label=="A":
                                    ev=inp.get(plan,q,0)
                                    require(sha(ev.text)==row["context_sha256"],"Prior context drift")
                                else:
                                    require(sha(compact(inp.order[q]))==row["ranking_sha256"],
                                            "Prior ranking drift")
                                    if bench=="icg":
                                        sys.path.insert(0,str(HERE.parent/"exp6_units"))
                                        from evidence import restore
                                        ev=restore(c,row,plan.fmt)
                                row["reused_from"]=meta["continuation"]["parent"]
                            else:
                                row,ev=run.question(plan,q,c,inp,client,None)
                                if saved is not None and label=="A":
                                    require(row["context_sha256"]==saved["context_sha256"],"Dry context drift")
                            row.update(benchmark=bench,model=Path(spec["path"]).stem,thinking=spec["reasoning"])
                            cp.write(compact(row)+"\n")
                            cp.flush()
                            if saved is None:
                                print(key,label,bench,q,row["status"],flush=True)
                            if any("HTTP Error" in str(call.get("error","")) or "urlopen error" in str(call.get("error","")) for call in row["calls"]):
                                raise RuntimeError("Server error, see checkpoint")
                            if bench=="icg" and not dry:
                                grades.append(metrics.score_icg(c,row,ev,plan.fmt))
                            data[q]=row
                        if bench=="yun" and not dry:
                            metrics.score_yun(cases,data,folder)
                        headline=metrics.v7.aggregate_icg_v7(grades)["headline"] if grades else None
                        totals[bench]=metrics.summary(data,bench,dry,headline)
                        if label=="A":
                            baseline[bench]=data
                        elif not dry:
                            totals[bench]["paired"]=metrics.pair(data,baseline[bench],bench)
                        for row in data.values():
                            pred.write(compact(row)+"\n")
                        pred.flush()
                run.save(folder/"summary.json",totals)
                result[label]=totals
        run.save(model/"summary.json",result)
        final[key]=result
    run.save(root/"summary.json",dict(completed=True,dry_run=dry,results=final))
    print("Complete",root,flush=True)

if __name__=="__main__":
    main()
