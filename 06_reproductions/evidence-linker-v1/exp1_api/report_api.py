"""External A/B evaluation. No API access without --execute or --resume."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import tempfile
import uuid
import transport as api

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"exp1_local"))
import yun_retest
from compare import PLANS, s, net, metrics, run, retrieval, require, compact, sha, check

BASE=s.ROOT/"05_outputs"/"exp1_api"
REV=s.ROOT/"outputs"/"icg-v7-revised-20261222"
HASHES={
    "dev_54":("dd5ac84d63c7c84e9afa8b1af796e31ed5f96e3780cb5d4404389a87412aaddb",
              "e7b45f0fff12c5a0d459b0478488c0615628cc3e5e3e09b0770e0ff4a74f2b76"),
    "locked_70":("0bade992323304e49ba93352395292b91f7ab45c9d570ececc43d9c92e8d78a7",
                 "e11260aae6a086bd34c2189fcde217e00b9c3d3dcc7856cb8eb0a345f7f3ff65")}
STAGES=("dev","yun-extra","locked")


def gold(split,authorized=False):
    locked=split=="locked_70"
    require(not locked or authorized,"Locked access denied")
    old=s.icg.DEFAULT_LOCKED_JSON if locked else s.icg.DEFAULT_DEV_JSON
    new=REV/("icg_"+split+".json")
    check(old,HASHES[split][0])
    check(new,HASHES[split][1])
    def load(path):
        data=s.icg.load_icg_split(path,allow_locked_70_oneshot=locked)
        rows=data["records"]
        cases={c["question_id"]:c for c in rows}
        require(len(cases)==len(rows)==(70 if locked else 54) and
                all(c["cohort"]==split for c in rows),"Unexpected ICG split")
        return cases
    inputs,answers=load(old),load(new)
    require(inputs.keys()==answers.keys() and all(c["xml_sha256"]==answers[q]["xml_sha256"]
            for q,c in inputs.items()),"ICG mapping mismatch")
    return inputs,answers


class Client(net.Client):
    def __init__(self,provider,count,ledger):
        super().__init__(None,dict(max_tokens=4096),count,32768)
        self.provider,self.ledger=provider,ledger
        self.url=provider if ledger else None

    def measure(self,messages):
        return self.count.prompt(compact(messages))

    def call(self,request,*,empty=False,budget=None):
        messages,schema,mode=request
        body=api.payload(self.provider,messages,schema,mode)
        # Reuse the offline overflow gate. Packing is in common Qwen token units.
        row=net.Client(None,self.opts,self.count,self.ctx).call(request,empty=empty,budget=budget)
        row["request_sha256"]=sha(api.encode(body))
        slot=compact([*self.scope,self.index])
        self.index+=1
        if row["status"]!="dry_run" or not self.ledger:
            return row
        row.update(self.ledger.request(slot,body),sent=True)
        row["status"]="truncated" if row["truncated"] else "invalid_structure"
        if not row["truncated"]:
            try:
                pred=json.loads(row["raw"]) if mode=="json" else net.parse_yaml(row["raw"],schema)
                if isinstance(pred,dict):
                    compact(pred)
                    row.update(parsed=pred,status="ok")
            except (ValueError,TypeError,KeyError,net.yaml.YAMLError):
                pass
        return row


def freeze(path,value):
    data=value if isinstance(value,bytes) else compact(value).encode()
    if path.exists():
        require(path.read_bytes()==data,"Frozen output changed: "+str(path))
    else:
        tmp=path.with_suffix("."+uuid.uuid4().hex+".tmp")
        tmp.write_bytes(data)
        tmp.rename(path)


def evaluate(stage,root,provider,count,ledger,authorized,pilot=False):
    dry=ledger is None
    if stage=="locked":
        require(not dry and authorized,"No Locked dry-run or implicit access")
        cases,answers=gold("locked_70",True)
        groups={"icg":cases}
    elif stage=="dev":
        cases,answers=gold("dev_54")
        groups={"yun":s.load_dev()["yun"],"icg":cases}
    else:
        groups={"yun":yun_retest.roster()[0]}
        answers={}
    root.mkdir(exist_ok=True)
    all_cases={q:c for group in groups.values() for q,c in group.items()}
    require(len(all_cases)==sum(map(len,groups.values())),"ID collision")
    papers={c["pmcid"]:yun_retest.paper(c) if "task" in c else s.load_paper("icg",c)
            for c in {c["pmcid"]:c for c in all_cases.values()}.values()}
    inputs=retrieval.Inputs(all_cases,papers,dry,count)
    inputs.prepare(PLANS["B"])
    freeze(root/"cohort.json",dict(roster={b:list(g) for b,g in groups.items()},
          cases=sha(compact(all_cases)),ranking=sha(compact(inputs.order)),
          xml={p:v.xml_sha256 for p,v in papers.items()}))
    client=Client(provider,count,ledger)
    baseline={}
    results={}
    for label,plan in PLANS.items():
        folder=root/label
        folder.mkdir(exist_ok=True)
        inputs.prepare(plan)
        results[label]={}
        combined=[]
        for bench,group in groups.items():
            data={}
            grades=[]
            for q,c in group.items():
                client.scope=(stage,label,bench,q)
                client.index=0
                row,ev=run.question(plan,q,c,inputs,client,None)
                row.update(model=api.MODELS[provider],benchmark=bench,provider=provider)
                if bench=="icg":
                    revised=answers[q]
                    row["revised_question"]=any(c[k]!=revised[k] for k in
                       ("question_text","required_statistics","timepoint","outcome","arm_1_name","arm_2_name"))
                    if not dry:
                        grades.append(metrics.score_icg(revised,row,ev,plan.fmt))
                data[q]=row
                if not dry:
                    print(stage,label,bench,len(data),row["status"],ledger.spent()/api.UNIT,flush=True)
                    if len(data)==1 and row["status"]!="ok":
                        raise RuntimeError("First response failed; inspect saved response before continuing")
                    if len(data)>=3 and all(x["status"]!="ok" for x in list(data.values())[-3:]):
                        raise RuntimeError("Three consecutive failures; review ledger")
                if pilot:
                    break
            if bench=="yun" and not dry and not pilot:
                with tempfile.TemporaryDirectory(dir=folder) as scratch:
                    metrics.score_yun(group,data,Path(scratch)/"score")
            if pilot:
                results[label][bench]=dict(status=row["status"],question=q,requests=len(row["calls"]),
                                           cost=row["cost"],cumulative_usd=ledger.spent()/api.UNIT)
                continue
            headline=metrics.v7.aggregate_icg_v7(grades)["headline"] if grades else None
            totals=metrics.summary(data,bench,dry,headline)
            if headline:
                totals["numeric_correct"]=sum(bool(x["numeric_correct"]) for x in data.values())
            if label=="A":
                baseline[bench]=data
            elif not dry:
                totals["paired"]=metrics.pair(data,baseline[bench],bench)
            results[label][bench]=totals
            combined.extend(data.values())
        if not pilot:
            freeze(folder/"config.json",dict(provider=provider,stage=stage,plan=asdict(plan),
                   model=api.MODELS[provider],dry_run=dry,config_sha256=sha((root.parent/"config.json").read_bytes())))
            freeze(folder/"predictions.jsonl",b"".join(api.encode(r)+b"\n" for r in combined))
            freeze(folder/"summary.json",results[label])
    freeze(root/("pilot.json" if pilot else "summary.json"),results)
    print(stage,"finished",root,flush=True)


def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    for opt in ("dry-run","execute","resume"):
        mode.add_argument("--"+opt,action="store_true")
    parser.add_argument("--provider",choices=tuple(api.MODELS))
    parser.add_argument("--stage",choices=STAGES)
    parser.add_argument("--allow-locked-70-oneshot",action="store_true")
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--cap-cents",type=int)
    args=parser.parse_args()
    dry=args.dry_run
    require(args.allow_locked_70_oneshot==(args.stage=="locked") and not (dry and args.stage=="locked"),
            "Locked requires explicit live stage and one-shot flag")
    require(not args.pilot or (not dry and args.stage=="dev"),"Pilot is Dev only")
    if not dry:
        require(args.provider and args.stage and args.cap_cents and
                0<args.cap_cents<=100*api.LIMITS[args.provider],"Set provider, stage and valid cap in cents")
    s.icg.assert_no_sd_derivation({"allow_sd_derivation":False})
    count=net.Counter()
    if dry:
        with tempfile.TemporaryDirectory() as folder:
            metrics.scorer_smoke(dict(yun=s.load_dev()["yun"],icg=gold("dev_54")[1]),Path(folder))
    BASE.mkdir(exist_ok=True)
    for provider in ([args.provider] if args.provider else api.MODELS):
        root=BASE/("dry_"+provider+"_"+uuid.uuid4().hex[:10] if dry else provider)
        if not dry:
            api.credentials(provider)
            if args.resume or args.stage!="dev":
                require((root/"config.json").is_file() and (root/"ledger.sqlite").is_file(),"Missing frozen state")
            elif root.exists():
                raise RuntimeError("Already initialized. Use --resume")
        root.mkdir(exist_ok=True)
        print(root,flush=True)
        import msvcrt
        with (root/"active.lock").open("a+b") as lock:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            meta=dict(dry_run=dry,model=api.MODELS[provider],project=api.PROJECT if provider=="vertex" else None,
                      effort="low",max_output=4096,allow_sd_derivation=False,cap_cents=args.cap_cents,
                      rates=api.RATES[provider],cohorts=HASHES,tokenizer=count.version,
                      plans={k:asdict(v) for k,v in PLANS.items()},modules=run.module_hashes(),
                      code={p.name:sha(p.read_bytes()) for p in [HERE/"transport.py",Path(__file__),
                         HERE.parent/"exp1_local/compare.py",Path(yun_retest.__file__)]},
                      retrieval=retrieval.model_versions("R3",dry))
            if args.resume or (not dry and args.stage!="dev"):
                require((root/"ledger.sqlite").stat().st_size>0,"Empty ledger")
            freeze(root/"config.json",meta)
            ledger=None if dry else api.Ledger(root/"ledger.sqlite",provider,args.cap_cents*100000)
            for stage in ([args.stage] if args.stage else STAGES[:2]):
                if not dry:
                    for prior in STAGES[:STAGES.index(stage)]:
                        require((root/prior/"summary.json").exists(),"Finish "+prior+" first")
                    require(not (root/stage/"summary.json").exists(),"Already complete")
                    require((root/stage).exists()==args.resume,"Use --resume only for an existing stage")
                    if args.resume:
                        require((root/stage/"cohort.json").exists() or ledger.spent()==0 or
                                not ledger.db.execute("SELECT 1 FROM calls WHERE slot LIKE ?",('["'+stage+'",%',)).fetchone(),
                                "Missing cohort checkpoint")
                    if stage=="locked":
                        require(not (root/"locked.started").exists() or args.resume,"Locked already opened")
                        freeze(root/"locked.started",meta)
                evaluate(stage,root/stage,provider,count,ledger,args.allow_locked_70_oneshot,args.pilot)
            if ledger:
                ledger.db.close()


if __name__=="__main__":
    main()
