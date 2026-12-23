"""One-shot recovery of interrupted 4_xhigh. Original results remain immutable."""
import sys, os, json, traceback, argparse
from pathlib import Path
from dataclasses import asdict
from copy import deepcopy
from types import SimpleNamespace
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"stage5"))
import start as s
from handoff import read, require, claim_gpu, preflight
from sources import OUT, compact, sha
import run, sequence, metrics, lineage, inference as net, exp_config as cfg

SEQ="sequence_live_eecd116b9f20"
SEARCH="live_20261219T103130_3fe83161fa"
OLD=OUT/"live_20261219T161606_d7dff8ac37"
QUEUE=OUT/("recover4_"+SEQ)
X="4_xhigh"

def status(state,**info):
    s.status(QUEUE,state,**info)

def filehash(p):
    return sha(p.read_bytes())

def check_rows(path,spec,dev,papers):
    raw=path.read_bytes()
    ids=[(b,q) for b in dev for q in dev[b]]
    rows=[json.loads(line) for line in raw.splitlines()]
    expect=71 if spec.name=="xhigh" else 120
    require(len(rows)==expect and [(r["benchmark"],r["question_id"]) for r in rows]==ids[:expect],"Checkpoint cohort mismatch")
    for row in rows:
        call,=row["calls"]
        case=dev[row["benchmark"]][row["question_id"]]
        require(row["source_xml_sha256"]==papers[case["pmcid"]].xml_sha256 and
                row["model"]==cfg.MODEL and not row["dry_run"] and row["thinking"]==spec.effort and
                row["input_budget"]==spec.budget and row["status"]==call["status"] and call["sent"]
                and row["context_sha256"]==call["context_sha256"] and call["reason"]=="first"
                and row["status"] in ("ok","truncated"),"Invalid checkpoint record")
        if call["truncated"]:
            require(call["finish_reason"]=="length" and call["completion_tokens"]==4096,"Unexpected cutoff")
    return rows,sha(raw)

def summary(groups):
    out={}
    for b,rows in groups.items():
        head=None
        if b=="icg":
            n=sum(r["numeric_correct"] for r in rows.values())
            e=sum(bool(r["caer_error"]) for r in rows.values())
            head=dict(caer=metrics.v7._rate(e,n),caer_count=f"{e}/{n}",caer_eligible_n=n)
        out[b]=metrics.summary(rows,b,False,head)
    return out

class Recovery(sequence.Sequence):
    def __init__(self,job):
        self.job=job
        self.full=job["parent"]
        self.path=OUT/SEQ
        self.dry=False
        self.cross=self.resume_r0=None
        self.history={}
        self.hashes={}
        self.dev=s.load_dev()
        self.count=net.Counter()
        self.versions,self.papers=s.versions_and_papers(self.dev,self.count)
        self.original=read(OLD/"config.json")
        self.saved={}
        self.hashes_old={}
        self.modules=run.module_hashes()

    def stage(self,label,experiment,parent,part="search"):
        if label not in ("search","budget"):
            status(label)
            result=super().stage(label,experiment,parent,part)
            status(label+"_complete",run=result[0])
            return result
        rec=read(self.path/(label+".json"))
        rid=rec["run"]
        specs={sequence.key(x):x for x in cfg.plan("3",False,part)[0]}
        meta,_,proof=lineage.read_parent(rid,self.versions,self.dev,dry=False,expected=specs,limits=(32768,4096))
        root=OUT/rid
        scores=read(root/"summary.json")["conditions"]
        require(not rec["dry_run"] and meta["sequence"]==SEQ and meta["modules"]==self.modules
                and meta["lineage"][0]["id"]==parent and proof["files"]==rec["sources"]
                and scores.keys()==specs.keys() and rec["ranking"]==sorted(scores,key=lambda k:sequence.priority(scores[k]))
                and all(v==read(root/k/"summary.json") for k,v in scores.items()),"Source mismatch: "+label)
        self.hashes[label]=proof["files"]
        self.history[label]=root,specs,filehash(root/"summary.json")
        return rid,[specs[k] for k in rec["ranking"]]

    def verify(self):
        search,rank=self.stage("search","3",self.full)
        cfg.R_STAR=rank[0].ranker
        budget,sizes=self.stage("budget","3",search,"budget")
        cfg.BUDGET_STAR=sizes[0].budget
        args,runs,settings=run.arguments(["--experiment","4","--execute","--parent-run",budget,
                                        "--ctx-size","32768","--max-tokens","4096"])
        ancestry,_=lineage.validate(args,runs,self.versions,self.dev)
        meta=self.original
        require(search==SEARCH and settings==meta["effective"] and meta["sequence"]==SEQ
                and meta["modules"]==self.modules and meta["data"]==self.versions and not meta["dry_run"]
                and meta["lineage"]==ancestry["lineage"] and meta["allow_sd_derivation"] is False
                and [asdict(x) for x in runs]==meta["plan"],"Wrong original run")
        for spec in runs:
            k=sequence.key(spec)
            folder=OLD/k
            c=read(folder/"config.json")
            server,opts=net.profile(spec.effort,4096)
            require(c["condition"]==asdict(spec) and c["request_options"]==opts and c["server"]==server
                    and c["modules"]==self.modules and c["data"]==self.versions and c["sequence"]==SEQ,
                    "Settings mismatch: "+k)
            file=folder/("checkpoint.jsonl" if k==X else "predictions.jsonl")
            rows,digest=check_rows(file,spec,self.dev,self.papers)
            self.saved[k]=rows
            self.hashes_old[k]=digest
            if k!=X:
                summary({b:{r["question_id"]:r for r in rows if r["benchmark"]==b} for b in self.dev})
            print(k,len(rows),Counter(r["status"] for r in rows),flush=True)
        require(sum(r["status"]=="truncated" for r in self.saved[X])==17,"Unexpected retry cohort")
        cfg.R_STAR=cfg.BUDGET_STAR=None

    def prepare(self,args,runs,versions,dev,ancestry,modules):
        cached,compared=None,None
        runs,cached,compared=super().prepare(args,runs,versions,dev,ancestry,modules)
        if self.cross:
            return runs,cached,compared
        require(versions==self.versions and modules==self.modules and "4_low" in cached,"Recovery settings changed")
        ancestry["recovery"]=dict(source=OLD.name,hashes=self.hashes_old,queue=QUEUE.name,
            script_sha256=filehash(Path(__file__)),primary_max_tokens=4096,auxiliary_max_tokens=8192)
        for spec in runs:
            k=sequence.key(spec)
            if k in cached:
                continue
            if k==X:
                rows=self.complete_xhigh(args,spec)
                origin=dict(id=QUEUE.name,condition="primary4096",sha256=filehash(QUEUE/"primary4096"/"predictions.jsonl"))
            else:
                rows=self.saved[k]
                origin=dict(id=OLD.name,condition=k,sha256=self.hashes_old[k])
            groups={b:{r["question_id"]:r for r in rows if r["benchmark"]==b} for b in dev}
            require(all(groups[b].keys()==dev[b].keys() for b in dev),"Incomplete recovery")
            cached[k]=origin,groups,summary(groups)
            ancestry["reuse"][k]=origin
        return runs,cached,compared

    def complete_xhigh(self,args,spec):
        dev=self.dev
        cases={**dev["yun"],**dev["icg"]}
        inp=s.Inputs(cases,self.papers,False,self.count)
        status("ranking",completed=71)
        inp.prepare(spec)
        saved=self.saved[X]
        primary=QUEUE/"primary4096"
        retry=QUEUE/"retry8192"
        config=read(OLD/X/"config.json")
        for folder,limit in ((primary,4096),(retry,8192)):
            folder.mkdir()
            run.save(folder/"config.json",dict(config,max_tokens=limit,request_options=net.profile("xhigh",limit)[1],
                source_checkpoint=self.hashes_old[X],selective_retry=limit==8192,source_run=OLD.name))
        evidence={}
        offline=net.Client(None,config["request_options"],self.count,args.ctx_size)
        for row in saved:
            q=row["question_id"]
            ev=inp.get(spec,q,row["packing_reserve"])
            ev.pieces=[p for p in ev.pieces if p.key in row["chunk_ids"]]
            ev.cells={k:v for k,v in ev.cells.items() if k in row["chunk_ids"]}
            request=net.build(spec,cases[q],ev.text)
            require(ev.ids==row["chunk_ids"] and sha(ev.text)==row["context_sha256"]
                    and offline.call(request)["request_sha256"]==row["calls"][0]["request_sha256"],
                    "Original request mismatch "+q)
            evidence[q]=ev
        status("verified",completed=len(saved),remaining=120-len(saved))
        rows=deepcopy(saved)
        for row in rows:
            row["calls"][0]["reused"]=True
            row["reused_first_pass"]=True
            row["cost"]=metrics.cost(row["calls"])
            s.append(primary/"checkpoint.jsonl",row)
        def validate(row):
            if row["status"] not in ("ok","truncated"):
                raise RuntimeError(str((row["question_id"],row["status"],row["calls"][0].get("error"))))
        with net.session(args,spec,primary,self.count) as client:
            extended=net.Client(client.url,net.profile("xhigh",8192)[1],self.count,args.ctx_size)
            run.save(retry/"runtime.json",dict(read(primary/"runtime.json"),options=extended.opts,shared_server=True))
            for q in list(cases)[len(rows):]:
                row,ev=run.question(spec,q,cases[q],inp,client,None)
                row["benchmark"]="icg" if q in dev["icg"] else "yun"
                s.append(primary/"checkpoint.jsonl",row)
                validate(row)
                rows.append(row)
                evidence[q]=ev
                status("xhigh4096",completed=len(rows),truncated=sum(r["status"]=="truncated" for r in rows))
            need=[r for r in rows if r["status"]=="truncated"]
            attempts=[]
            status("retry8192",completed=0,total=len(need))
            for old in need:
                q=old["question_id"]
                ev=evidence[q]
                require(sha(ev.text)==old["context_sha256"] and
                        offline.call(net.build(spec,cases[q],ev.text))["request_sha256"]==old["calls"][0]["request_sha256"],
                        "Retry input changed "+q)
                fixed=SimpleNamespace(papers=inp.papers,order=inp.order,reference_tables=inp.reference_tables,
                                      get=lambda *a:deepcopy(ev))
                row,_=run.question(spec,q,cases[q],fixed,extended,None)
                row.update(benchmark=old["benchmark"],retry_of=old["calls"][0]["request_sha256"],
                           packing_reserve=old["packing_reserve"],output_limit=8192)
                require(row["prompt_sha256"]==old["prompt_sha256"] and row["context_sha256"]==old["context_sha256"],
                        "Retry prompt mismatch "+q)
                s.append(retry/"checkpoint.jsonl",row)
                validate(row)
                attempts.append(row)
                status("retry8192",completed=len(attempts),total=len(need),
                       still_truncated=sum(r["status"]=="truncated" for r in attempts))
        def grade(data,folder):
            groups={b:{r["question_id"]:r for r in data if r["benchmark"]==b} for b in dev}
            metrics.score_yun(dev["yun"],groups["yun"],folder)
            results=[metrics.score_icg(dev["icg"][q],row,evidence[q],spec.fmt) for q,row in groups["icg"].items()]
            head=metrics.v7.aggregate_icg_v7(results)["headline"]
            reports=summary(groups)
            require(reports["icg"]["scores"]["caer"]==head["caer"],"CAER mismatch")
            return groups,reports
        first,report=grade(rows,primary)
        run.lines(primary/"predictions.jsonl",rows)
        run.save(primary/"summary.json",report)
        replacements={r["question_id"]:r for r in attempts}
        combined=[replacements.get(r["question_id"],deepcopy(r)) for r in rows]
        for row in combined:
            if row["question_id"] not in replacements:
                row["calls"][0]["reused"]=True
                row["cost"]=metrics.cost(row["calls"])
                row["reused_first_pass"]=True
        second,extra=grade(combined,retry)
        run.lines(retry/"predictions.jsonl",attempts)
        run.lines(retry/"selective_combined.jsonl",combined)
        run.save(retry/"summary.json",dict(policy="4096 then retry truncated responses only at 8192",
            n_retried=len(attempts),statuses=dict(Counter(r["status"] for r in attempts)),
            combined=extra,paired={b:metrics.pair(second[b],first[b],b) for b in dev}))
        return rows

def main():
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--execute",action="store_true")
    args=ap.parse_args()
    job=preflight(SEQ,SEARCH)
    require(not any((OUT/SEQ/(x+".json")).exists() for x in ("effort","cross","summary")),"Already advanced")
    recovery=Recovery(job)
    recovery.verify()
    require(preflight(SEQ,SEARCH)==job,"Source changed")
    if args.check:
        print("Offline validation complete")
        return
    with claim_gpu():
        QUEUE.mkdir(exist_ok=False)
        with (QUEUE/"process.log").open("x",encoding="utf-8",buffering=1) as log:
            sys.stdout=sys.stderr=log
            try:
                run.save(QUEUE/"job.json",dict(job,worker=os.getpid(),source=OLD.name,hashes=recovery.hashes_old))
                recovery.execute()
                cfg.R_STAR=cfg.BUDGET_STAR=None
                status("stage5_verifying")
                s.experiment(False,job,QUEUE)
            except BaseException as exc:
                traceback.print_exc()
                status("failed",error=str(exc))
                raise SystemExit(1)

if __name__=="__main__":
    main()
