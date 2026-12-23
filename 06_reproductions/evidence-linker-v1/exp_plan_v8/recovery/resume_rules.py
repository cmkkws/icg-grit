"""Restore interrupted rule calls, counting historical requests separately."""
import json, os, sys, traceback
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from resume import SEQ,SEARCH,OUT,s,net,run,cfg,read,require,claim_gpu,filehash,preflight,sha,compact
from format_trial import QUEUE as TRIAL, KEY

SOURCE=OUT/"live_20261219T225800_f5f0d580a9"
DIGEST="26636ebd85945e7dd003aaefa55b24e06e0996cdc834be6efbb7d3367b0300c2"
QUEUE=OUT/("resume5_format_"+SEQ)

def verified():
    trial=read(TRIAL/"comparison.json")
    require(trial["ranking"]==["L2-L3","Coord-Row"] and
            trial["coord_hash"]==filehash(OUT/trial["runs"][1]/KEY/"predictions.jsonl") and
            trial["baseline_hash"]==filehash(OUT/trial["runs"][0]/"4_low"/"predictions.jsonl"),"Format trial changed")
    job=preflight(SEQ,SEARCH)
    old=read(SOURCE/"config.json")
    require(old["job"]==job and old["modules"]==run.module_hashes() and
            old["stage5_modules"]==s.handoff.code_hashes() and not old["dry_run"] and
            old["request_options"]==net.profile("low",4096)[1],"Incompatible source config")
    require(filehash(SOURCE/"checkpoint.jsonl")==DIGEST,"Changed checkpoint")
    rows=list(map(json.loads,(SOURCE/"checkpoint.jsonl").read_bytes().splitlines()))
    cases=s.load_dev()["yun"]
    require([r["question_id"] for r in rows]==list(cases)[:28] and
            all(r["benchmark"]=="yun" and r["status"]=="ok" and r["thinking"]=="low" and
                r["model"]==cfg.MODEL and r["input_budget"]==8192 and not r["dry_run"] for r in rows),
            "Unexpected checkpoint")
    return job,old,{r["question_id"]:r for r in rows}

def resume(job,old,cache):
    original=run.question
    def question(spec,q,case,inp,client,previous):
        require(s.asdict(spec)==old["plan"][1] and client.opts==old["request_options"],"Plan mismatch")
        if q not in cache:
            return original(spec,q,case,inp,client,previous)
        saved=cache[q]
        pending=iter(saved["calls"])
        offline=net.Client(None,client.opts,client.count,client.ctx)
        def replay(req,*,empty=False,budget=None):
            call=next(pending,None)
            require(call and call["sent"] and call["status"]=="ok" and
                    offline.call(req)["request_sha256"]==call["request_sha256"],"Changed request "+q)
            return deepcopy(call)
        with patch.object(client,"call",replay):
            row,ev=original(spec,q,case,inp,client,previous)
        require(next(pending,None) is None and all(json.loads(compact(row[k]))==saved[k] for k in
                ("context_sha256","source_xml_sha256","chunk_ids","ranking_sha256","parsed","prompt_sha256","calls")),
                "Replay mismatch "+q+" "+str([k for k in row if k in saved and json.loads(compact(row[k]))!=saved[k]]))
        row["restored_from"]=SOURCE.name
        return row,ev
    with patch.object(run,"question",question):
        root=s.experiment(False,job,QUEUE,select_low_ranker=True)
    total=read(root/"summary.json")["actual_requests"]
    past=sum(len(r["calls"]) for r in cache.values())
    run.save(QUEUE/"accounting.json",dict(output=root.name,restored=len(cache),historical_requests=past,
           fresh_requests=total-past,combined_requests=total,checkpoint=DIGEST))

def main():
    cfg.EFFORTS=("off","low","medium")
    require(sys.argv[1:] in (["--check"],["--execute"]),"Select mode")
    job,old,cache=verified()
    if sys.argv[1]=="--check":
        print(len(cache),"validated")
        return
    with claim_gpu():
        QUEUE.mkdir()
        with (QUEUE/"process.log").open("x",encoding="utf8",buffering=1) as log:
            sys.stdout=sys.stderr=log
            try:
                run.save(QUEUE/"job.json",dict(job,worker=os.getpid(),checkpoint=DIGEST,source=SOURCE.name,
                         script=filehash(Path(__file__)),format_trial=filehash(TRIAL/"comparison.json")))
                resume(job,old,cache)
            except BaseException as exc:
                traceback.print_exc()
                s.status(QUEUE,"failed",error=str(exc))
                raise

if __name__=="__main__":
    main()
