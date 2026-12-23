"""One-off continuation: leave ICG XHIGH incomplete and unranked."""
import resume as old
from resume import (cfg, net, run, metrics, s, require, sha, filehash, read, OUT,
                    SEQ, SEARCH, OLD, X, deepcopy, SimpleNamespace, asdict)
import json, os, sys, traceback
from pathlib import Path
script_path = Path(__file__)

source = old.QUEUE/"primary4096"/"checkpoint.jsonl"
digest = "ffec069b35ae10554c72ddbf899c63e37469aaf37992f500648770e6505465fe"
queue = OUT/("yun_retry_"+SEQ)


class Continue(old.Recovery):
    def complete_xhigh(self,*args):
        raise RuntimeError("ICG XHIGH discontinued")

    def prepare(self,*a):
        runs, cache, comparison = super().prepare(*a)
        require(all(r.effort != "xhigh" for r in runs), "XHIGH excluded from ranking")
        a[4].setdefault("recovery",{}).update(excluded="ICG XHIGH stopped by user", partial_sha256=digest,
                                continuation=filehash(script_path))
        return runs,cache,comparison

    def yun_retry(self):
        cases = self.dev["yun"]
        rows = deepcopy(self.saved[X][:66])
        need = [r for r in rows if r["status"]=="truncated"]
        require(len(need)==12 and [r["question_id"] for r in rows]==list(cases),"Yun cohort")
        spec = cfg.Run(**read(OLD/X/"config.json")["condition"])
        cfg.R_STAR,cfg.BUDGET_STAR=spec.ranker,spec.budget
        args = run.arguments(["--execute","--experiment","4","--parent-run",read(self.path/"budget.json")["run"],
                              "--ctx-size","32768","--max-tokens","8192"])[0]
        cfg.R_STAR=cfg.BUDGET_STAR=None
        folder = queue/"yun8192"
        folder.mkdir()
        run.save(folder/"config.json",dict(condition=asdict(spec),benchmark="yun",max_tokens=8192,
                 request_options=net.profile("xhigh",8192)[1],source=self.hashes_old[X],selective_retry=True))
        primary = queue/"yun4096"
        primary.mkdir()
        metrics.score_yun(cases,{r["question_id"]:r for r in rows},primary)
        run.lines(primary/"predictions.jsonl",rows)
        run.save(primary/"summary.json",metrics.summary({r["question_id"]:r for r in rows},"yun",False))
        old.status("yun_ranking")
        inp = s.Inputs(cases,{c["pmcid"]:self.papers[c["pmcid"]] for c in cases.values()},False,self.count)
        inp.prepare(spec)
        check = net.Client(None,net.profile("xhigh",4096)[1],self.count,args.ctx_size)
        evidence={}
        for r in need:
            q=r["question_id"]
            ev=inp.get(spec,q,r["packing_reserve"])
            ev.pieces=[p for p in ev.pieces if p.key in r["chunk_ids"]]
            ev.cells={k:v for k,v in ev.cells.items() if k in r["chunk_ids"]}
            require(ev.ids==r["chunk_ids"] and sha(ev.text)==r["context_sha256"] and
                    check.call(net.build(spec,cases[q],ev.text))["request_sha256"]==r["calls"][0]["request_sha256"],q)
            evidence[q]=ev
        attempts={}
        with net.session(args,spec,folder,self.count) as client:
            for r in need:
                q=r["question_id"]
                ev=evidence[q]
                fixed=SimpleNamespace(papers=inp.papers,order=inp.order,reference_tables=inp.reference_tables,
                                      get=lambda *a:deepcopy(ev))
                row,_=run.question(spec,q,cases[q],fixed,client,None)
                row.update(benchmark="yun",retry_of=r["calls"][0]["request_sha256"],
                           packing_reserve=r["packing_reserve"],output_limit=8192)
                s.append(folder/"checkpoint.jsonl",row)
                require(row["status"] in ("ok","truncated") and row["prompt_sha256"]==r["prompt_sha256"]
                        and row["context_sha256"]==r["context_sha256"],"Yun retry failed "+q)
                attempts[q]=row
                old.status("yun_retry8192",completed=len(attempts),total=len(need),
                           truncated=sum(x["status"]=="truncated" for x in attempts.values()))
        combined={r["question_id"]:attempts.get(r["question_id"],deepcopy(r)) for r in rows}
        for q,r in combined.items():
            if q not in attempts:
                r["calls"][0]["reused"]=True
                r["reused_first_pass"]=True
                r["cost"]=metrics.cost(r["calls"])
        metrics.score_yun(cases,combined,folder)
        run.lines(folder/"predictions.jsonl",list(attempts.values()))
        run.lines(folder/"selective_combined.jsonl",list(combined.values()))
        run.save(folder/"summary.json",dict(policy="Yun selective retry only",n_retried=len(attempts),
                 combined=metrics.summary(combined,"yun",False),
                 paired=metrics.pair(combined,{r["question_id"]:r for r in rows},"yun")))


def main():
    require(sys.argv[1:] in (["--check"],["--execute"]),"Specify --check or --execute")
    job=old.preflight(SEQ,SEARCH)
    require(filehash(source)==digest and not queue.exists() and
            not any((OUT/SEQ/(k+".json")).exists() for k in ("effort","cross","summary")),"Already advanced")
    partial=[json.loads(line) for line in source.read_bytes().splitlines()][66:]
    require(len(partial)==37 and all(r["benchmark"]=="icg" and r["status"]=="truncated" for r in partial),"Unexpected partial")
    worker=Continue(job)
    worker.verify()
    require([r["question_id"] for r in partial]==list(worker.dev["icg"])[:37],"Wrong ICG IDs")
    if sys.argv[1]=="--check":
        print("Verified 37 truncated, 17 skipped, 12 Yun retries")
        return
    old.QUEUE=queue
    with old.claim_gpu():
        queue.mkdir()
        with (queue/"process.log").open("x",encoding="utf-8",buffering=1) as log:
            sys.stdout=sys.stderr=log
            try:
                run.save(queue/"job.json",dict(job,worker=os.getpid(),stopped=str(source),digest=digest,
                         icg_xhigh=dict(truncated=37,unattempted=17,retry=False,ranked=False)))
                worker.yun_retry()
                cfg.EFFORTS=("off","low","medium")
                worker.execute()
                cfg.R_STAR=cfg.BUDGET_STAR=None
                old.status("stage5_verifying")
                s.experiment(False,job,queue)
            except BaseException as exc:
                traceback.print_exc()
                old.status("failed",error=str(exc))
                raise SystemExit(1)

if __name__=="__main__":
    main()
