"""Resume after the recorded three-effort run. Choose ranker within LOW."""
import os,sys,traceback
from pathlib import Path
import resume as base
from resume import cfg,s,OUT,SEQ,SEARCH,require,read,run,sequence,lineage,filehash
from yun_only import Continue

class Grid(Continue):
    def stage(self,label,experiment,parent,part="search"):
        if label!="effort":
            return super().stage(label,experiment,parent,part)
        rec=read(self.path/"effort.json")
        root=OUT/rec["run"]
        specs={sequence.key(t):t for t in cfg.plan("4",False)[0]}
        meta,_,proof=lineage.read_parent(root.name,self.versions,self.dev,dry=False,expected=specs,limits=(32768,4096))
        scores=read(root/"summary.json")["conditions"]
        require(proof["files"]==rec["sources"] and meta["sequence"]==SEQ and
                meta["modules"]==self.modules and meta["lineage"][0]["id"]==parent and
                all(scores[k]==read(root/k/"summary.json") for k in specs) and
                sorted(scores,key=lambda k:sequence.priority(scores[k]))==rec["ranking"]==
                ["4_low","4_medium","4_off"],"Unexpected effort results")
        self.history[label]=root,specs,filehash(root/"summary.json")
        self.hashes[label]=proof["files"]
        return root.name,[specs[k] for k in rec["ranking"]]

def main():
    require(sys.argv[1:] in (["--check"],["--execute"]),"Select mode")
    cfg.EFFORTS=("off","low","medium")
    job=base.preflight(SEQ,SEARCH)
    worker=Grid(job)
    require(not (worker.path/"cross.json").exists() and not (worker.path/"summary.json").exists(),"Already done")
    if sys.argv[1]=="--check":
        search,rank=worker.stage("search","3",worker.full)
        cfg.R_STAR=rank[0].ranker
        budget,sizes=worker.stage("budget","3",search,"budget")
        cfg.BUDGET_STAR=sizes[0].budget
        worker.stage("effort","4",budget)
        worker.cross=("R4",["low","medium"])
        args,runs,_=run.arguments(["--experiment","4","--execute","--parent-run",budget,"--ctx-size","32768","--max-tokens","4096"])
        ancestry,_=lineage.validate(args,runs,worker.versions,worker.dev)
        runs,cache,_=worker.prepare(args,runs,worker.versions,worker.dev,ancestry,worker.modules)
        require(not cache and [t.name for t in runs]==["cross_R4_low","cross_R4_medium"],"Invalid plan")
        print("Verified",runs)
        return
    with base.claim_gpu():
        queue=base.QUEUE=OUT/("finish_grid_"+SEQ)
        queue.mkdir()
        with (queue/"process.log").open("x",encoding="utf-8",buffering=1) as log:
            sys.stdout=sys.stderr=log
            try:
                run.save(queue/"job.json",dict(job,worker=os.getpid(),script=filehash(Path(__file__))))
                worker.execute()
                cfg.R_STAR=cfg.BUDGET_STAR=None
                base.status("stage5_verifying")
                s.experiment(False,job,queue,select_low_ranker=True)
            except BaseException as exc:
                traceback.print_exc()
                base.status("failed",error=str(exc))
                raise SystemExit(1)

if __name__=="__main__":
    main()
