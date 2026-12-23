"""Independent format comparison, never run stage 5 in this process."""
import sys, os, traceback, json
from pathlib import Path
from dataclasses import replace
from resume import SEQ,SEARCH,OUT,require,s,read,run,cfg,sequence,lineage,preflight,claim_gpu,filehash

QUEUE=OUT/("format_trial_"+SEQ)
KEY="4_coord_row_low"
class Comparison:
    resume_r0=None
    def __init__(self,choices):
        self.choices=choices

    def prepare(self,args,runs,versions,dev,ancestry,modules):
        effort=read(OUT/SEQ/"effort.json")
        specs={sequence.key(t):t for t in runs}
        meta,groups,proof=lineage.read_parent(effort["run"],versions,dev,dry=False,
                        expected=specs,limits=(32768,4096))
        require(meta["modules"]==modules and meta["sequence"]==SEQ and proof["files"]==effort["sources"]
                and specs["4_low"]==cfg.Run(4,"low","L2-L3","R3",8192,"low"),"Comparison drift")
        if not args.dry_run:
            require(meta["lineage"]==ancestry["lineage"],"Different budget parent")
        self.baseline=groups["4_low"]
        ancestry["format_trial"]=dict(reference=proof,condition="4_low",policy=sequence.POLICY,
            script=filehash(Path(__file__)),scope="Same R3 and budget, repack each format, ICG IDs enabled for Coord-Row")
        self.choices["F_STAR"]="Coord-Row"
        return [replace(specs["4_low"],name="coord_row_low",fmt="Coord-Row")],{},groups

def launch(dry):
    cfg.EFFORTS=("off","low","medium")
    job=preflight(SEQ,SEARCH)
    parent,proof=s.handoff.resolve(job,s.load_dev(),s.versions_and_papers(s.load_dev(),s.net.Counter())[0])
    require(proof["exploratory_ranking"][0]=="R3_low" and cfg.R_STAR=="R3" and cfg.BUDGET_STAR==8192,"Grid changed")
    cli=["--experiment","4","--ctx-size","32768","--max-tokens","4096"]
    cli+=["--dry-run"] if dry else ["--execute","--parent-run",proof["runs"][1]]
    args,runs,choices=run.arguments(cli)
    trial=Comparison(choices)
    root=run.run_all(args,runs,choices,sequence=trial)
    if dry:
        return
    ref=OUT/parent/"4_low"
    scores={"L2-L3":read(ref/"summary.json"),"Coord-Row":read(root/KEY/"summary.json")}
    new=[json.loads(line) for line in (root/KEY/"predictions.jsonl").read_bytes().splitlines()]
    require(len(new)==120 and len({r["question_id"] for r in new})==120,"Incomplete result")
    changes={}
    for b,old in trial.baseline.items():
        part=[r for r in new if r["benchmark"]==b]
        require({r["question_id"] for r in part}==set(old),"Cohort mismatch")
        changes[b]={k:sum(r[k]!=old[r["question_id"]][k] for r in part)
                    for k in ("ranking_sha256","chunk_ids","selected_cells","context_sha256")}
    order=sorted(scores,key=lambda k:sequence.priority(scores[k]))
    run.save(QUEUE/"comparison.json",dict(runs=[parent,root.name],ranking=order,policy=sequence.POLICY,
               scores=scores,changed=changes,coord_hash=filehash(root/KEY/"predictions.jsonl"),
               baseline_hash=filehash(ref/"predictions.jsonl")))
    s.status(QUEUE,"complete",run=root.name,ranking=order)

if __name__=="__main__":
    require(sys.argv[1:] in (["--dry-run"],["--execute"]),"Select mode")
    if sys.argv[1]=="--dry-run":
        launch(True)
    else:
        with claim_gpu():
            QUEUE.mkdir()
            with (QUEUE/"process.log").open("x",encoding="utf8",buffering=1) as log:
                sys.stdout=sys.stderr=log
                try:
                    s.status(QUEUE,"coord_row",worker=os.getpid())
                    launch(False)
                except BaseException as exc:
                    traceback.print_exc()
                    s.status(QUEUE,"failed",error=str(exc))
                    raise
