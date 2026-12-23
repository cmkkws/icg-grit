"""Experimental unit audit on a completed Dev-54 output, isolated from exp_plan_v8."""
import argparse
import json
import os
import re
import sys
import uuid
from pathlib import Path
from statistics import mean
from time import perf_counter

os.environ["CUDA_VISIBLE_DEVICES"]="-1"
os.environ["HF_HUB_OFFLINE"]="1"
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"exp_plan_v8"))
from sources import OUT, ROOT, compact, load_dev, sha, icg
import metrics
import retrieval
from criteria import rules,catalog
from evidence import ARMS,restore,evidence
from decision import DEFAULTS,MODES,decide,paired_edit
from backends import infer,NLI,REVISION,nli_path

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def options(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run",action="store_true")
    mode.add_argument("--execute",action="store_true")
    p.add_argument("--run",required=True)
    p.add_argument("--condition",choices=["5_bundle","5_first_pass","4_low","4_cross_R4_low"],default="5_bundle")
    p.add_argument("--replay",help="Reuse verified E1-E3 scores after a decision-only change")
    p.add_argument("--scope",choices=["quotes","context"],default="quotes")
    p.add_argument("--family",choices=["medcpt","qwen"],default="medcpt")
    p.add_argument("--implant",choices=["site","tooth","other"],default="site")
    p.add_argument("--margin",type=float,default=.1)
    p.add_argument("--veto",type=float,default=.8)
    for k,v in DEFAULTS.items():
        p.add_argument("--"+k.lower(),type=float,default=v)
    args=p.parse_args(argv)
    require(re.fullmatch(r"live_\d{8}T\d{6}_[a-f0-9]{10}",args.run),"Use a live Dev run ID")
    require(args.dry_run or args.condition.startswith("5_"),"Live evaluation requires stage 5")
    require(all(0<=v<=1 for v in [args.margin,args.veto,args.e1,args.e2,args.e3,args.e4]),"Invalid threshold")
    return args

def read_input(args):
    folder=OUT/args.run/args.condition
    require(folder.resolve().is_relative_to(OUT.resolve()) and ((folder/"summary.json").is_file() or
            (args.dry_run and args.condition.startswith("4_") and (folder/"predictions.jsonl").is_file())),"Incomplete source")
    config=(folder/"config.json").read_bytes()
    meta=json.loads(config)
    spec=meta["condition"]
    require(meta["dry_run"] is False and meta["allow_sd_derivation"] is False and
            spec["fmt"]=="L2-L3" and spec["budget"]==8192 and spec["effort"]=="low"
            and spec["ranker"] in ("R3","R4") and str(spec["stage"])+"_"+spec["name"]==args.condition,
            "Incompatible source")
    if args.execute:
        summary=json.loads((folder.parent/"summary.json").read_bytes())
        require(summary.get("completed") and summary["dry_run"] is False and
                summary["conditions"][args.condition]==json.loads((folder/"summary.json").read_bytes())
                and summary["effective"]==meta["effective"] and summary["data"]==meta["data"]
                and summary["effective"]["R_STAR"]==spec["ranker"],"Inconsistent stage 5 lineage")
    require(meta["data"]["icg_dev_54.json"]==sha(icg.DEFAULT_DEV_JSON.read_bytes()),"Dev file changed")
    dev=load_dev()
    ids={q:b for b,cases in dev.items() for q in cases}
    raw=(folder/"predictions.jsonl").read_bytes()
    rows=list(map(json.loads,raw.splitlines()))
    require(len(rows)==120 and {r["question_id"]:r["benchmark"] for r in rows}==ids,"Not a complete paired Dev run")
    records={r["question_id"]:r for r in rows if r["benchmark"]=="icg"}
    require(all(r["dry_run"] is False and r["model"]==meta["model"] and r["thinking"]=="low"
                and r["input_budget"]==8192 for r in records.values()),"Mixed execution settings")
    return dev["icg"],records,dict(condition=spec,model=meta["model"],config_hash=sha(config),
                                   predictions_hash=sha(raw),data=meta["data"])

def grade(case,pred):
    r=metrics.v7.score_icg_v7_question(pred,case,input_format="plain_md_matched")
    return dict(strict_em=r["strict_core_em"],practical_em=r["practical_attribution_em"],
                numeric_correct=r["numeric_only_em_unordered"],caer_error=r["caer_error"],
                unit=int(r["aggregation_unit_ok"]))

def ratio(n,total):
    return dict(count=n,n=total,rate=n/total if total else None)

def official(rows):
    numeric=sum(r["numeric_correct"] for r in rows.values())
    return dict(**{k:ratio(sum(r[k] for r in rows.values()),len(rows))
                   for k in ("strict_em","practical_em","unit","numeric_correct")},
                caer=ratio(sum(bool(r["caer_error"]) for r in rows.values()),numeric))

def auxiliary(data,common):
    covered={q for q,x in data.items() if all(x[a]["alignment"] is not None for a in ARMS)}
    def scores(ids):
        pairs=[data[q][a] for q in sorted(ids) for a in ARMS]
        known=[x["contradiction"] for x in pairs if x["contradiction"] is not None]
        return dict(n_questions=len(ids),EAS=mean(x["alignment"] for x in pairs) if pairs else None,
                    ECR=ratio(sum(known),len(known)) if known else None)
    return dict(coverage=ratio(len(covered),len(data)),covered=scores(covered),common=scores(covered & common),
                abstained=sum(x["decision"] not in ("changed","unchanged") for x in data.values()))

def save(path,data):
    with path.open("x",encoding="utf8") as fp:
        fp.write(compact(data)+"\n")

def main(argv=None):
    args=options(argv)
    start=perf_counter()
    cases,rows,source=read_input(args)
    bank=rules(args.implant)
    baseline={}
    inputs={}
    for q,row in rows.items():
        ev=restore(cases[q],row,source["condition"]["fmt"])
        pred=row["parsed"] or {}
        inputs[q]={a:evidence(pred.get(a),ev,args.scope) for a in ARMS}
        baseline[q]=grade(cases[q],row["parsed"])
        require(all(baseline[q][k]==row[k] for k in ("strict_em","practical_em","numeric_correct","caer_error")),
                "Baseline scorer drift "+q)
    texts=sorted({s["text"] for info in inputs.values() for a in ARMS for s in info[a]["spans"]})
    revisions={}
    if args.execute:
        nli_path()
        revisions=retrieval.model_versions("R3" if args.family=="medcpt" else "R4",False)
        revisions[NLI]=REVISION
    if args.replay:
        require(args.execute and re.fullmatch("live_[0-9a-f]{12}",args.replay),"Invalid replay source")
        src=ROOT/"05_outputs"/"exp6_units"/args.replay
        prior=json.loads((src/"config.json").read_bytes())
        require((src/"summary.json").is_file() and prior["source"]==source and prior["revisions"]==revisions
                and prior["criteria"]==catalog(args.implant) and prior["options"]["scope"]==args.scope and
                prior["scripts"]["backends.py"]==sha((HERE/"backends.py").read_bytes()),"Replay mismatch")
        raw=(src/"span_scores.json").read_bytes()
        scores=json.loads(raw)
        matrix=scores["rows"]
        require(set(matrix)==set(texts) and scores["rules"]==[r.subtype for r in bank] and
                scores["columns"]==["cosine","relevance","entailment","contradiction"],"Matrix mismatch")
        source["matrix_sha256"]=sha(raw)
        seconds={}
    else:
        matrix,seconds=infer(texts,bank,args.family,args.dry_run)
    results={}
    for mode in MODES:
        results[mode]={}
        for q,info in inputs.items():
            pred=rows[q]["parsed"]
            decisions={}
            for a in ARMS:
                original=(((pred or {}).get(a) or {}).get("aggregation_unit") or {}).get("value")
                decisions[a]=decide(original,info[a],bank,matrix,mode,getattr(args,mode.lower()),args.margin,args.veto)
            changed,why=paired_edit(pred,info,decisions,cases[q]["timepoint"])
            results[mode][q]=dict(**decisions,decision=why,parsed=changed)
    common=set.intersection(*[{q for q,d in group.items() if all(d[a]["alignment"] is not None for a in ARMS)}
                              for group in results.values()])
    report=dict(dry_run=args.dry_run,verified_contexts=len(inputs),baseline_reproduced=True,
                unique_spans=len(texts),both_arms_with_spans=sum(all(v[a]["spans"] for a in ARMS) for v in inputs.values()),
                backend_seconds=seconds,conditions={},common_ids=sorted(common))
    if args.execute:
        report["E0"]=official(baseline)
    output=ROOT/"05_outputs"/"exp6_units"/(("dry_" if args.dry_run else "live_")+uuid.uuid4().hex[:12])
    output.mkdir(parents=True)
    if args.execute:
        save(output/"span_scores.json",dict(columns=["cosine","relevance","entailment","contradiction"],
                                             rules=[r.subtype for r in bank],rows=matrix))
    save(output/"config.json",dict(options=vars(args),source=source,revisions=revisions,
         device="cpu",allow_sd_derivation=False,criteria=catalog(args.implant),
         scripts={p.name:sha(p.read_bytes()) for p in HERE.glob("*.py")}))
    with (output/"predictions.jsonl").open("x",encoding="utf8") as fp:
        for q,info in inputs.items():
            item=dict(question_id=q,context_sha256=rows[q]["context_sha256"],evidence=info,
                      original=rows[q]["parsed"],dry_run=args.dry_run,conditions={})
            for mode,group in results.items():
                v=group[q]
                v["scores"]=grade(cases[q],v["parsed"])
                if args.execute:
                    item["conditions"][mode]=v
                else:
                    require(v["scores"]==baseline[q],"Mock must not alter source")
                    item["conditions"][mode]="wiring_only"
            fp.write(compact(item)+"\n")
    for mode,group in results.items():
        if args.dry_run:
            report["conditions"][mode]=dict(checked=len(group),scores=None)
            continue
        after={q:r["scores"] for q,r in group.items()}
        edited=[q for q,r in group.items() if r["decision"]=="changed"]
        gain=[q for q in edited if after[q]["unit"]>baseline[q]["unit"]]
        loss=[q for q in edited if after[q]["unit"]<baseline[q]["unit"]]
        report["conditions"][mode]=dict(official=official(after),paired=metrics.pair(after,baseline,"icg"),
            secondary=auxiliary(group,common),edited=edited,unit_gains=gain,unit_losses=loss,
            correction_precision=ratio(len(gain),len(edited)))
    report["elapsed_sec"]=perf_counter()-start
    save(output/"summary.json",report)
    print(output)
    print(compact(report)[:500])

if __name__=="__main__":
    main()
