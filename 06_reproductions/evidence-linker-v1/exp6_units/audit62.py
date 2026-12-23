"""Dev-only paired regrade and denominator diagnostics. No model calls."""
import argparse
import csv
import json
import math
import re
import uuid
from collections import Counter
from pathlib import Path
import evaluate as e
from denominator import audit,norm

BASE=e.ROOT/"05_outputs"
STAGE="live_20261220T002208_fb2e0a3ce3"
REF="live_89e569b2c060"
DATA=BASE/"dev54_evidence_v0_1"/"data"
REVIEW=BASE/"dev54_review_freeze_v1_0"/"review_index.csv"

def csvrows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def write(path,rows):
    with path.open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def readrun(run,source,rows):
    e.require(re.fullmatch("live_[a-f0-9]{12}",run),"invalid ID")
    folder=BASE/"exp6_units"/run
    config=json.loads((folder/"config.json").read_bytes())
    meta=dict(config["source"])
    meta.pop("matrix_sha256",None)
    e.require(meta==source and config["options"]["family"]=="qwen" and
              config["options"]["scope"]=="quotes" and config["options"]["execute"],"incompatible source")
    data=list(map(json.loads,(folder/"predictions.jsonl").read_bytes().splitlines()))
    out={i["question_id"]:i for i in data}
    e.require(len(data)==len(out)==54 and set(out)==set(rows),"cohort mismatch")
    for q,x in out.items():
        e.require(x["original"]==rows[q]["parsed"] and x["context_sha256"]==rows[q]["context_sha256"],q)
    return out,json.loads((folder/"summary.json").read_bytes()),config

def stats(arms,d):
    counts=Counter()
    for a in arms:
        warn=a[d]=="conflict"
        bad=not (a["unit_ok"] and a["n_ok"])
        counts[a[d]]+=1
        if a[d]=="agree" and bad:
            counts["false_agree"]+=1
        counts["TP" if warn and bad else "FP" if warn else "missed" if bad else "no_warning_correct"]+=1
    return dict(counts,agree_precision=e.ratio(counts["agree"]-counts["false_agree"],counts["agree"]),
                coverage=e.ratio(len(arms)-counts["unknown"],len(arms)),
                precision=e.ratio(counts["TP"],counts["conflict"]),
                recall=e.ratio(counts["TP"],counts["TP"]+counts["missed"]))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",required=True)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute",action="store_true")
    mode.add_argument("--dry-run",action="store_true")
    args=p.parse_args()
    cases,rows,source=e.read_input(e.options(["--execute","--run",STAGE]))
    ref,_,rc=readrun(REF,source,rows)
    new,summary,nc=readrun(args.run,source,rows)
    for key in ["criteria","revisions"]:
        e.require(rc[key]==nc[key],key)
    for k in ["implant","margin","veto","e1","e2","e3","e4"]:
        e.require(rc["options"][k]==nc["options"][k],k)
    files=[REVIEW,DATA/"questions.csv",DATA/"fields.csv",DATA/"sources.csv",e.icg.DEFAULT_DEV_JSON,
           e.OUT/STAGE/"5_bundle"/"predictions.jsonl",Path(e.metrics.v7.__file__)]
    files+=list(e.HERE.glob("*.py"))
    files+=[BASE/"exp6_units"/run/name for run in (REF,args.run) for name in ("predictions.jsonl","summary.json","config.json")]
    def hashes():
        return {str(x.resolve().relative_to(e.ROOT)):e.sha(x.read_bytes()) for x in files}
    before=hashes()
    out=BASE/"exp6_denominator"/(("live_" if args.execute else "dry_")+uuid.uuid4().hex[:12])
    out.mkdir(parents=True)
    e.save(out/"config.json",dict(source=source,run=args.run,ref=REF,dry_run=args.dry_run,inputs=before,allow_sd_derivation=False))
    decisions={}
    visible={}
    with (out/"predictions.jsonl").open("x",encoding="utf8") as fp:
        for q,row in rows.items():
            ev=e.restore(cases[q],row,"L2-L3")
            pieces=[(p.key,p.text) for p in ev.pieces]
            visible[q]=[norm(t) for _,t in pieces]
            pred=row["parsed"]
            decisions[q]={a:audit(pieces,pred[a],pred[b]["arm_name"],cases[q]["outcome"],cases[q]["timepoint"])
                          for a,b in [e.ARMS,e.ARMS[::-1]]}
            fp.write(e.compact(dict(question_id=q,context_sha256=row["context_sha256"],arms=decisions[q]))+"\n")
    # Gold and review annotations enter the analysis only after prediction closure.
    reviews={r["question_id"]:r for r in csvrows(REVIEW)}
    evidence={r["question_id"]:r for r in csvrows(DATA/"questions.csv")}
    sources={r["evidence_id"]:r for r in csvrows(DATA/"sources.csv")}
    fields=csvrows(DATA/"fields.csv")
    arms=[]
    paired=[]
    scores={k:{} for k in ["E0",*e.MODES]}
    for q,row in rows.items():
        pred=row["parsed"]
        case=cases[q]
        r=e.metrics.v7.score_icg_v7_question(pred,case,input_format="plain_md_matched")
        scores["E0"][q]=e.grade(case,pred)
        e.require(all(scores["E0"][q][k]==row[k] for k in ("strict_em","practical_em","numeric_correct","caer_error")),q)
        for k in e.MODES:
            x=new[q]["conditions"][k]
            scores[k][q]=e.grade(case,x["parsed"])
            old=ref[q]["conditions"][k]
            e.require(x["scores"]==scores[k][q]==old["scores"] and x["decision"]==old["decision"]
                      and x["parsed"]==old["parsed"],"reproduction drift "+q+k)
        paired.append(dict(question_id=q,design=case["design"],review=reviews[q]["status"],
            dev44=reviews[q]["dev44"],dev35=reviews[q]["dev35"],strict0=r["strict_core_em"],
            strict2=scores["E2"][q]["strict_em"],caer0=r["caer_error"],caer2=scores["E2"][q]["caer_error"],
            numeric=r["numeric_only_em_unordered"],swap=r["arm_swap"],mix=r["partial_arm_mix"],
            shared_design_ok=r["shared_participant_ok"],shared_pred=pred.get("shared_participant"),
            actual_overlap_review=evidence[q]["shared_in_result"],decision=new[q]["conditions"]["E2"]["decision"]))
        for a,d in decisions[q].items():
            gold=case["gold_arms"][a]
            slots=[s for s in r["slot_results"] if s["arm_key"]==a]
            ns=[s for s in slots if s["statistic"]=="analysis_denominator"]
            e.require(len(ns)==1,q)
            ids=set()
            for f in fields:
                if f["question_id"]==q and f["arm"]==a:
                    ids.update((f["unit_evidence"]+" "+f["evidence"]).split())
            exact=[i for i in sorted(ids) if i in sources and len(norm(sources[i]["excerpt"]))>=15
                   and any(norm(sources[i]["excerpt"]) in t for t in visible[q])]
            arms.append(dict(question_id=q,arm=a,name=pred[a]["arm_name"],pred_n=d["D0"]["n"],
                gold_n=next((v["value"] for v in gold["value_records"] if v["statistic"]=="analysis_denominator"),None),
                n_ok=ns[0]["strict_ok"],unit=d["D0"]["unit"],gold_unit=gold["aggregation_unit"]["value"],
                unit_ok=e.metrics.v7.units_match(pred[a]["aggregation_unit"],gold["aggregation_unit"]),
                measure=pred[a]["measurement_unit"]["value"],gold_measure=gold["measurement_unit"]["value"],
                measure_ok=e.metrics.v7.units_match(pred[a]["measurement_unit"],gold["measurement_unit"],scale_tolerant=False,merge_abstention=False),
                failed_slots=" ".join(s["statistic"] for s in slots if not s["strict_ok"]),
                quoted=d["D0"]["quoted"],verified=d["D0"]["verified"],review_locations=" ".join(sorted(ids)),
                exact_excerpt_in_input=" ".join(exact),D1=d["D1"]["verdict"],D2=d["D2"]["verdict"],
                reason1=d["D1"]["reason"],reason2=d["D2"]["reason"],shared1=d["D1"]["shared"],shared2=d["D2"]["shared"],
                extra_candidates=sum(s["source"]=="context" for s in d["spans"]),
                **{f"{mode}_{label}":int(any(check(s) for s in d["spans"] if mode=="D2" or s["source"]=="quote"))
                   for mode in ("D1","D2") for label,check in [
                      ("design_cue",lambda s:s["design_cue"]),("linked",lambda s:s["linked"]),
                      ("mixed_counts",lambda s:s["mixed_counts"]),("review_inversion",lambda s:s["review_inversion"]),
                      ("linked_n",lambda s:s["linked"] and (s["counts"] or s["explicit_n"])),
                      ("named",lambda s:s["named"]),("shared_known",lambda s:s["shared"]!="unknown")]}))
    official={k:e.official(v) for k,v in scores.items()}
    for k,v in official.items():
        e.require(v==(summary["E0"] if k=="E0" else summary["conditions"][k]["official"]),k)
    e.require(len(arms)==108 and before==hashes(),"input drift")
    write(out/"paired.csv",paired)
    write(out/"audit_arms.csv",arms)
    review=[dict(question_id=q,arm=a,location=s["location"],source=s["source"],text=s["text"],
                 counts=e.compact(s["counts"]),prediction_n=d["D0"]["n"],prediction_unit=d["D0"]["unit"],
                 possible_inversion=s["review_inversion"])
            for q,group in decisions.items() for a,d in group.items() for s in d["spans"] if s["mixed_counts"]]
    if review:
        write(out/"mixed_counts.csv",review)
    gains=[x["question_id"] for x in paired if x["strict2"]>x["strict0"]]
    losses=[x["question_id"] for x in paired if x["strict2"]<x["strict0"]]
    n=len(gains)+len(losses)
    prob=min(1,2*sum(math.comb(n,i) for i in range(min(len(gains),len(losses))+1))/2**n)
    common=[q for q in rows if all(scores[k][q]["numeric_correct"] for k in ["E0","E2"])]
    report=dict(dry_run=args.dry_run,official=official,verified_contexts=len(rows),arms=len(arms),
                common_caer={k:e.ratio(sum(bool(scores[k][q]["caer_error"]) for q in common),len(common)) for k in ["E0","E2"]},
                gains=gains,losses=losses,mcnemar=prob,D1=stats(arms,"D1"),D2=stats(arms,"D2"),
                extra_candidate_arms=sum(a["extra_candidates"]>0 for a in arms),
                gained=sum(a["D1"]=="unknown" and a["D2"]!="unknown" for a in arms),
                lost=sum(a["D1"]!="unknown" and a["D2"]=="unknown" for a in arms),
                verified_quotes=sum(a["verified"] for a in arms),quoted=sum(a["quoted"] for a in arms))
    report["evidence"]={k:sum(a[k] for a in arms) for k in arms[0] if k.startswith(("D1_","D2_"))}
    report["errors"]={k:sum(not a[k] for a in arms) for k in ("unit_ok","measure_ok","n_ok")}
    report["design_cue_questions"]={d:len({a["question_id"] for a in arms if a[d+"_design_cue"]}) for d in ("D1","D2")}
    report["e2_precision"]=summary["conditions"]["E2"]["correction_precision"]
    report["mixed_questions"]=len({x["question_id"] for x in review})
    report["inversion_candidates"]=sorted({x["question_id"] for x in review if x["possible_inversion"]})
    e.save(out/"summary.json",report)
    (out/"manifest.sha256").write_text("".join(e.sha(f.read_bytes())+"  "+f.name+"\n" for f in sorted(out.iterdir())),encoding="ascii")
    print(out,report["D1"],report["D2"])

if __name__=="__main__":
    main()
