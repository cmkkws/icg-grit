"""Fixed local v8 re-evaluation. Only the guarded execute path opens Locked-70."""
import argparse
import json
import os
import sys
import uuid
from dataclasses import asdict, replace
from pathlib import Path

import compare as dev
from compare import s, run, net, metrics, retrieval, require, compact, sha, PROFILES

UNITS = dev.HERE.parent / "exp6_units"
sys.path.insert(0, str(UNITS))
from evidence import ARMS, evidence, restore
from criteria import rules, catalog
from decision import decide, paired_edit
from backends import infer, nli_path, REVISION

BASE = s.ROOT / "05_outputs" / "exp1_locked_local_v8"
MODELS = ("qwen27b", "qwen8b", "minicpm5")
PLANS = dict(A=dev.PLANS["A"], first=replace(dev.PLANS["B"], name="first_pass", bundle=False),
             B=dev.PLANS["B"])
BANK = rules("site")
POLICY = dict(mode="E2", family="qwen", scope="quotes", threshold=.7, margin=.1, veto=.8,
              implant="site", rules=catalog("site"), nli=REVISION)
DIGEST = "0bade992323304e49ba93352395292b91f7ab45c9d570ececc43d9c92e8d78a7"
SOURCE = dict(original_manifest_sha256="395ee5dd20bae7ff8706f549d7da7ef0673fc20a4519ac7292b443a43e098be7",
              workbook_sha256="8123c49c4250d6210f4805a230c8065771664f514f99662b5f6622cfe94e4466",
              allocation_sha256="762f7559bf90297fa82da032d27fd74d71b9d924ac036db594e741996e9adbe8",
              audit="Original manifest mismatch. Full object matched temporary build_v7_splits; XML 70/70.")


def record(path, obj):
    if path.exists():
        require(json.loads(path.read_bytes()) == json.loads(compact(obj)), "Frozen data changed")
    else:
        run.save(path, obj)


def prepare(root, dry, args, counter):
    modules = run.module_hashes()
    for base in (dev.HERE, UNITS):
        modules.update({p.relative_to(s.REPRO).as_posix(): sha(p.read_bytes()) for p in base.glob("*.py")})
    meta = dict(dry=dry, models=MODELS, profiles=PROFILES, modules=modules, allow_sd_derivation=False,
                plans={k: asdict(v) for k,v in PLANS.items()}, tokenizer=counter.version,
                primary="A vs B", auxiliary="B vs Bplus; qwen27b first vs B",
                prior_use="batch2-locked70-runs; frozen re-evaluation, not unseen",
                policy=POLICY, retry=False, split_sha256=None if dry else DIGEST, provenance=SOURCE,
                revisions={r:retrieval.model_versions(r,dry) for r in ("R3","R4")})
    s.icg.assert_no_sd_derivation(meta)
    if dry:
        root.mkdir(parents=True)
        run.save(root/"config.json",meta)
        return s.load_dev()["icg"]
    require(args.allow_locked_70_oneshot, "Explicit locked approval required")
    require(not (BASE/"frozen"/"cohort.json").exists(),"Prior run already opened")
    dev.check(s.ROOT/"05_outputs/icg-new140-source-slots-20261203/ICG_Benchmark_v7_Final.xlsx",SOURCE["workbook_sha256"])
    dev.check(s.E/"results/quote-repair-offline-v2/icg-evaluation-candidate-lock.json",SOURCE["allocation_sha256"])
    require(net.local.SERVER_EXE==Path(PROFILES["server"]), "Server drift")
    for file,digest in PROFILES["server_sha256"].items():
        dev.check(net.local.SERVER_EXE.with_name(file),digest)
    for spec in PROFILES["models"].values():
        dev.check(spec["path"],spec["sha256"])
    nli_path()
    if args.continue_frozen:
        require((root/"config.json").exists() and not (root/"summary.json").exists(), "Not resumable")
    else:
        root.mkdir(parents=True)
    record(root/"config.json",meta)
    import msvcrt
    global lock
    lock = (root/"active.lock").open("a+b")
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    require(not (root/"summary.json").exists(),"Already finished")
    path = s.icg.DEFAULT_LOCKED_JSON
    dev.check(path,DIGEST)
    split=s.icg.load_icg_split(path,allow_locked_70_oneshot=args.allow_locked_70_oneshot)
    rows=split["records"]
    cases={c["question_id"]:c for c in rows}
    require(split["cohort"]=="locked_70_frozen_oneshot" and len(rows)==len(cases)==70 and
            all(c["cohort"]=="locked_70" for c in rows), "Cohort mismatch")
    return cases


def checkpoint(root,key,stages,cases,inp,counter,dry):
    folder=root/key
    folder.mkdir(exist_ok=True)
    done={}
    for label in stages:
        path=folder/label
        path.mkdir(exist_ok=True)
        record(path/"config.json",dict(model=key,profile=PROFILES["models"][key],
                condition=asdict(PLANS[label]),dry=dry,allow_sd_derivation=False))
        done[label]={}
        for f in path.glob("*.row"):
            row=json.loads(f.read_bytes())
            q=row["question_id"]
            require(q in cases and f.stem==sha(q) and q not in done[label], "Bad checkpoint")
            done[label][q]=row
    if all(len(rows)==len(cases) for rows in done.values()):
        return done
    scratch=folder/uuid.uuid4().hex[:10]
    scratch.mkdir()
    with dev.session(key,scratch,counter,dry) as client:
        for label in stages:
            plan=PLANS[label]
            inp.prepare(plan)
            for i,(q,c) in enumerate(cases.items(),1):
                if q in done[label]:
                    continue
                path=folder/label/(sha(q)+".row")
                pending=path.with_suffix(".pending")
                if pending.exists():
                    require(pending.read_bytes()==b"", "Partial record, manual verification required")
                    # Never send a second request for an interrupted item.
                    import copy
                    with dev.session(key,scratch,counter,True) as stub:
                        row,_=run.question(plan,q,c,inp,stub,None)
                    row=copy.deepcopy(row)
                    row.update(status="interrupted",dry_run=False,parsed=None)
                    for call in row["calls"]:
                        call.update(status="interrupted",parsed=None,sent=False)
                    row["cost"]=metrics.cost(row["calls"])
                else:
                    pending.touch(exist_ok=False)
                    prev=done.get("first",{}).get(q) if label=="B" else None
                    row,_=run.question(plan,q,c,inp,client,prev)
                spec=PROFILES["models"][key]
                row.update(benchmark="icg",model=Path(spec["path"]).stem,thinking=spec["reasoning"])
                with pending.open("wb") as fp:
                    fp.write(compact(row).encode())
                    fp.flush()
                    os.fsync(fp.fileno())
                pending.rename(path)
                done[label][q]=row
                print(key,label,i,len(cases),flush=True)
                if any("HTTP Error" in str(x.get("error")) or "urlopen error" in str(x.get("error")) for x in row["calls"]):
                    raise RuntimeError("Transport failure")
    return done


def correct(rows,info,matrix,cases):
    out={}
    for q,row in rows.items():
        pred=row["parsed"]
        decisions={}
        for a in ARMS:
            original=(((pred or {}).get(a) or {}).get("aggregation_unit") or {}).get("value")
            decisions[a]=decide(original,info[q][a],BANK,matrix,"E2",POLICY["threshold"],POLICY["margin"],POLICY["veto"])
        revised,why=paired_edit(pred,info[q],decisions,cases[q]["timepoint"])
        out[q]=dict(row,parsed=revised,e2=decisions,edit=why,source="B",additional_llm_calls=0)
    return out

def main():
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--execute",action="store_true")
    group.add_argument("--dry-run",action="store_true")
    parser.add_argument("--allow-locked-70-oneshot",action="store_true")
    parser.add_argument("--continue-frozen",action="store_true")
    args=parser.parse_args()
    dry=args.dry_run
    require(not dry or not (args.continue_frozen or args.allow_locked_70_oneshot),"Dry uses Dev only")
    root=BASE/("dry_"+uuid.uuid4().hex[:10] if dry else "frozen_verified")
    print(root,flush=True)
    counter=net.Counter()
    cases=prepare(root,dry,args,counter)
    papers={c["pmcid"]:s.load_paper("icg",c) for c in cases.values()}
    record(root/"cohort.json",{q:c["xml_sha256"] for q,c in cases.items()})
    inp=retrieval.Inputs(cases,papers,dry,counter)
    inp.prepare(PLANS["B"])
    record(root/"rankings.json",{q:sha(compact(inp.order[q])) for q in cases})
    models={}
    for key in MODELS:
        stages=["A","first","B"] if key=="qwen27b" else ["A","B"]
        models[key]=checkpoint(root,key,stages,cases,inp,counter,dry)
    info={}
    for key,data in models.items():
        info[key]={}
        for q,row in data["B"].items():
            ev=restore(cases[q],row,"L2-L3")
            info[key][q]={a:evidence((row["parsed"] or {}).get(a),ev,"quotes") for a in ARMS}
    texts=sorted({span["text"] for group in info.values() for item in group.values()
                  for arm in item.values() for span in arm["spans"]})
    print("E2",len(texts),flush=True)
    if (root/"matrix.json").exists():
        matrix=json.loads((root/"matrix.json").read_bytes())
        require(set(matrix)==set(texts),"Evidence drift")
    else:
        matrix,seconds=infer(texts,BANK,"qwen",dry)
        run.save(root/"matrix.json",matrix)
        run.save(root/"timing.json",seconds)
    report={}
    for key,data in models.items():
        data["Bplus"]=correct(data["B"],info[key],matrix,cases)
        report[key]={}
        for label,rows in data.items():
            folder=root/key/label
            folder.mkdir(exist_ok=True)
            if label=="Bplus":
                record(folder/"config.json",dict(source="B",policy=POLICY,allow_sd_derivation=False))
            grades=[]
            for q,row in rows.items():
                ev=inp.get(PLANS["A"],q,0) if label=="A" else restore(cases[q],row,"L2-L3")
                require(sha(ev.text)==row["context_sha256"],"Evidence drift")
                grades.append(metrics.score_icg(cases[q],row,ev,"L0" if label=="A" else "L2-L3"))
            headline=metrics.v7.aggregate_icg_v7(grades)["headline"]
            stats=metrics.summary(rows,"icg",dry,headline)
            if not dry:
                stats["headline"]=headline
                stats["paired"]={ref:metrics.pair(rows,data[ref],"icg") for ref in
                    (["B","A"] if label=="Bplus" else ["A","first"] if label=="B" and "first" in data
                     else ["A"] if label!="A" else [])}
            if label=="Bplus":
                stats["cost_source"]="B; no additional LLM calls"
            pred=folder/"predictions.jsonl"
            if not pred.exists():
                run.lines(pred,[rows[q] for q in cases])
            require({r["question_id"]:r for r in map(json.loads,pred.read_bytes().splitlines())}
                    ==json.loads(compact(rows)),"Saved predictions differ")
            record(folder/"summary.json",stats)
            report[key][label]=stats
    run.save(root/"summary.json",dict(completed=True,dry_run=dry,results=report))
    print("Complete",root,flush=True)


if __name__=="__main__":
    main()
