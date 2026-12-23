"""ICG Dev-54 matched replication with the codebook in the first pass only."""
import argparse
import copy
import json
import sys
import uuid
from pathlib import Path
import unit_pilot as u
from unit_pilot import p, net, src
from supplement import OLD, require
import rules
sys.path.insert(0,str(src.E/"exp_plan_v8"/"stage5"))
from handoff import claim_gpu, code_hashes
from contextlib import nullcontext

BASE = src.OUT/"live_20261220T002208_fb2e0a3ce3"
SPEC = p.replace(u.SPEC,stage=5,name="bundle",bundle=True)
STAGES = ("5_first_pass","5_bundle")
KEYS = ("strict_em","practical_em","numeric_correct","caer_error","unit")


def load(path):
    return list(map(json.loads,path.read_bytes().splitlines()))


def score(case,ev,pred):
    row = dict(parsed=pred)
    res = p.metrics.score_icg(case,row,ev,SPEC.fmt)
    row["unit"] = int(res["aggregation_unit_ok"])
    return row


def bundle(case,ev,first,client,offline,cache,replay=False):
    calls = [first]
    def ask(req,source,reason):
        require(reason=="icg_v3" and source.text==ev.text and len(calls)==1,"V3 drift")
        key=offline.call(req)["request_sha256"]
        if key in cache and (replay or cache[key]["status"]=="ok"):
            c=dict(cache[key],reused=True)
        else:
            require(not replay,"Different historical V3 request")
            c=client.call(req,budget=SPEC.budget)
            c.update(reason=reason,reused=False,context_sha256=src.sha(ev.text))
            require(c["status"]!="failed",c.get("error","Transport"))
            if c["parsed"]:
                valid,issues=net.schema.validate_icg_v2_prediction(c["parsed"],case,input_format=net.input_format(SPEC.fmt))
                if not valid:
                    c.update(status="invalid_structure",parsed=None,issues=issues)
        calls.append(c)
        return c["parsed"]
    pred=copy.deepcopy(first["parsed"])
    audit={}
    if pred is not None:
        pred,audit=rules.icg_bundle(SPEC,case,pred,ev,ask)
    return pred,audit,calls


def main():
    parser=argparse.ArgumentParser()
    m=parser.add_mutually_exclusive_group(required=True)
    m.add_argument("--dry-run",action="store_true")
    m.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    args.ctx_size,args.port,args.max_tokens=32768,18301,4096
    dev=src.load_dev()["icg"]
    meta=p.read(BASE/"config.json")
    opts=net.profile("low",4096)[1]
    require(len(dev)==54 and meta["plan"][1]==vars(SPEC) and meta["modules"]==p.run.module_hashes()
            and meta["stage5_modules"]==code_hashes() and meta["request_options"]==opts
            and not meta["allow_sd_derivation"] and not meta["dry_run"],"Stage 5 drift")
    controls={}
    paths=[BASE/k/"predictions.jsonl" for k in STAGES]
    for k,f in zip(STAGES,paths):
        rows=[r for r in load(f) if r["benchmark"]=="icg"]
        controls[k]={x["question_id"]:x for x in rows}
        require(len(rows)==54 and controls[k].keys()==dev.keys(),k)
    prior=OLD/"predictions.jsonl"
    saved={x["question_id"]:x for x in load(prior) if x["mode"]=="B"}
    require(len(saved)==12 and saved.keys()<=dev.keys(),"Pilot cohort")
    counter=net.Counter()
    offline=net.Client(None,opts,counter,args.ctx_size)
    evidence,cache,existing={},{},{}
    for q,case in dev.items():
        a,b=[controls[k][q] for k in STAGES]
        ev=evidence[q]=u.restore(case,a,SPEC.fmt)
        require(ev.text and b["context_sha256"]==a["context_sha256"] and a["status"]=="ok",q)
        for k in STAGES:
            old=controls[k][q]
            check=score(case,ev,old["parsed"])
            require(all(check[t]==old[t] for t in KEYS[:-1]),"Score drift "+q)
            old.update(unit=check["unit"],call=old["calls"][0])
        orig=offline.call(net.build(SPEC,case,ev.text))["request_sha256"]
        require(orig==a["call"]["request_sha256"]==b["call"]["request_sha256"],q)
        cache[q]={x["request_sha256"]:x for x in b["calls"][1:]}
        oldpred,_,calls=bundle(case,ev,a["call"],offline,offline,cache[q],True)
        require(oldpred==b["parsed"] and len(calls)==len(b["calls"]),"Replay drift "+q)
        digest=offline.call(u.request("B",case,ev,a))["request_sha256"]
        if q in saved:
            x=saved[q]
            require(x["call"]["request_sha256"]==digest and x["context_sha256"]==a["context_sha256"]
                    and x["call"]["status"]=="ok" and x["call"]["parsed"]==x["parsed"],q)
            existing[q]=x["call"]
    root=p.OUT/(("defs54_dry_" if args.dry_run else "defs54_live_")+uuid.uuid4().hex[:12])
    root.mkdir()
    print(root,"replay OK",len(dev),"matched pilot",len(existing),flush=True)
    p.save(root/"config.json",dict(spec=vars(SPEC),model=src.cfg.MODEL,dry=args.dry_run,
        allow_sd_derivation=False,request_options=opts,ctx=args.ctx_size,baseline=str(BASE),pilot=str(OLD),
        hashes={str(f):src.sha(f.read_bytes()) for f in paths+[prior,Path(__file__),Path(u.__file__)]},
        policy="Fixed R3 evidence, definitions outside first input budget, original V3 budget 8192",
        definitions=u.DEFS,stage5_replay_verified=54,pilot_ids=list(existing)))
    results={k:{} for k in STAGES}
    with (claim_gpu() if args.execute else nullcontext()),net.session(args,SPEC,root,counter) as client:
        for i,(q,case) in enumerate(dev.items(),1):
            ev=evidence[q]
            a=controls[STAGES[0]][q]
            if q in existing:
                first=dict(existing[q],reused=True)
            else:
                first=u.score(q,"B",dev,ev,a,client)["call"]
                first.update(reused=False)
            first.update(reason="first",context_sha256=a["context_sha256"])
            require(first["status"]!="failed",first.get("error","Transport"))
            pred,audit,calls=bundle(case,ev,first,client,offline,cache[q])
            row=dict(question_id=q,context_sha256=a["context_sha256"],calls=calls,audit=audit)
            for k,value in zip(STAGES,[first["parsed"],pred]):
                result=score(case,ev,value) if args.execute else {}
                results[k][q]=dict(result,question_id=q,call=first)
                row[k]=result
            with (root/"predictions.jsonl").open("a",encoding="utf8") as fp:
                fp.write(src.compact(row)+"\n")
            print(i,q,[(c["status"],c["reused"]) for c in calls],flush=True)
    summary={}
    if args.execute:
        for k in STAGES:
            summary[k]=u.compare(controls[k],list(results[k].values()))
            summary[k].pop("additional_calls")
            summary[k]["caer_counts"]=[sum(x["caer_error"] for x in z.values()) for z in (controls[k],results[k])]
        summary["rules"]=u.compare(results[STAGES[0]],list(results[STAGES[1]].values()))
        summary["rules"].pop("additional_calls")
    calls=[c for r in load(root/"predictions.jsonl") for c in r["calls"]]
    fresh=[c for c in calls if not c["reused"] and c["sent"]]
    require(not args.dry_run or not fresh,"Dry run transport")
    p.save(root/"summary.json",dict(dry=args.dry_run,complete=True,n=54,comparisons=summary,
        fresh=len(fresh),reused=sum(c["reused"] for c in calls),triggers=len(calls)-54,
        fresh_seconds=sum(c["elapsed_sec"] or 0 for c in fresh),
        statuses={k:sum(c["status"]==k for c in calls) for k in sorted(set(c["status"] for c in calls))}))


if __name__=="__main__":
    main()
