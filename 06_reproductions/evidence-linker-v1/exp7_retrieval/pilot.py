"""Paired Dev pilot. Reuse historical R3 and score a five-query MedCPT first pass."""
import argparse
import csv
import json
import subprocess
import sys
import time
import uuid
from dataclasses import replace
from pathlib import Path

from search import src, retrieve, model_versions, ROLES
import inference as net
import run
import metrics
from retrieval import Inputs

BASE = src.OUT / "live_20261219T203921_24e69638a5/4_low/predictions.jsonl"
SPEC = src.cfg.Run(4, "R7-B", "L2-L3", "R7-B", 8192, "low", False)
OUT = src.ROOT / "05_outputs/exp7_retrieval"


def read(f):
    return json.loads(f.read_bytes())


def save(f, obj):
    with f.open("x", encoding="utf8") as fp:
        json.dump(obj, fp, ensure_ascii=False, indent=2, allow_nan=False)


def select(dev, base):
    audit = src.ROOT / "03_reports/2026-12-20_dev54_adjudication/coverage.csv"
    with audit.open(encoding="utf-8-sig") as fp:
        eligible = {x["question_id"] for x in csv.DictReader(fp)
                    if x["status"] in ("유지", "재심 미대상")}
    if len(eligible) != 35 or set(dev) != set(base):
        raise ValueError("Dev cohort mismatch")
    groups = {}
    for ok in [0, 1]:
        pool = [q for q in eligible if base[q]["strict_em"] == ok and
                base[q]["status"] == "ok" and base[q]["input_tokens"] >= 6500]
        groups[ok] = sorted(pool, key=lambda q: src.sha("pilot-7b-v1:"+q))
        if len(pool) < 4:
            raise ValueError("Insufficient long-context cases")
    return [[groups[ok][i] for i in (j,j+1) for ok in (0,1)] for j in (0,2)]


def paper(c):
    p = src.load_paper("icg", c)
    p.bundle = src.icg.chunk_paper_v2(p.doc, p.roles, include_figures=True)
    return p


def rank_batch(dev, ids, folder, dry):
    models = None
    if not dry:
        from eval_dense_rerank import MedCPTBiEncoder, MedCPTReranker
        models = MedCPTBiEncoder("cuda"), MedCPTReranker("cuda")
    for q in ids:
        t = time.monotonic()
        p = paper(dev[q])
        r = retrieve(p.bundle.chunks, dev[q], 10, 20, "bm25" if dry else "medcpt", models)
        r["seconds"] = time.monotonic()-t
        save(folder / (q+".json"), r)
        print("ranked", q, flush=True)


def prepare(dev, ids, base, folder, count):
    papers, scores, order = {}, {}, {}
    for q in ids:
        c = dev[q]
        p = paper(c)
        b = base[q]
        if (b["source_xml_sha256"] != p.xml_sha256 or b["input_budget"] != SPEC.budget
                or b["thinking"] != SPEC.effort or b["model"] != src.cfg.MODEL or b["dry_run"]):
            raise ValueError("Source or baseline drift")
        rank = read(folder / (q+".json"))
        order[q] = [h["id"] for h in rank["hits"]]
        selected = set(order[q])
        p.bundle = replace(p.bundle, chunks=[ch for ch in p.bundle.chunks if ch.chunk_id in selected])
        if not selected or len(p.bundle.chunks) != len(selected):
            raise ValueError("Invalid candidates")
        papers[c["pmcid"]] = p
        scores[q] = ({h["id"]:h["rrf"] for h in rank["hits"]},
                     {h["id"]:h["score"] for h in rank["rankings"]["design"]})
    inp = Inputs(dev, papers, False, count)
    inp.scores, inp.order = scores, order
    return inp


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rank", type=Path)
    args = ap.parse_args()
    args.ctx_size, args.max_tokens, args.port = 32768, 4096, 18301
    dev = src.load_dev()["icg"]
    base = {r["question_id"]: r for r in map(json.loads, BASE.read_bytes().splitlines())
            if r["benchmark"] == "icg"}
    batches = select(dev, base)
    if args.rank:
        rank_batch(dev, batches[int(args.rank.name)-1], args.rank, args.dry_run)
        return
    count = net.Counter()
    root = OUT / (("pilot_dry_" if args.dry_run else "pilot_live_")+uuid.uuid4().hex[:12])
    root.mkdir(parents=True, exist_ok=False)
    print(root, batches, flush=True)
    save(root/"config.json", dict(dry=args.dry_run, baseline=str(BASE), sha=src.sha(BASE.read_bytes()),
         batches=batches, sample="Dev35; R3 input >=6500; balanced Strict; SHA pilot-7b-v1",
         roles=ROLES, retrieval="bm25 stub" if args.dry_run else "MedCPT+CE per role, 20 -> 10",
         spec=vars(SPEC), versions=model_versions("R3",args.dry_run),
         code={f.name:src.sha(f.read_bytes()) for f in Path(__file__).parent.glob("*.py")},
         gate="Strict gains > losses and no new failures; max 2 batches"))
    summaries = []
    for n, ids in enumerate(batches,1):
        folder = root / str(n)
        folder.mkdir()
        subprocess.run([sys.executable,"-B","-X","utf8",__file__,
                       "--dry-run" if args.dry_run else "--execute","--rank",str(folder)],check=True)
        inp = prepare(dev,ids,base,folder,count)
        rows = []
        with net.session(args,SPEC,folder,count) as client:
            for q in ids:
                row, ev = run.question(SPEC,q,dev[q],inp,client,None)
                if args.execute:
                    metrics.score_icg(dev[q],row,ev,SPEC.fmt)
                row["same_context"] = row["context_sha256"] == base[q]["context_sha256"]
                row["baseline"] = {k:base[q][k] for k in ("strict_em","practical_em","numeric_correct","status","input_tokens")}
                row["benchmark"] = "icg"
                with (folder/"predictions.jsonl").open("a",encoding="utf8") as f:
                    f.write(src.compact(row)+"\n")
                print(q,row["status"],base[q]["strict_em"],row.get("strict_em"),flush=True)
                rows.append(row)
                if row["status"]=="failed":
                    raise RuntimeError("Transport failure")
        if args.dry_run:
            if any(r["status"]!="dry_run" for r in rows):
                raise RuntimeError("Dry-run input failed")
            continue
        delta = [r["strict_em"]-r["baseline"]["strict_em"] for r in rows]
        go = sum(delta)>0 and all(r["status"]=="ok" for r in rows)
        summary = dict(gain=delta.count(1),loss=delta.count(-1),passed=go,
                       same=sum(r["same_context"] for r in rows),
                       calls=sum(r["calls"][0]["sent"] for r in rows))
        for key in ("strict_em","practical_em","numeric_correct"):
            summary[key]=[sum(r["baseline"][key] for r in rows),sum(r[key] for r in rows)]
        summaries.append(summary)
        save(folder/"summary.json",summary)
        print(summary,flush=True)
        if not go:
            break
    save(root/"summary.json",dict(dry=args.dry_run,batches=summaries,complete=True))


if __name__=="__main__":
    main()
