"""Dev-only role retrieval. No packing, generation or scoring."""
import argparse
import json
import math
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp_plan_v8"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import sources as src
from eval_retrieval import OkapiBM25
from rag_pipeline import rrf_fuse
from retrieval import model_versions

ROLES = {
    "outcome": "outcome results mean SD SE events effect",
    "denominator": "number analyzed completed available excluded missing dropout follow-up",
    "unit": "unit of analysis per patient eye tooth site quadrant observations averaged",
    "design": "randomized allocation paired contralateral split-mouth parallel groups",
    "time": "assessment visit baseline endpoint follow-up duration",
}


def queries(case):
    # Explicit allowlist: no answers, adjudications or design metadata.
    pairs = [pair for pair in (("intervention", "comparator"), ("arm_1_name", "arm_2_name"))
             if all(key in case for key in pair)]
    if len(pairs) != 1:
        raise ValueError("Expected one unambiguous arm schema")
    a, b = pairs[0]
    outcome = case["outcome"] or ""
    when = case.get("timepoint") or ""
    arms = f"{case[a] or ''} {case[b] or ''}"
    terms = dict(outcome=f"{outcome} {when} {arms}",
                 denominator=f"{when} {arms} {outcome}",
                 unit=f"{outcome} {arms}", design=arms,
                 time=f"{when} {outcome} {arms}")
    return {k: " ".join((v + " " + terms[k]).split()) for k, v in ROLES.items()}


def ordered(scores):
    if not all(math.isfinite(x) for x in scores.values()):
        raise ValueError("Non-finite ranking score")
    return sorted(scores, key=lambda k: (-scores[k], k))


def fuse(lists):
    active = [ls for ls in lists if ls]
    if not active:
        return {}
    return rrf_fuse([(1 / len(active), ls) for ls in active], k=60)


def retrieve(chunks, case, top_k, pool, backend, models=None):
    if not len(ROLES) <= top_k <= pool or backend not in ("bm25", "medcpt", "hybrid"):
        raise ValueError("Expected a supported backend and role count <= top_k <= pool")
    index = {c.chunk_id: c for c in chunks}
    if not chunks or len(index) != len(chunks):
        raise ValueError("Empty paper or duplicate chunk IDs")
    qs = queries(case)
    bm = OkapiBM25(chunks) if backend != "medcpt" else None
    if backend != "bm25":
        if not isinstance(models, tuple) or len(models) != 2 or any(m is None for m in models):
            raise ValueError("Expected an encoder and reranker")
        encoder, cross = models
        docs = encoder.encode_docs([c.search_text for c in chunks])
        vectors = encoder.encode_queries(list(qs.values()))
    ranked = {}
    for i, (role, query) in enumerate(qs.items()):
        lexical = bm.score(query) if bm else {}
        positive = [k for k in ordered(lexical) if lexical[k] > 0]
        dense = {}
        if backend != "bm25":
            dense = dict(zip(index, map(float, docs @ vectors[i]), strict=True))
            initial = dense if not bm else fuse([positive, ordered(dense)])
            candidates = ordered(initial)[:pool]
            ce = cross.score_pairs(query, [index[k].search_text for k in candidates])
            scores = dict(zip(candidates, map(float, ce), strict=True))
        else:
            scores = {k: lexical[k] for k in positive[:pool]}
        ranked[role] = [{"id": k, "score": scores[k], "bm25": lexical.get(k),
                         "dense": dense.get(k)} for k in ordered(scores)]
    lists = [[r["id"] for r in rows] for rows in ranked.values()]
    combined = fuse(lists)
    # One best hit per non-empty role. A shared first choice occupies one slot.
    leaders = {ls[0] for ls in lists if ls}
    order = ordered(combined)
    remaining = max(0, top_k - len(leaders))
    selected = leaders.union([k for k in order if k not in leaders][:remaining])
    hits = []
    for k in order:
        if k in selected:
            ch = index[k]
            hits.append(dict(id=k, rrf=combined[k], kind=ch.kind, node_ids=ch.node_ids,
                             order=ch.order_index, text=ch.payload_text,
                             ranks={r: ls.index(k)+1 for r, ls in zip(qs, lists) if k in ls}))
    return dict(queries=qs, rankings=ranked, hits=hits,
                empty_roles=[k for k in qs if not ranked[k]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="BM25 only, no weights")
    mode.add_argument("--search", action="store_true", help="Search only, no LLM")
    parser.add_argument("--benchmark", choices=("icg", "yun", "both"), default="icg")
    parser.add_argument("--backend", choices=("bm25", "medcpt", "hybrid"), default="bm25")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--pool", type=int, default=20)
    args = parser.parse_args()
    if args.dry_run and args.backend != "bm25":
        parser.error("Dry run supports BM25 only")
    if not len(ROLES) <= args.top_k <= args.pool:
        parser.error(f"Require {len(ROLES)} <= top-k <= pool")
    dev = src.load_dev()
    if set(dev) != {"yun", "icg"} or len(dev["yun"]) != 66 or len(dev["icg"]) != 54:
        raise ValueError("Unexpected Dev cohorts")
    models, versions = None, {}
    if args.backend != "bm25":
        from eval_dense_rerank import MedCPTBiEncoder, MedCPTReranker
        versions = model_versions("R3", False)
        models = MedCPTBiEncoder("cpu"), MedCPTReranker("cpu")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    prefix = "dry" if args.dry_run else "search"
    folder = src.ROOT / "05_outputs" / "exp7_retrieval" / f"{prefix}_{stamp}_{uuid.uuid4().hex[:8]}"
    folder.mkdir(parents=True, exist_ok=False)
    def save(name, obj):
        (folder / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    save("config.json", dict(args=vars(args), roles=ROLES, code_sha256=src.sha(Path(__file__).read_bytes()),
                             models=versions, rrf_k=60, role_weights="equal", selection="top1 per role then RRF"))
    totals = {}
    with (folder / "retrieval.jsonl").open("x", encoding="utf8") as out:
        for bench, cases in dev.items():
            if args.benchmark not in ("both", bench):
                continue
            missing = {r: 0 for r in ROLES}
            count = 0
            for qid, case in cases.items():
                paper = src.load_paper(bench, case)
                bundle = src.icg.chunk_paper_v2(paper.doc, paper.roles, include_figures=True)
                result = retrieve(bundle.chunks, case, args.top_k, args.pool, args.backend, models)
                result.update(benchmark=bench, question_id=qid, pmcid=case["pmcid"],
                              xml_sha256=paper.xml_sha256, chunk_count=len(bundle.chunks))
                out.write(src.compact(result) + "\n")
                count += len(result["hits"])
                for role in result["empty_roles"]:
                    missing[role] += 1
            totals[bench] = dict(questions=len(cases), returned_chunks=count, empty_queries=missing)
    save("summary.json", dict(complete=True, results=totals, llm_calls=0))
    print(folder, totals)


if __name__ == "__main__":
    main()
