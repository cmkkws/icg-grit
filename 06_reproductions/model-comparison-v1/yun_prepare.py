"""Offline Yun cohort, full-text prompt preparation and optional scorer smoke test."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

REPRO = Path(__file__).resolve().parents[1]
PLAN = REPRO.parent / "05_outputs/comparison-plan-20261218/question_ids.csv"
YUN = REPRO / "yun-2024"
DATA = YUN / "upstream/evaluation/data"
SOURCE = DATA / "annotated_rct_dataset.json"
PYTHON = YUN / ".venv/Scripts/python.exe"
DEV, TEST = "Yun_DEV43", "Yun_TEST200"
QUOTAS = {("binary", "TRUE"): 36, ("binary", "FALSE"): 16,
          ("continuous", "TRUE"): 99, ("continuous", "FALSE"): 49}


def selection_key(row):
    return hashlib.sha256(f"20261218|{row['id']}".encode()).digest()


def select_cases(plan=PLAN, source=SOURCE):
    raw = json.loads(source.read_text(encoding="utf-8"))
    dev = [r for r in raw if r["split"] == "DEV"]
    test = [r for r in raw if r["split"] == "TEST"]
    if (len(dev), len(test), len(raw), len({r["id"] for r in raw})) != (43, 656, 699, 699):
        raise ValueError("Unexpected Yun source split or duplicate ID")
    if {r["pmcid"] for r in dev} & {r["pmcid"] for r in test}:
        raise ValueError("Yun DEV/TEST PMCID overlap")
    selected = []
    for stratum, count in QUOTAS.items():
        pool = [r for r in test if (r["outcome_type"], r["is_relevant_data_in_table"]) == stratum]
        if len(pool) < count:
            raise ValueError(f"Insufficient Yun questions for {stratum}")
        selected.extend(sorted(pool, key=selection_key)[:count])
    with plan.open(encoding="utf-8-sig", newline="") as stream:
        records = [r for r in csv.DictReader(stream) if r["cohort"].startswith("Yun")]
    if len(records) != 243:
        raise ValueError("Expected 243 Yun questions")
    result = {}
    for cohort, rows, papers in [(DEV, dev, 10), (TEST, selected, 93)]:
        entries = [r for r in records if r["cohort"] == cohort]
        if len({r["pmcid"] for r in rows}) != papers:
            raise ValueError(f"Unexpected paper count for {cohort}")
        cases = {}
        for index, (entry, row) in enumerate(zip(entries, sorted(rows, key=selection_key), strict=True), 1):
            if (entry["order"], entry["question_id"], entry["pmcid"]) != (
                str(index), str(row["id"]), f"PMC{row['pmcid']}"
            ):
                raise ValueError(f"Plan mismatch at {cohort} question {index}")
            sid = f"{row['outcome_type'][0].upper()}_{row['id']}"
            cases[sid] = dict(sample_id=sid, id=str(row["id"]), pmcid=str(row["pmcid"]),
                              task=row["outcome_type"] + "_outcomes", row=row)
        result[cohort] = cases
    return result


def prepare(cohorts, out, check_scorer):
    sys.path[:0] = [str(YUN / "upstream/evaluation"),
                    str(REPRO / "attribution-eval-v1/yun-reproduction"),
                    str(REPRO / "evidence-linker-v1")]
    from templates import DatasetTemplates
    from eval_yun66 import FIELDS, build_yun_messages, build_yun_schema

    templates = {task: DatasetTemplates(task + "/gpt")["yaml"] for task in FIELDS}
    manifest = {"source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                "plan_sha256": hashlib.sha256(PLAN.read_bytes()).hexdigest(),
                "scorer_checked": False}
    files = {}
    for cohort, cases in cohorts.items():
        lines = []
        for order, case in enumerate(cases.values(), 1):
            pmcid = "PMC" + case["pmcid"]
            markdown = (DATA / "no_attributes_markdown_files" / f"{pmcid}.md").read_text(encoding="utf-8")
            question = {key: case["row"][key] for key in ("intervention", "comparator", "outcome")}
            if not markdown.strip() or not all(str(v or "").strip() for v in question.values()):
                raise ValueError(f"Incomplete Yun input for {case['sample_id']}")
            task = case["task"]
            messages = build_yun_messages({"task": task, **question}, markdown)
            item = dict(cohort=cohort, order=order, question_id=case["id"], pmcid=pmcid,
                        sample_id=case["sample_id"], task=task, **question, markdown=markdown,
                        messages=messages, schema=build_yun_schema(task))
            if cohort == DEV:
                prompt = templates[task].apply({**question, "abstract_and_results": markdown})
                if markdown not in prompt:
                    raise ValueError(f"Incomplete original prompt for {pmcid}")
                item["original_messages"] = [messages[0], {"role": "user", "content": prompt}]
            lines.append(json.dumps(item, ensure_ascii=False) + "\n")
        files[cohort] = "".join(lines).encode("utf-8")
        manifest[cohort] = {"questions": len(cases), "papers": len({c["pmcid"] for c in cases.values()}),
                            "sha256": hashlib.sha256(files[cohort]).hexdigest()}
    if check_scorer:
        check_dev_scorer(cohorts[DEV])
        manifest["scorer_checked"] = True
    if out:
        out.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            (out / f"{name}.jsonl").write_bytes(data)
        (out / "yun_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def check_dev_scorer(cases):
    from eval_yun66 import json_to_yun_yaml, score_yun_outputs
    from eval_yun66_linked import compute_direct_json_eval

    preds = {sid: {"parsed": {}, "yaml_output": json_to_yun_yaml({}, c["task"])}
             for sid, c in cases.items()}
    with tempfile.TemporaryDirectory() as tmp:
        official = score_yun_outputs(cases, preds, Path(tmp))["per_case"]
        direct = compute_direct_json_eval(cases, preds, official)["per_case"]
    if official.keys() != cases.keys() or direct.keys() != cases.keys():
        raise ValueError("Scorer lost Yun DEV cases")


if __name__ == "__main__":
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    if not PYTHON.samefile(sys.executable):
        sys.exit(subprocess.call([str(PYTHON), "-B", "-X", "utf8", __file__, *sys.argv[1:]]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write ordered JSONL inputs and manifest")
    parser.add_argument("--check-scorer", action="store_true", help="Run synthetic DEV predictions only")
    args = parser.parse_args()
    print(json.dumps(prepare(select_cases(), args.out, args.check_scorer), indent=2))
