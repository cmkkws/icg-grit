"""Prepare ordered ICG_TRAIN54 and ICG_TEST70 manifests and full-text Markdown (P0) inputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
REPRO = HERE.parents[0]
PROJECT = REPRO.parent
LINKER_DIR = REPRO / "evidence-linker-v1"
FROZEN_RAG_DIR = REPRO / "attribution-eval-v1"
for _p in (str(LINKER_DIR), str(FROZEN_RAG_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from canonical_normalizer import canonicalize_document  # noqa: E402
from icg_v7_adapter import DEFAULT_DEV_JSON, DEFAULT_LOCKED_JSON, load_icg_split  # noqa: E402
from icg_v7_schema import build_icg_v2_messages, build_icg_v2_schema  # noqa: E402

PLAN = PROJECT / "05_outputs" / "comparison-plan-20261218" / "question_ids.csv"
TRAIN, TEST = "ICG_TRAIN54", "ICG_TEST70"


def _verify_against_plan(cohort_name: str, records: list[dict[str, Any]], plan_path: Path) -> list[dict[str, Any]]:
    with plan_path.open(encoding="utf-8-sig", newline="") as f:
        entries = [r for r in csv.DictReader(f) if r["cohort"] == cohort_name]
    by_qid = {r["question_id"]: r for r in records}
    ordered: list[dict[str, Any]] = []
    if len(entries) != len(records):
        raise ValueError(f"{cohort_name}: plan has {len(entries)} rows, split has {len(records)}")
    for idx, entry in enumerate(entries, 1):
        qid = entry["question_id"]
        rec = by_qid.get(qid)
        if rec is None:
            raise ValueError(f"{cohort_name}: missing {qid} in split")
        pmcid = f"PMC{rec['pmcid']}" if not str(rec["pmcid"]).startswith("PMC") else str(rec["pmcid"])
        if entry["order"] != str(idx) or entry["pmcid"] != pmcid:
            raise ValueError(f"{cohort_name}: mismatch at order={idx} ({entry} vs {pmcid})")
        ordered.append(rec)
    return ordered


def load_icg_cohorts(plan_path: Path = PLAN) -> dict[str, list[dict[str, Any]]]:
    dev_data = load_icg_split(DEFAULT_DEV_JSON, allow_locked_70_oneshot=False)
    locked_data = load_icg_split(DEFAULT_LOCKED_JSON, allow_locked_70_oneshot=True)
    return {
        TRAIN: _verify_against_plan(TRAIN, dev_data["records"], plan_path),
        TEST: _verify_against_plan(TEST, locked_data["records"], plan_path),
    }


def render_icg_fulltext_sections(record: dict[str, Any]) -> list[tuple[str, str]]:
    """Render full-text ICG XML (excluding back/references) as ordered (section_title, markdown) blocks."""
    from icg_v7_adapter import parse_yun_xml_preserving_tables

    xml_path = PROJECT / record["xml_relpath"]
    raw_xml = xml_path.read_text(encoding="utf-8", errors="replace")
    parsed_doc, roles = parse_yun_xml_preserving_tables(
        raw_xml,
        str(record["pmcid"]),
        separate_table_footnotes=True,
        preserve_figures=True,
    )
    doc = canonicalize_document(parsed_doc, body_roles=roles, include_figures=True)
    sections: list[tuple[str, str]] = []
    if doc.get("title"):
        sections.append(("Title", f"# {doc['title']}"))
    for p in doc.get("paragraphs") or ():
        sec_path = p.get("section_path") or ()
        sec = sec_path[-1] if sec_path else p.get("section_role")
        txt = (p.get("text") or "").strip()
        if txt:
            sections.append((str(sec or "Body"), txt))
    for tbl in doc.get("tables") or ():
        lbl = getattr(tbl, "label", "") or getattr(tbl, "table_wrap_id", "") or "Table"
        cap = getattr(tbl, "caption", "") or ""
        lines = [f"### {lbl}: {cap}".strip(": ")]
        nrows = getattr(tbl, "row_count", 0) or 0
        ncols = getattr(tbl, "col_count", 0) or 0
        cell_map = getattr(tbl, "cell_by_rc", {}) or {}
        for r_idx in range(nrows):
            cells = []
            for c_idx in range(ncols):
                cobj = cell_map.get((r_idx, c_idx))
                val = getattr(cobj, "text", "") if cobj is not None else ""
                cells.append(str(val or "").replace("|", "\\|").replace("\n", " ").strip())
            lines.append("| " + " | ".join(cells) + " |")
            if r_idx == 0 and ncols > 0:
                lines.append("| " + " | ".join("---" for _ in cells) + " |")
        notes = getattr(tbl, "notes", None) or []
        if notes:
            note_texts = [getattr(n, "text", str(n)) for n in notes]
            lines.append("Footnotes: " + " ; ".join(t for t in note_texts if t))
        sections.append(("Table", "\n".join(lines)))
    for fig in doc.get("figures") or ():
        cap = (fig.get("caption") or "").strip()
        if cap:
            lbl = fig.get("label") or "Figure"
            sections.append(("Figure", f"[{lbl}] {cap}"))
    return sections


def prepare(out: Path | None = None) -> dict[str, Any]:
    cohorts = load_icg_cohorts()
    first = cohorts[TRAIN][0]
    manifest: dict[str, Any] = {
        "plan_sha256": hashlib.sha256(PLAN.read_bytes()).hexdigest(),
        "schema_sample_keys": list(
            build_icg_v2_schema(first["arm_1_name"], first["arm_2_name"], first["required_statistics"], input_format="plain_md").keys()
        ),
    }
    for name, recs in cohorts.items():
        xml_ok = sum(1 for r in recs if (PROJECT / r["xml_relpath"]).is_file())
        manifest[name] = {
            "questions": len(recs),
            "papers": len({str(r["pmid"]) for r in recs}),
            "xml_existing": xml_ok,
        }
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            rows = []
            for order, r in enumerate(recs, 1):
                rows.append({
                    "cohort": name,
                    "order": order,
                    "question_id": r["question_id"],
                    "pmid": r["pmid"],
                    "pmcid": r["pmcid"],
                    "design": r["design"],
                    "domain": r["domain"],
                    "xml_relpath": r["xml_relpath"],
                    "arm_1_name": r["arm_1_name"],
                    "arm_2_name": r["arm_2_name"],
                    "required_statistics": r["required_statistics"],
                    "outcome": r["outcome"],
                    "timepoint": r.get("timepoint"),
                })
            (out / f"{name}_meta.json").write_text(
                json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
    if out is not None:
        (out / "icg_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write ordered ICG metadata (without gold)")
    args = parser.parse_args()
    print(json.dumps(prepare(args.out), indent=2, ensure_ascii=False))
