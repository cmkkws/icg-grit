"""Preprocess ICG_Benchmark_v7_Final.xlsx into frozen Dev-54 / Locked-70 JSON splits.

Reads the annotated v7 Excel workbook (`통합_간편검수`, `문항`, `배정목록_140편`)
and cross-checks against `icg-evaluation-candidate-lock.json`, `yun-2024`,
`parsed-dev-93`, and `02_articles/raw_xml/` JATS XMLs.

Strict rules:
- Never mutates the source workbook or any frozen directory.
- Never silently alters Gold cells; logs every hygiene warning transparently.
- Separates `icg_dev_54.json` (development/tuning/C-2-Dev) and `icg_locked_70.json`
  (one-shot frozen final evaluation) physically with SHA-256 digests.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import openpyxl

LINKER_DIR = Path(__file__).resolve().parent
PROJECT_DIR = LINKER_DIR.parents[1]

DEFAULT_WORKBOOK = PROJECT_DIR / "05_outputs" / "icg-new140-source-slots-20261203" / "ICG_Benchmark_v7_Final.xlsx"
DEFAULT_LOCK_FILE = LINKER_DIR / "results" / "quote-repair-offline-v2" / "icg-evaluation-candidate-lock.json"
DEFAULT_XML_ROOT = PROJECT_DIR / "02_articles" / "raw_xml"
DEFAULT_YUN_JSON = PROJECT_DIR / "06_reproductions" / "yun-2024" / "upstream" / "evaluation" / "data" / "annotated_rct_dataset.json"
DEFAULT_PARSED_DEV93_DIR = PROJECT_DIR / "05_outputs" / "02_논문파싱_및_구조화" / "papers"
DEFAULT_OUT_DIR = PROJECT_DIR / "05_outputs" / "icg-v7-benchmark-20261214"

ITEM_TO_STAT: dict[str, str] = {
    "평균": "mean",
    "SD": "standard_deviation",
    "SE": "standard_error",
    "분석 N": "analysis_denominator",
    "배정 N": "allocation_denominator",
    "중앙값": "median",
    "사건수": "events",
    "비율(%)": "proportion_percent",
}

STATUS_TO_CANON: dict[str, str] = {
    "보고": "reported",
    "미보고": "not_reported",
    "판정불가": "indeterminate",
    "해당없음": "not_applicable",
}

AGG_TO_CANON: dict[str, str] = {
    "환자": "patient",
    "안구": "eye",
    "치아": "tooth",
    "부위": "site",
    "사분면": "quadrant",
    "기타": "other",
    "불명": "unknown",
}

DESIGN_TO_CANON: dict[str, dict[str, Any]] = {
    "치과 분할구강": {"domain": "dentistry", "design": "split_mouth", "within_person_paired": True},
    "안과 양안 비교": {"domain": "ophthalmology", "design": "paired_eye", "within_person_paired": True},
    "치과 평행군": {"domain": "dentistry", "design": "parallel_dentistry", "within_person_paired": False},
    "안과 평행군": {"domain": "ophthalmology", "design": "parallel_ophthalmology", "within_person_paired": False},
}

TRIAL_REG_RE = re.compile(
    r"\b(?:NCT\s*\d{8}|ISRCTN\s*\d{8}|ACTRN\s*\d{14}|ChiCTR[-\s]*[A-Z0-9-]{6,}|DRKS\s*\d{8}|"
    r"IRCT\s*\d{10,}[A-Z0-9]*|CTRI/\d{4}/\d+/\d+|UMIN\s*\d{9}|JPRN-[A-Z0-9]+|KCT\s*\d{7}|"
    r"NL\d{4,}|NTR\s*\d{4,}|EudraCT\s*\d{4}-\d{6}-\d{2}|TCTR\s*\d{11}|RBR-[a-z0-9]{6,}|"
    r"SLCTR/\d{4}/\d+|PACTR\s*\d{15}|ReBec\s*[A-Z0-9-]+)\b",
    re.I,
)
_REF_BACK_RE = re.compile(r"<(?:ref-list|back)\b[^>]*>.*?</(?:ref-list|back)>", re.I | re.S)
_XML_PMID_RE = re.compile(r"<article-id\b[^>]*pub-id-type=[\"']pmid[\"'][^>]*>\s*(\d+)\s*</article-id>", re.I)
_XML_PMCID_RE = re.compile(r"<article-id\b[^>]*pub-id-type=[\"'](?:pmc|pmcid)[\"'][^>]*>\s*(PMC)?(\d+)\s*</article-id>", re.I)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def parse_numeric_value(raw: Any) -> tuple[float | int | None, str | None]:
    if raw is None or isinstance(raw, bool):
        return None, None
    text = str(raw).strip().replace("−", "-").replace(",", "")
    if not text:
        return None, None
    try:
        dec = Decimal(text)
    except InvalidOperation:
        return None, text
    if not dec.is_finite():
        return None, text
    # Keep exact string form + clean int/float numeric value
    if dec == dec.to_integral_value() and "." not in text and "e" not in text.lower():
        return int(dec), text
    return float(dec), text


def index_xml_files(xml_root: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    if not xml_root.exists():
        raise FileNotFoundError(f"XML root directory not found: {xml_root}")
    pmid_candidates: dict[str, list[Path]] = defaultdict(list)
    pmcid_candidates: dict[str, list[Path]] = defaultdict(list)
    for x in sorted(xml_root.rglob("*.xml")):
        m = re.search(r"PMID(\d+)", x.name, re.I)
        pmid_key = m.group(1) if m else (x.stem if x.stem.isdigit() else None)
        if pmid_key:
            pmid_candidates[pmid_key].append(x)
        m2 = re.search(r"(PMC\d+)", x.name, re.I)
        if m2:
            pmcid_candidates[m2.group(1).upper()].append(x)

    by_pmid: dict[str, Path] = {}
    for k, paths in pmid_candidates.items():
        if len(paths) > 1:
            raise RuntimeError(f"Duplicate XML for PMID {k}: {paths}")
        by_pmid[k] = paths[0]

    by_pmcid: dict[str, Path] = {}
    for k, paths in pmcid_candidates.items():
        if len(paths) == 1:
            by_pmcid[k] = paths[0]
        else:
            # Allow ONLY the known canonical PMC<id>.xml + PMC<id>-pmc.xml mirror pair in the same folder
            names = {p.name.upper() for p in paths}
            parents = {p.parent for p in paths}
            canonical = f"{k}.XML"
            mirror = f"{k}-PMC.XML"
            if len(paths) == 2 and len(parents) == 1 and names == {canonical, mirror}:
                by_pmcid[k] = next(p for p in paths if p.name.upper() == canonical)
            else:
                raise RuntimeError(f"Ambiguous duplicate XML for PMCID {k}: {paths}")
    return by_pmid, by_pmcid


def verify_xml_identity(xml_path: Path, expected_pmid: str, expected_pmcid: str) -> None:
    """Confirm embedded JATS article-id metadata does not conflict with expected PMID/PMCID."""
    head = xml_path.read_text(encoding="utf-8", errors="ignore")[:25_000]
    m_pmid = _XML_PMID_RE.search(head)
    if m_pmid and m_pmid.group(1) != expected_pmid:
        raise RuntimeError(f"XML PMID mismatch in {xml_path}: expected {expected_pmid}, found {m_pmid.group(1)}")
    m_pmc = _XML_PMCID_RE.search(head)
    if m_pmc and expected_pmcid:
        found_pmc = f"PMC{m_pmc.group(2)}"
        if found_pmc != expected_pmcid.upper():
            raise RuntimeError(f"XML PMCID mismatch in {xml_path}: expected {expected_pmcid}, found {found_pmc}")


def extract_trial_registrations(xml_path: Path) -> list[str]:
    """Extract normalized trial registration IDs excluding <ref-list>/<back> citations."""
    txt = xml_path.read_text(encoding="utf-8", errors="ignore")
    body_only = _REF_BACK_RE.sub(" ", txt)
    found: set[str] = set()
    for raw in TRIAL_REG_RE.findall(body_only):
        norm = re.sub(r"\s+", "", raw.upper())
        # Normalize ChiCTR hyphens consistently
        if norm.startswith("CHICTR"):
            norm = "CHICTR-" + norm[6:].lstrip("-")
        found.add(norm)
    return sorted(found)


def parse_binary_flag(raw: Any) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(f"Expected 0/1 flag, got bool {raw!r}")
    text = str(raw).strip()
    if text == "":
        return None
    if text in ("0", "0.0"):
        return 0
    if text in ("1", "1.0"):
        return 1
    raise ValueError(f"Expected exact 0/1 binary flag, got {raw!r}")


def build_v7_splits(
    workbook_path: Path = DEFAULT_WORKBOOK,
    lock_path: Path = DEFAULT_LOCK_FILE,
    xml_root: Path = DEFAULT_XML_ROOT,
    yun_json_path: Path = DEFAULT_YUN_JSON,
    parsed_dev93_dir: Path = DEFAULT_PARSED_DEV93_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    force_overwrite: bool = False,
    expected_locked_candidates: int = 80,
) -> dict[str, Any]:
    # Fail-closed validation of ALL external audit inputs
    for label, path in (
        ("source workbook", workbook_path),
        ("lock file", lock_path),
        ("Yun dataset", yun_json_path),
        ("parsed-dev-93 directory", parsed_dev93_dir),
    ):
        if not path.exists():
            raise FileNotFoundError(f"Required {label} not found: {path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    dev_path = out_dir / "icg_dev_54.json"
    locked_path = out_dir / "icg_locked_70.json"
    excl_path = out_dir / "icg_excluded_16.json"
    manifest_path = out_dir / "cohort_manifest.json"
    if not force_overwrite and any(p.exists() for p in (dev_path, locked_path, excl_path, manifest_path)):
        raise FileExistsError(
            f"Refusing to overwrite existing frozen split artifacts in {out_dir}. "
            "Pass --force-overwrite explicitly only when intentionally rebuilding splits."
        )

    wb = openpyxl.load_workbook(workbook_path, data_only=True)
    lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
    locked_pmids = {str(x).strip() for x in lock_data["pmids"] if str(x).strip()}
    if expected_locked_candidates and len(locked_pmids) != expected_locked_candidates:
        raise RuntimeError(
            f"Lock candidate count mismatch: expected {expected_locked_candidates}, got {len(locked_pmids)}"
        )

    # External overlap sets (mandatory non-empty)
    yun_pmcids: set[str] = set()
    for rec in json.loads(yun_json_path.read_text(encoding="utf-8")):
        pc = str(rec.get("pmcid") or "").strip().upper()
        if pc:
            yun_pmcids.add(pc if pc.startswith("PMC") else f"PMC{pc}")
    if not yun_pmcids:
        raise RuntimeError(f"Yun dataset yielded 0 PMCIDs: {yun_json_path}")

    parsed_dev93_pmids: set[str] = set()
    for f in parsed_dev93_dir.glob("PMID*.json"):
        m = re.match(r"PMID(\d+)", f.stem)
        if m:
            parsed_dev93_pmids.add(m.group(1))
    if not parsed_dev93_pmids:
        raise RuntimeError(f"parsed-dev-93 directory yielded 0 PMIDs: {parsed_dev93_dir}")

    xml_by_pmid, xml_by_pmcid = index_xml_files(xml_root)

    # 1. Read 배정목록_140편
    ws_a = wb["배정목록_140편"]
    assign_by_pmid: dict[str, dict[str, Any]] = {}
    for r in range(2, ws_a.max_row + 1):
        pmid = str(ws_a.cell(r, 3).value or "").strip()
        if not pmid:
            continue
        assign_by_pmid[pmid] = {
            "seq": ws_a.cell(r, 1).value,
            "orig_split": str(ws_a.cell(r, 2).value or "").strip(),
            "pmid": pmid,
            "pmcid": str(ws_a.cell(r, 4).value or "").strip().upper(),
            "design_ko": str(ws_a.cell(r, 5).value or "").strip(),
            "orig_status": str(ws_a.cell(r, 8).value or "").strip(),
            "question_id": str(ws_a.cell(r, 9).value or "").strip(),
            "expected_slots": ws_a.cell(r, 10).value,
            "hold_reason": str(ws_a.cell(r, 11).value or "").strip(),
            "url": str(ws_a.cell(r, 12).value or "").strip(),
            "title": str(ws_a.cell(r, 13).value or "").strip(),
            "in_lock_80": pmid in locked_pmids,
        }

    # 2. Read 문항 sheet
    ws_q = wb["문항"]
    q_meta_by_qid: dict[str, dict[str, Any]] = {}
    for r in range(2, ws_q.max_row + 1):
        qid = str(ws_q.cell(r, 1).value or "").strip()
        if not qid:
            continue
        q_meta_by_qid[qid] = {
            "question_id": qid,
            "paper_label": str(ws_q.cell(r, 2).value or "").strip(),
            "design_ko": str(ws_q.cell(r, 4).value or "").strip(),
            "url": str(ws_q.cell(r, 5).value or "").strip(),
            "question_text": str(ws_q.cell(r, 6).value or "").strip(),
            "target_fields_raw": str(ws_q.cell(r, 8).value or "").strip(),
        }

    # 3. Read 통합_간편검수 and group rows by question_id
    ws_s = wb["통합_간편검수"]
    rows_by_qid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    q_header_meta: dict[str, dict[str, Any]] = {}
    q_order: list[str] = []
    seen_value_ids: set[str] = set()

    for r in range(2, ws_s.max_row + 1):
        vid = str(ws_s.cell(r, 1).value or "").strip()
        if not vid:
            continue
        if vid in seen_value_ids:
            raise ValueError(f"Duplicate value_id at row {r}: {vid!r}")
        seen_value_ids.add(vid)
        m = re.match(r"^(PMID(\d+)_Q\d+)_V(\d+)$", vid)
        if not m:
            raise ValueError(f"Malformed value_id at row {r}: {vid!r}")
        qid, pmid, vnum = m.group(1), m.group(2), int(m.group(3))
        if qid not in q_header_meta:
            q_order.append(qid)
            q_header_meta[qid] = {
                "pmid": pmid,
                "paper_link_label": str(ws_s.cell(r, 2).value or "").strip(),
                "outcome": str(ws_s.cell(r, 3).value or "").strip(),
                "timepoint": str(ws_s.cell(r, 4).value or "").strip(),
                "review_mode": str(ws_s.cell(r, 14).value or "").strip(),
                "first_row_memo": str(ws_s.cell(r, 15).value or "").strip(),
            }
        rows_by_qid[qid].append({
            "row_num": r,
            "value_id": vid,
            "vnum": vnum,
            "arm": str(ws_s.cell(r, 5).value or "").strip(),
            "item_ko": str(ws_s.cell(r, 6).value or "").strip(),
            "raw_value": ws_s.cell(r, 7).value,
            "status_ko": str(ws_s.cell(r, 8).value or "").strip(),
            "agg_ko": str(ws_s.cell(r, 9).value or "").strip(),
            "meas_unit_raw": str(ws_s.cell(r, 10).value or "").strip(),
            "src_text": parse_binary_flag(ws_s.cell(r, 11).value),
            "src_table": parse_binary_flag(ws_s.cell(r, 12).value),
            "src_figure": parse_binary_flag(ws_s.cell(r, 13).value),
            "memo": str(ws_s.cell(r, 15).value or "").strip(),
        })

    dev_records: list[dict[str, Any]] = []
    locked_records: list[dict[str, Any]] = []
    excluded_records: list[dict[str, Any]] = []
    hygiene_warnings: list[dict[str, Any]] = []
    trial_reg_index: dict[str, list[dict[str, str]]] = defaultdict(list)

    # Track 0-slot ineligible papers from 배정목록_140편
    pmids_in_sheet = {q_header_meta[q]["pmid"] for q in q_order}
    for pmid, ainfo in sorted(assign_by_pmid.items()):
        if pmid not in pmids_in_sheet:
            excluded_records.append({
                "pmid": pmid,
                "pmcid": ainfo["pmcid"],
                "question_id": ainfo["question_id"],
                "cohort_origin": "locked_80_candidate" if ainfo["in_lock_80"] else "dev_60_candidate",
                "design_ko": ainfo["design_ko"],
                "exclusion_type": "zero_slot_ineligible",
                "reason": ainfo["hold_reason"] or ainfo["orig_status"],
            })

    # Convert each question in 통합_간편검수
    for qid in q_order:
        hmeta = q_header_meta[qid]
        pmid = hmeta["pmid"]
        ainfo = assign_by_pmid[pmid]
        qmeta = q_meta_by_qid[qid]
        cohort_key = "locked_70" if ainfo["in_lock_80"] else "dev_54"

        if hmeta["review_mode"] == "보류/제외":
            memos = [x["memo"] for x in rows_by_qid[qid] if x["memo"]]
            excluded_records.append({
                "pmid": pmid,
                "pmcid": ainfo["pmcid"],
                "question_id": qid,
                "cohort_origin": "locked_80_candidate" if ainfo["in_lock_80"] else "dev_60_candidate",
                "design_ko": ainfo["design_ko"],
                "exclusion_type": "review_excluded_hold",
                "reason": " | ".join(dict.fromkeys(memos)) or ainfo["hold_reason"] or "보류/제외",
            })
            continue

        # Locate XML & verify identity + SHA-256
        xml_path = xml_by_pmid.get(pmid) or xml_by_pmcid.get(ainfo["pmcid"])
        if not xml_path or not xml_path.exists():
            raise FileNotFoundError(f"Missing XML for {pmid} ({ainfo['pmcid']})")
        verify_xml_identity(xml_path, pmid, ainfo["pmcid"])
        xml_rel = xml_path.relative_to(PROJECT_DIR).as_posix() if xml_path.is_relative_to(PROJECT_DIR) else str(xml_path)
        xml_sha = sha256_file(xml_path)
        regs = extract_trial_registrations(xml_path)
        for rg in regs:
            trial_reg_index[rg].append({"cohort": cohort_key, "pmid": pmid, "pmcid": ainfo["pmcid"]})

        # Group slots by arm preserving deterministic vnum order
        sorted_q_rows = sorted(rows_by_qid[qid], key=lambda x: x["vnum"])
        arm_order: list[str] = []
        slots_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in sorted_q_rows:
            if row["arm"] not in slots_by_arm:
                arm_order.append(row["arm"])
            slots_by_arm[row["arm"]].append(row)

        if len(arm_order) != 2:
            raise ValueError(f"{qid}: expected 2 arms, got {len(arm_order)} ({arm_order})")

        design_info = DESIGN_TO_CANON[ainfo["design_ko"]]

        # Parse per-arm records deterministically
        arms_out: dict[str, dict[str, Any]] = {}
        stats_seq_per_arm: list[tuple[str, ...]] = []

        for arm_idx, arm_name in enumerate(arm_order, 1):
            arm_key = f"arm_{arm_idx}"
            iqr_seen = 0
            value_records: list[dict[str, Any]] = []
            arm_agg_set: set[str] = set()
            arm_meas_unit_candidates: list[dict[str, Any]] = []

            for row in slots_by_arm[arm_name]:
                item_ko = row["item_ko"]
                if item_ko == "IQR/범위":
                    iqr_seen += 1
                    stat = "iqr_lower" if iqr_seen == 1 else "iqr_upper"
                    if iqr_seen > 2:
                        raise ValueError(f"{qid} {arm_name}: >2 IQR/범위 rows")
                else:
                    if item_ko not in ITEM_TO_STAT:
                        raise ValueError(f"{qid}: unknown item {item_ko!r}")
                    stat = ITEM_TO_STAT[item_ko]

                if row["status_ko"] not in STATUS_TO_CANON:
                    raise ValueError(f"{row['value_id']}: invalid value_status {row['status_ko']!r}")
                vstat = STATUS_TO_CANON[row["status_ko"]]

                if row["agg_ko"] not in AGG_TO_CANON:
                    raise ValueError(f"{row['value_id']}: invalid agg_unit {row['agg_ko']!r}")
                agg_canon = AGG_TO_CANON[row["agg_ko"]]
                arm_agg_set.add(agg_canon)

                num_val, raw_num_str = parse_numeric_value(row["raw_value"])
                if vstat == "reported":
                    if num_val is None:
                        raise ValueError(f"{row['value_id']}: reported slot missing numeric value ({row['raw_value']!r})")
                else:
                    if num_val is not None:
                        raise ValueError(f"{row['value_id']}: non-reported slot has value {row['raw_value']!r}")

                # Check source flags hygiene (record warning without mutating gold)
                flags = {
                    "text": row["src_text"],
                    "table": row["src_table"],
                    "figure": row["src_figure"],
                }
                flag_sum = sum(v for v in flags.values() if v is not None)
                if vstat == "reported" and flag_sum == 0:
                    hygiene_warnings.append({
                        "cohort": cohort_key, "value_id": row["value_id"],
                        "warning": "reported_all_source_flags_zero", "flags": flags,
                    })
                if vstat != "reported" and flag_sum > 0:
                    hygiene_warnings.append({
                        "cohort": cohort_key, "value_id": row["value_id"],
                        "warning": "non_reported_has_nonzero_source_flag",
                        "value_status": vstat, "flags": flags,
                    })

                mu_raw = row["meas_unit_raw"]
                if not mu_raw:
                    raise ValueError(f"{row['value_id']}: blank measurement_unit")
                if stat in ("analysis_denominator", "allocation_denominator"):
                    if mu_raw.casefold() not in ("na", "n/a", "not applicable"):
                        raise ValueError(f"{row['value_id']}: denominator row has non-NA measurement_unit {mu_raw!r}")
                    mu_slot = {"status": "not_applicable", "value": None, "raw": mu_raw}
                elif stat == "events":
                    if mu_raw.casefold() not in ("case", "cases", "na", "n/a", "event", "events"):
                        raise ValueError(f"{row['value_id']}: events row has unexpected measurement_unit {mu_raw!r}")
                    mu_slot = {"status": "not_applicable", "value": None, "raw": mu_raw}
                elif mu_raw.casefold() == "not reported":
                    mu_slot = {"status": "not_reported", "value": None, "raw": mu_raw}
                    arm_meas_unit_candidates.append(mu_slot)
                else:
                    mu_slot = {"status": "reported", "value": mu_raw, "raw": mu_raw}
                    arm_meas_unit_candidates.append(mu_slot)

                value_records.append({
                    "value_id": row["value_id"],
                    "statistic": stat,
                    "item_ko": item_ko,
                    "value_status": vstat,
                    "value": num_val,
                    "value_str": raw_num_str,
                    "aggregation_unit": agg_canon,
                    "measurement_unit": mu_slot,
                    "source_flags": flags,
                    "memo": row["memo"] or None,
                })

            if iqr_seen not in (0, 2):
                raise ValueError(f"{qid} {arm_name}: expected 0 or 2 IQR/범위 rows, got {iqr_seen}")
            if iqr_seen == 2:
                by_st = {vr["statistic"]: vr for vr in value_records}
                lo_r, hi_r = by_st["iqr_lower"], by_st["iqr_upper"]
                if (
                    lo_r["value_status"] == "reported"
                    and hi_r["value_status"] == "reported"
                    and Decimal(str(lo_r["value"])) > Decimal(str(hi_r["value"]))
                ):
                    raise ValueError(
                        f"{qid} {arm_name}: reversed IQR bounds lower={lo_r['value']} > upper={hi_r['value']}"
                    )

            if len(arm_agg_set) != 1:
                raise ValueError(f"{qid} {arm_name}: inconsistent agg_units {arm_agg_set}")
            agg_val = next(iter(arm_agg_set))

            # Arm-level measurement_unit (for continuous / proportion metrics; not_applicable for events-only)
            if arm_meas_unit_candidates:
                unique_mu = {(x["status"], x["value"]) for x in arm_meas_unit_candidates}
                if len(unique_mu) != 1:
                    raise ValueError(f"{qid} {arm_name}: inconsistent measurement_units {unique_mu}")
                arm_mu_status, arm_mu_val = next(iter(unique_mu))
                arm_mu = {"status": arm_mu_status, "value": arm_mu_val}
            else:
                arm_mu = {"status": "not_applicable", "value": None}

            stats_seq_per_arm.append(tuple(rec["statistic"] for rec in value_records))
            arms_out[arm_key] = {
                "arm_name": arm_name,
                "aggregation_unit": {"status": "reported", "value": agg_val},
                "measurement_unit": arm_mu,
                "value_records": value_records,
            }

        if stats_seq_per_arm[0] != stats_seq_per_arm[1]:
            raise ValueError(f"{qid}: mismatched statistics between arms: {stats_seq_per_arm}")

        # Verify cross-arm unit consistency
        if arms_out["arm_1"]["aggregation_unit"] != arms_out["arm_2"]["aggregation_unit"]:
            raise ValueError(f"{qid}: cross-arm aggregation_unit mismatch: {arms_out['arm_1']['aggregation_unit']} vs {arms_out['arm_2']['aggregation_unit']}")
        if arms_out["arm_1"]["measurement_unit"] != arms_out["arm_2"]["measurement_unit"]:
            raise ValueError(f"{qid}: cross-arm measurement_unit mismatch: {arms_out['arm_1']['measurement_unit']} vs {arms_out['arm_2']['measurement_unit']}")

        # Verify IQR target_fields order strictly if IQR present
        req_stats = list(stats_seq_per_arm[0])
        if "iqr_lower" in req_stats:
            tf_low = qmeta["target_fields_raw"].casefold()
            lo_idx = tf_low.find("iqr lower")
            hi_idx = tf_low.find("iqr upper")
            if lo_idx < 0 or hi_idx < 0 or lo_idx > hi_idx:
                raise ValueError(
                    f"{qid}: IQR target_fields missing ordered 'IQR lower ... IQR upper': {qmeta['target_fields_raw']!r}"
                )

        # Determine v1 schema compatibility (strictly matching frozen schema_v1.py enums)
        v1_stats_set = {"mean", "standard_deviation", "analysis_denominator", "median", "iqr_lower", "iqr_upper", "events"}
        v1_statuses_set = {"reported", "not_reported", "indeterminate"}
        v1_agg_units_set = {"patient", "eye", "tooth", "site", "quadrant", "other"}
        all_slot_statuses = {rec["value_status"] for a in arms_out.values() for rec in a["value_records"]}
        v1_compatible = (
            set(req_stats).issubset(v1_stats_set)
            and all_slot_statuses.issubset(v1_statuses_set)
            and all(a["measurement_unit"]["status"] in v1_statuses_set for a in arms_out.values())
            and all(
                a["aggregation_unit"]["status"] in v1_statuses_set
                and (a["aggregation_unit"]["value"] is None or a["aggregation_unit"]["value"] in v1_agg_units_set)
                for a in arms_out.values()
            )
        )

        record = {
            "question_id": qid,
            "pmid": pmid,
            "pmcid": ainfo["pmcid"],
            "cohort": cohort_key,
            "design_ko": ainfo["design_ko"],
            **design_info,
            "outcome": hmeta["outcome"],
            "timepoint": hmeta["timepoint"],
            "question_text": qmeta["question_text"],
            "arm_1_name": arm_order[0],
            "arm_2_name": arm_order[1],
            "required_statistics": req_stats,
            "review_mode_label": hmeta["review_mode"],
            "v1_compatible": v1_compatible,
            "xml_relpath": xml_rel,
            "xml_sha256": xml_sha,
            "trial_registrations": regs,
            "gold_arms": arms_out,
        }

        if cohort_key == "locked_70":
            locked_records.append(record)
        else:
            dev_records.append(record)

    # Anti-leakage checks (explicit RuntimeError — NEVER assert, cannot be disabled via python -O)
    dev_pmids = {r["pmid"] for r in dev_records}
    locked_valid_pmids = {r["pmid"] for r in locked_records}
    dev_pmcids = {r["pmcid"] for r in dev_records}
    locked_valid_pmcids = {r["pmcid"] for r in locked_records}

    pmid_overlap = sorted(dev_pmids & locked_valid_pmids)
    pmcid_overlap = sorted(dev_pmcids & locked_valid_pmcids)
    yun_overlap_dev = sorted(dev_pmcids & yun_pmcids)
    yun_overlap_locked = sorted(locked_valid_pmcids & yun_pmcids)
    dev93_overlap_locked = sorted(locked_valid_pmids & parsed_dev93_pmids)
    dev93_overlap_dev = sorted(dev_pmids & parsed_dev93_pmids)
    shared_trial_regs = {rg: entries for rg, entries in trial_reg_index.items() if len(entries) > 1}

    if pmid_overlap:
        raise RuntimeError(f"PMID overlap between Dev-54 and Locked-70: {pmid_overlap}")
    if pmcid_overlap:
        raise RuntimeError(f"PMCID overlap between Dev-54 and Locked-70: {pmcid_overlap}")
    if yun_overlap_locked:
        raise RuntimeError(f"Locked-70 overlaps Yun-699: {yun_overlap_locked}")
    if dev93_overlap_locked:
        raise RuntimeError(f"Locked-70 overlaps parsed-dev-93: {dev93_overlap_locked}")
    if shared_trial_regs:
        raise RuntimeError(f"Shared trial registrations found: {shared_trial_regs}")

    # Build cohort stats summaries (strictly aggregate — safe to publish)
    def cohort_summary(recs: list[dict[str, Any]]) -> dict[str, Any]:
        slots = [s for r in recs for a in r["gold_arms"].values() for s in a["value_records"]]
        return {
            "papers": len(recs),
            "questions": len(recs),
            "slots": len(slots),
            "v1_compatible_questions": sum(1 for r in recs if r["v1_compatible"]),
            "design_counts": dict(Counter(r["design_ko"] for r in recs)),
            "within_person_paired_counts": dict(Counter(str(r["within_person_paired"]) for r in recs)),
            "statistic_counts": dict(Counter(s["statistic"] for s in slots)),
            "value_status_counts": dict(Counter(s["value_status"] for s in slots)),
            "aggregation_unit_counts": dict(Counter(s["aggregation_unit"] for s in slots)),
            "measurement_unit_status_counts": dict(Counter(r["gold_arms"]["arm_1"]["measurement_unit"]["status"] for r in recs)),
            "review_mode_label_counts": dict(Counter(r["review_mode_label"] for r in recs)),
            "trial_registration_present": sum(1 for r in recs if r["trial_registrations"]),
            "trial_registration_absent": sum(1 for r in recs if not r["trial_registrations"]),
            "figure_only_slots": sum(
                1 for s in slots
                if s["source_flags"]["text"] == 0 and s["source_flags"]["table"] == 0 and s["source_flags"]["figure"] == 1
            ),
            "figure_present_slots": sum(1 for s in slots if s["source_flags"]["figure"] == 1),
        }

    dev_payload = {"schema_version": "icg_v7_benchmark_v2", "cohort": "dev_54", "records": dev_records}
    locked_payload = {"schema_version": "icg_v7_benchmark_v2", "cohort": "locked_70_frozen_oneshot", "records": locked_records}
    excl_payload = {"schema_version": "icg_v7_benchmark_v2", "excluded_count": len(excluded_records), "records": excluded_records}

    dev_path.write_text(json.dumps(dev_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    locked_path.write_text(json.dumps(locked_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    excl_path.write_text(json.dumps(excl_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": "icg_v7_benchmark_v2",
        "source_workbook": {
            "relpath": workbook_path.relative_to(PROJECT_DIR).as_posix() if workbook_path.is_relative_to(PROJECT_DIR) else str(workbook_path),
            "sha256": sha256_file(workbook_path),
            "blinding_caveat": "All 124 valid papers carry review_mode_label='블라인드 독립검수', but column P ('초안 참고 [자동]') is not hidden in the merged master workbook; true blind provenance requires verifying separate blind-distributed copies.",
        },
        "source_lock_file": {
            "relpath": lock_path.relative_to(PROJECT_DIR).as_posix() if lock_path.is_relative_to(PROJECT_DIR) else str(lock_path),
            "sha256": sha256_file(lock_path),
            "original_locked_candidates": len(locked_pmids),
        },
        "outputs": {
            "icg_dev_54": {"relpath": dev_path.relative_to(PROJECT_DIR).as_posix() if dev_path.is_relative_to(PROJECT_DIR) else str(dev_path), "sha256": sha256_file(dev_path), "records_sha256": sha256_json(dev_records)},
            "icg_locked_70": {"relpath": locked_path.relative_to(PROJECT_DIR).as_posix() if locked_path.is_relative_to(PROJECT_DIR) else str(locked_path), "sha256": sha256_file(locked_path), "records_sha256": sha256_json(locked_records)},
            "icg_excluded_16": {"relpath": excl_path.relative_to(PROJECT_DIR).as_posix() if excl_path.is_relative_to(PROJECT_DIR) else str(excl_path), "sha256": sha256_file(excl_path)},
        },
        "anti_leakage_audit": {
            "dev54_vs_locked70_pmid_overlap": len(pmid_overlap),
            "dev54_vs_locked70_pmcid_overlap": len(pmcid_overlap),
            "locked70_vs_yun699_pmcid_overlap": len(yun_overlap_locked),
            "dev54_vs_yun699_pmcid_overlap": len(yun_overlap_dev),
            "locked70_vs_parsed_dev93_pmid_overlap": len(dev93_overlap_locked),
            "dev54_vs_parsed_dev93_pmid_overlap": len(dev93_overlap_dev),
            "detected_shared_trial_registrations_across_all_124": len(shared_trial_regs),
            "shared_trial_registrations_across_all_124": len(shared_trial_regs),
            "trial_reg_scope_note": "Scanned main XML excluding <ref-list>/<back>; papers without detected registration IDs are disclosed below and remain partially unverified at trial-registry level.",
            "trial_reg_unreported_papers_disclosed": {
                "dev_54": sum(1 for r in dev_records if not r["trial_registrations"]),
                "locked_70": sum(1 for r in locked_records if not r["trial_registrations"]),
            },
        },
        "cohorts": {
            "dev_54": cohort_summary(dev_records),
            "locked_70": cohort_summary(locked_records),
            "excluded_16": {
                "total": len(excluded_records),
                "by_origin_and_type": dict(Counter(f"{x['cohort_origin']}:{x['exclusion_type']}" for x in excluded_records)),
            },
        },
        "hygiene_warnings": hygiene_warnings,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Preprocess ICG_Benchmark_v7_Final.xlsx into frozen JSON splits.")
    ap.add_argument("--force-overwrite", action="store_true", help="Explicitly allow overwriting existing frozen splits.")
    args = ap.parse_args()
    manifest = build_v7_splits(force_overwrite=args.force_overwrite)
    print("[prepare_icg_v7] Built frozen v7 splits successfully!")
    print("  Anti-leakage:", json.dumps(manifest["anti_leakage_audit"], ensure_ascii=False))
    print("  Dev-54     :", json.dumps(manifest["cohorts"]["dev_54"], ensure_ascii=False))
    print("  Locked-70  :", json.dumps(manifest["cohorts"]["locked_70"], ensure_ascii=False))
    print("  Excluded-16:", json.dumps(manifest["cohorts"]["excluded_16"], ensure_ascii=False))
    print("  Hygiene warnings:", len(manifest["hygiene_warnings"]), manifest["hygiene_warnings"])


if __name__ == "__main__":
    main()
