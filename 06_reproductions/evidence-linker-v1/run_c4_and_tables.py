"""Zero-GPU C-4 Meta-Analysis Correlation Sensitivity Calculator & Automated Paper Table 2-6 Aggregator.

Hardened against P1-6 and P1-7 audit findings:
  1. `paired_vs_independent_impact(...)`: Uses exact consistent pooled marginal-SD SMD variance
     (Cochrane Handbook Ch. 23 §23.2.7 / metaConvert pooled-SD variance):
       V_I(d) = 2/n + d^2 / (4n)
       V_P(d) = 2(1 - r)/n + d^2 (1 + r^2) / (4n)
     with consistent Hedges' J(df) applied to BOTH effect size g = J*d and variances V(g) = J^2 * V(d).
     Explicitly labels `min(n1, n2)` as an upper bound on complete pairs when exact pair counts are unreported.
  2. `render_batch_tables_markdown(...)`:
     - Table 2 & 6: Skips V3 tier row when `second_pass` was disabled on a job.
     - Table 3 + C-4: Passes model per-question scores into `compute_c4_sensitivity` so the
       model-conditioned `Value=1` misattributed subset is populated!
     - Table 4: Aggregates C-2 Oracle `O0 / O1 / O1_Ctrl / O2 / O2_Ctrl / O3` recovery deltas.
     - Table 5: Accepts explicit `c3_manifest_path` (or auto-discovers sibling `c3-*` dir) and scores ALL 6 C-3 conditions.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

LINKER_DIR = Path(__file__).resolve().parent
PROJECT_DIR = LINKER_DIR.parents[1]
if str(LINKER_DIR) not in sys.path:
    sys.path.insert(0, str(LINKER_DIR))

from icg_v7_adapter import DEFAULT_DEV_JSON, DEFAULT_LOCKED_JSON, load_icg_split  # noqa: E402
from icg_v7_scorer import normalize_decimal  # noqa: E402
from prepare_c3_interventions import C3_CONDITIONS, score_c3_interventions  # noqa: E402

CORRELATION_GRID: tuple[float, ...] = (0.25, 0.50, 0.75)


def _extract_continuous_gold(record: Mapping[str, Any]) -> dict[str, float] | None:
    vals: dict[str, float] = {}
    for idx, ak in enumerate(("arm_1", "arm_2"), 1):
        by_st = {vr["statistic"]: vr for vr in record["gold_arms"][ak]["value_records"]}
        for st, key in (("mean", f"m{idx}"), ("standard_deviation", f"sd{idx}"), ("analysis_denominator", f"n{idx}")):
            vr = by_st.get(st)
            if not vr or vr["value_status"] != "reported":
                return None
            d = normalize_decimal(vr["value"])
            if d is None:
                return None
            vals[key] = float(d)
    if vals["sd1"] <= 0 or vals["sd2"] <= 0 or vals["n1"] < 2 or vals["n2"] < 2:
        return None
    return vals


def paired_vs_independent_impact(
    m1: float,
    sd1: float,
    n: float,
    m2: float,
    sd2: float,
    *,
    correlations: Sequence[float] = CORRELATION_GRID,
) -> dict[str, Any]:
    """Compute consistent Cochrane Ch. 23 paired vs independent MD & pooled-SD SMD SE, CI width, and weight ratios."""
    md = m1 - m2
    s_pooled = math.sqrt((sd1 * sd1 + sd2 * sd2) / 2.0)
    d = md / s_pooled if s_pooled > 0 else 0.0

    # Consistent Hedges' small-sample correction J applied to both effect and variance
    df_indep = max(1.0, 2.0 * n - 2.0)
    j_indep = 1.0 - 3.0 / (4.0 * df_indep - 1.0)
    g_indep = j_indep * d

    # Independent marginal-SD variances
    se_md_indep = math.sqrt((sd1 * sd1 + sd2 * sd2) / n)
    v_d_indep = (2.0 / n) + (d * d) / (4.0 * n)
    v_g_indep = (j_indep * j_indep) * v_d_indep
    se_smd_indep = math.sqrt(v_g_indep)
    w_smd_indep = 1.0 / v_g_indep

    # Denominator-doubling error (mistaking combined total N=2n as per-arm n under independent formula)
    se_md_doubled_n = math.sqrt((sd1 * sd1 + sd2 * sd2) / (2.0 * n))
    v_d_doubled_n = (2.0 / (2.0 * n)) + (d * d) / (4.0 * 2.0 * n)
    v_g_doubled_n = (j_indep * j_indep) * v_d_doubled_n
    w_smd_doubled_n = 1.0 / v_g_doubled_n

    by_r: dict[str, dict[str, float]] = {}
    for r in correlations:
        var_diff = max(1e-12, sd1 * sd1 + sd2 * sd2 - 2.0 * r * sd1 * sd2)
        se_md_paired = math.sqrt(var_diff / n)
        # Consistent pooled marginal-SD paired variance: V_P(d) = 2(1 - r)/n + d^2 (1 + r^2)/(4n)
        v_d_paired = (2.0 * (1.0 - r) / n) + (d * d * (1.0 + r * r)) / (4.0 * n)
        v_g_paired = (j_indep * j_indep) * v_d_paired
        se_smd_paired = math.sqrt(v_g_paired)
        w_smd_paired = 1.0 / v_g_paired
        by_r[f"r={r:.2f}"] = {
            "se_md_paired": round(se_md_paired, 5),
            "se_md_indep": round(se_md_indep, 5),
            "md_ci_width_ratio_indep_over_paired": round(se_md_indep / se_md_paired, 4),
            "se_smd_paired": round(se_smd_paired, 5),
            "se_smd_indep": round(se_smd_indep, 5),
            "smd_ci_width_ratio_indep_over_paired": round(se_smd_indep / se_smd_paired, 4),
            "smd_weight_ratio_indep_over_paired": round(w_smd_indep / w_smd_paired, 4),
            "smd_weight_ratio_doubled_n_over_paired": round(w_smd_doubled_n / w_smd_paired, 4),
        }

    return {
        "mean_diff": round(md, 5),
        "cohens_d": round(d, 5),
        "hedges_g": round(g_indep, 5),
        "n_complete_pairs_upper_bound": n,
        "se_md_doubled_n": round(se_md_doubled_n, 5),
        "sensitivity_by_r": by_r,
    }


def compute_c4_sensitivity(
    records: Sequence[Mapping[str, Any]],
    per_question_scores: Sequence[Mapping[str, Any]] | None = None,
    *,
    correlations: Sequence[float] = CORRELATION_GRID,
) -> dict[str, Any]:
    """Run C-4 correlation sensitivity over all computable within-person paired continuous RCTs."""
    score_by_qid = {str(r["question_id"]): r for r in (per_question_scores or ())}
    cases: list[dict[str, Any]] = []
    misattributed_cases: list[dict[str, Any]] = []

    for rec in records:
        if not rec.get("within_person_paired"):
            continue
        g = _extract_continuous_gold(rec)
        if g is None:
            continue
        n_upper = min(g["n1"], g["n2"])
        impact = paired_vs_independent_impact(
            g["m1"], g["sd1"], n_upper, g["m2"], g["sd2"], correlations=correlations
        )
        sc = score_by_qid.get(rec["question_id"])
        entry = {
            "question_id": rec["question_id"],
            "pmid": rec["pmid"],
            "design_ko": rec["design_ko"],
            "n_arm1": g["n1"],
            "n_arm2": g["n2"],
            "n_complete_pairs_upper_bound": n_upper,
            "equal_arm_n": g["n1"] == g["n2"],
            "impact": impact,
            "model_observed": (
                {
                    "value_1_unordered": sc["numeric_only_em_unordered"],
                    "strict_core_em": sc["strict_core_em"],
                    "shared_participant_ok": sc["shared_participant_ok"],
                    "aggregation_unit_ok": sc["aggregation_unit_ok"],
                    "caer_error": sc["caer_error"],
                }
                if sc is not None else None
            ),
        }
        cases.append(entry)
        if sc is not None and sc["numeric_only_em_unordered"] == 1 and (
            not sc["shared_participant_ok"] or not sc["aggregation_unit_ok"] or sc["caer_error"]
        ):
            misattributed_cases.append(entry)

    def summarize_subset(sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"computable_trials": 0, "equal_arm_n_trials": 0, "by_r": {}}
        by_r_agg: dict[str, dict[str, float]] = {}
        for r in correlations:
            rk = f"r={r:.2f}"
            ci_ratios = [x["impact"]["sensitivity_by_r"][rk]["smd_ci_width_ratio_indep_over_paired"] for x in sub]
            md_ratios = [x["impact"]["sensitivity_by_r"][rk]["md_ci_width_ratio_indep_over_paired"] for x in sub]
            w_ratios = [x["impact"]["sensitivity_by_r"][rk]["smd_weight_ratio_indep_over_paired"] for x in sub]
            w2_ratios = [x["impact"]["sensitivity_by_r"][rk]["smd_weight_ratio_doubled_n_over_paired"] for x in sub]
            by_r_agg[rk] = {
                "mean_md_ci_width_ratio_indep_over_paired": round(sum(md_ratios) / len(md_ratios), 4),
                "mean_smd_ci_width_ratio_indep_over_paired": round(sum(ci_ratios) / len(ci_ratios), 4),
                "min_smd_ci_width_ratio": round(min(ci_ratios), 4),
                "max_smd_ci_width_ratio": round(max(ci_ratios), 4),
                "mean_smd_weight_ratio_indep_over_paired": round(sum(w_ratios) / len(w_ratios), 4),
                "mean_smd_weight_ratio_doubled_n_over_paired": round(sum(w2_ratios) / len(w2_ratios), 4),
            }
        return {
            "computable_trials": len(sub),
            "equal_arm_n_trials": sum(1 for x in sub if x["equal_arm_n"]),
            "by_r": by_r_agg,
        }

    return {
        "note": (
            "Sensitivity analysis under assumed within-person correlations r in {0.25, 0.50, 0.75} "
            "(Cochrane Handbook Ch. 23 §23.2.7 pooled marginal-SD variance). "
            "Pair count assumption: min(n1, n2) is an upper bound on complete pairs when exact complete-pair count is unreported."
        ),
        "all_computable_paired_trials": summarize_subset(cases),
        "model_value1_misattributed_paired_trials": summarize_subset(misattributed_cases),
        "cases": cases,
    }


def _fmt_pct(val: float | None) -> str:
    return "NA" if val is None else f"{val * 100:.2f}%"


def render_batch_tables_markdown(
    batch_dir: Path,
    *,
    c2_manifest_path: Path | None = None,
    c3_manifest_path: Path | None = None,
    c4_summary: Mapping[str, Any] | None = None,
    records_by_qid: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    """Render Paper Tables 2, 3(+C-4), 4(C-2), 5(C-3), and 6 from a completed batch directory."""
    lines = [
        f"# ICG Benchmark v7 Batch Summary Report (`{batch_dir.name}`)",
        "",
        "## Table 2 & 6 — Main Model / Version Comparison",
        "",
        "| Run ID | Model | Mode | Tier | N | Strict Core EM | Practical EM | Full (+Proxy) | Value=1 | CAER | Arm Swap | Agg Unit | Coverage (Rep) | Sel. Risk | Abst. F1 | Quote Ground |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    summaries = sorted(batch_dir.glob("**/eval_summary.json"))
    c2_rows: list[tuple[str, Mapping[str, Any]]] = []

    for sp in summaries:
        run_id = sp.parent.relative_to(batch_dir).as_posix()
        data = json.loads(sp.read_text(encoding="utf-8"))
        if data.get("experiment") == "E-1_Yun_DEV_43":
            continue
        meta = data.get("metadata") or {}
        sp_enabled = bool(meta.get("second_pass_enabled", data.get("v3_trigger_count", 0) > 0))
        if "c2dev" in run_id.lower() or "c2locked" in run_id.lower():
            c2_rows.append((run_id, data))

        tiers = [("V1_pass1_raw", "V1 (raw)"), ("V2_offline_guarded", "V2 (guard)")]
        if sp_enabled:
            tiers.append(("V3_conditional_second_pass", "V3 (2nd-pass)"))
        for tier_key, tier_lbl in tiers:
            t = data.get(tier_key)
            if not t or not t.get("questions"):
                continue
            h = t["headline"]
            o = t["orthogonal_slots"]
            cr = t["coverage_risk_and_abstention"]
            eg = t["evidence_grounding"]
            lines.append(
                f"| `{run_id}` | `{meta.get('model_profile', '')}` | `{meta.get('mode', '')}` | {tier_lbl} "
                f"| {t['questions']} | {_fmt_pct(h['strict_core_em'])} ({h['strict_core_em_count']}) "
                f"| {_fmt_pct(h['practical_attribution_em'])} | {_fmt_pct(h['full_attribution_em_with_design_proxy'])} "
                f"| {_fmt_pct(h['numeric_only_em_unordered'])} | {_fmt_pct(h['caer'])} ({h['caer_count']}) "
                f"| {_fmt_pct(h['arm_swap_rate'])} | {_fmt_pct(o['aggregation_unit_acc'])} "
                f"| {_fmt_pct(cr['coverage_on_reported_gold'])} | {_fmt_pct(cr['overall_selective_risk_including_false_fills'])} "
                f"| {_fmt_pct(cr['abstention_f1'])} | {_fmt_pct(eg['verbatim_quote_grounding_rate'])} |"
            )

    # Table 4 — C-2 Oracle Recovery Summary
    if c2_rows:
        lines.extend([
            "",
            "## Table 4 — C-2 Verbatim Oracle Recovery (`O0 / O1 / O1_Ctrl / O2 / O2_Ctrl / O3`)",
            "",
            "| Oracle Run | N | Strict Core EM (V3) | Practical EM | Value=1 | CAER | Agg Unit |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for run_id, data in c2_rows:
            t = data.get("V3_conditional_second_pass") or data.get("V1_pass1_raw") or {}
            h = t.get("headline") or {}
            o = t.get("orthogonal_slots") or {}
            lines.append(
                f"| `{run_id}` | {t.get('questions', 0)} | {_fmt_pct(h.get('strict_core_em'))} ({h.get('strict_core_em_count', '-')}) "
                f"| {_fmt_pct(h.get('practical_attribution_em'))} | {_fmt_pct(h.get('numeric_only_em_unordered'))} "
                f"| {_fmt_pct(h.get('caer'))} | {_fmt_pct(o.get('aggregation_unit_acc'))} |"
            )

    # Table 3 auxiliary — C-4 Meta-Analysis Sensitivity
    if c4_summary:
        lines.extend(["", "## Table 3 Aux — C-4 Within-Person Correlation Sensitivity", "", "```json",
                      json.dumps({
                          "all_computable_paired_trials": c4_summary.get("all_computable_paired_trials"),
                          "model_value1_misattributed_paired_trials": c4_summary.get("model_value1_misattributed_paired_trials"),
                      }, indent=2, ensure_ascii=False), "```"])

    # Table 5 — C-3 Interventions (explicit path or sibling search)
    c3_path = c3_manifest_path
    if c3_path is None:
        cand = list(batch_dir.glob("**/c3_manifest.json")) + list(batch_dir.parent.glob("c3-*/c3_manifest.json"))
        if cand:
            c3_path = cand[0]
    if c3_path is not None and c3_path.exists():
        c3_m = json.loads(c3_path.read_text(encoding="utf-8"))
        preds_by_cond: dict[str, dict[str, Any]] = {}
        for cond in C3_CONDITIONS:
            for ckpt_p in batch_dir.glob(f"**/*{cond}*/predictions.json"):
                raw = json.loads(ckpt_p.read_text(encoding="utf-8")).get("records") or {}
                preds_by_cond[cond] = {qid: (v.get("pass1") or {}).get("parsed") for qid, v in raw.items()}
        if preds_by_cond:
            c3_sc = score_c3_interventions(c3_m, preds_by_cond, records_by_qid=records_by_qid)
            lines.extend([
                "",
                "## Table 5 — C-3 Attribution Ablation, Role Competition & True Conflict",
                "",
                "```json",
                json.dumps(c3_sc, indent=2, ensure_ascii=False),
                "```",
            ])

    # E-1 Yun DEV-43 summary if present
    e1_paths = sorted(batch_dir.glob("**/e1_*/eval_summary.json"))
    if e1_paths:
        lines.extend(["", "## Table 2 Aux — E-1 Yun DEV-43 Paper-Isolated Regression Check", ""])
        for ep in e1_paths:
            ed = json.loads(ep.read_text(encoding="utf-8"))
            lines.append(f"- `{ep.parent.name}` (`{ed.get('model_profile')}`): Official=`{ed.get('official_headline')}`, Direct=`{ed.get('direct_headline')}`")

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-GPU C-4 correlation sensitivity & Paper Tables 2-6 aggregator.")
    ap.add_argument("--split", choices=("dev_54", "locked_70"), default="dev_54")
    ap.add_argument("--per-question-json", type=Path, default=None)
    ap.add_argument("--tier", choices=("v1", "v2", "v3"), default="v3")
    ap.add_argument("--batch-dir", type=Path, default=None)
    ap.add_argument("--c3-manifest", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--allow-locked-70-oneshot", action="store_true")
    args = ap.parse_args()

    split_path = DEFAULT_LOCKED_JSON if args.split == "locked_70" else DEFAULT_DEV_JSON
    data = load_icg_split(split_path, allow_locked_70_oneshot=args.allow_locked_70_oneshot)
    pq = None
    if args.per_question_json is not None:
        raw_pq = json.loads(args.per_question_json.read_text(encoding="utf-8"))
        pq = raw_pq.get(args.tier, raw_pq) if isinstance(raw_pq, dict) else raw_pq

    c4 = compute_c4_sensitivity(data["records"], pq)
    out: dict[str, Any] = {
        "split": args.split,
        "all_computable_paired_trials": c4["all_computable_paired_trials"],
        "model_value1_misattributed_paired_trials": c4["model_value1_misattributed_paired_trials"],
    }

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / f"c4_sensitivity_{args.split}.json").write_text(
            json.dumps(c4, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        if args.batch_dir is not None:
            rec_map = {r["question_id"]: r for r in data["records"]}
            md = render_batch_tables_markdown(
                args.batch_dir, c3_manifest_path=args.c3_manifest, c4_summary=c4, records_by_qid=rec_map
            )
            (args.output_dir / "paper_tables.md").write_text(md, encoding="utf-8")
            out["paper_tables_md"] = str(args.output_dir / "paper_tables.md")

    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
