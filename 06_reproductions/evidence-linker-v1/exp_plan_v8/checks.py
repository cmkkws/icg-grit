"""Synthetic probes run without the transport or any ranking model."""
import sys
from unittest.mock import patch

from sources import cfg, icg, compact
from retrieval import Evidence, Piece
import inference as net
import rules


def artifacts(store):
    n = 0
    for key, data in store.items():
        if len(data["yun"]) != 66 or len(data["icg"]) != 54:
            raise ValueError("Unexpected cohort size")
        for bench,rows in data.items():
            for q,row in rows.items():
                n += 1
                if any(c["sent"] for c in row["calls"]):
                    raise RuntimeError("Unexpected inference in dry run")
                if key.startswith("2_") and row["chunk_ids"] is not None:
                    ref = store["2_L0"][bench][q]
                    if (ref["chunk_ids"],ref["selected_cells"]) != (row["chunk_ids"],row["selected_cells"]):
                        raise ValueError(f"Different matched inputs for {q}")
                if key=="5_bundle":
                    ref = store["5_first_pass"][bench][q]
                    if row["calls"][0]["request_sha256"] != ref["calls"][0]["request_sha256"]:
                        raise ValueError("Initial request mismatch")
    return dict(conditions=len(store),records=n,sent=0)


def offline(dev, count):
    for stage, part, fixed, expected in (
            ("3","search", {}, "F_STAR"),
            ("3","budget", {"F_STAR": "L0"}, "R_STAR"),
            ("4","search", {"F_STAR":"L0","R_STAR":"R0"}, "BUDGET_STAR"),
            ("5","search", {"F_STAR":"L0","R_STAR":"R0","BUDGET_STAR":4096}, "THINKING_STAR")):
        settings = dict(F_STAR=None, R_STAR=None, BUDGET_STAR=None, THINKING_STAR=None)
        with patch.multiple(cfg, **{**settings, **fixed}):
            try:
                cfg.plan(stage, False, part)
            except ValueError as exc:
                if expected not in str(exc):
                    raise
            else:
                raise ValueError(f"Missing guard for {expected}")

    r = cfg.Run(5, "bundle", "Coord-Row", "R0", 4096, bundle=True)
    ctx = Evidence([Piece("sample", "text", "[p1] Group I and Group II each included 12 patients.", {"p1":"p1"})])
    probes = []
    def ask(req, ev, reason):
        messages, schema, mode = req
        if not schema or not messages or mode != "json" or count.prompt(compact(messages)) <= 0:
            raise ValueError("Invalid refinement request")
        probes.append(reason)
        return None

    for task in ("continuous_outcomes","binary_outcomes"):
        case = dict(next(c for c in dev["yun"].values() if c["task"] == task), intervention="Group I or Group II")
        _, shape, _ = net.build(r, case, ctx.text)
        raw = {arm: {k: ("none" if k == "dispersion_kind" else [] if rule["type"] == "array" else None)
                     for k, rule in sub["properties"].items()} for arm, sub in shape["properties"].items()}
        raw["intervention"]["group_size"] = 12
        if not net.grounded.valid_grounded_json(raw, shape):
            raise ValueError("Grounded schema mismatch")
        rules.raw_fields(task, raw)
        rules.yun_bundle(case, raw, ctx, ask, lambda: Evidence([]))

    case = next(iter(dev["icg"].values()))
    synthetic = icg.gold_record_as_perfect_prediction(case)
    synthetic["arm_1"]["measurement_unit"] = {"status":"reported", "value":"synthetic"}
    rules.icg_bundle(r, case, synthetic, ctx, ask)
    if "multi_arm_size" not in probes or "icg_v3" not in probes:
        raise ValueError(f"Missing synthetic second-pass request: {probes}")
    if "eval_dense_rerank" in sys.modules:
        raise RuntimeError("Dense retrieval module imported in dry run")
    return dict(guard_probes=4, synthetic_refinement_requests=probes, scorers="connected",
                synthetic_scores_excluded=True)
