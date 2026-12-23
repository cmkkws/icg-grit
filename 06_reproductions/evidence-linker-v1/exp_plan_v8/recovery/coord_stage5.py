"""Paired Dev-only replication of stage 5 using the verified Coord-Row trial."""
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch

from resume import SEQ, SEARCH, OUT, cfg, s, run, lineage, require, read, preflight, claim_gpu, filehash
from format_trial import KEY, QUEUE

BASE = OUT / "live_20261220T002208_fb2e0a3ce3"
TRIAL = QUEUE / "comparison.json"
validate_chain = lineage.validate
resolve_chain = s.handoff.resolve


def resolve(job, dev, versions):
    parent, proof = resolve_chain(job, dev, versions)
    require(proof["exploratory_ranking"][0] == "R3_low" and cfg.BUDGET_STAR == 8192,
            "Different baseline")
    cfg.F_STAR = "Coord-Row"
    proof["policy"] = "Stage 5 format replication, R3 8192 LOW from L2-L3, Coord-Row reference"
    return parent, proof


def validate(args, runs, versions, dev):
    expected = [cfg.Run(5, name, "Coord-Row", "R3", 8192, "low", bundle)
                for name, bundle in (("first_pass", False), ("bundle", True))]
    require(runs == expected, "Unexpected stage 5 settings")
    control = [replace(r, fmt="L2-L3") for r in runs]
    ancestry, _ = validate_chain(args, control, versions, dev)
    trial = read(TRIAL)
    ref, coord = trial["runs"]
    meta, groups, proof = lineage.read_parent(coord, versions, dev, dry=False,
        expected={KEY: cfg.Run(4, "coord_row_low", "Coord-Row", "R3", 8192)}, limits=(32768, 4096))
    base = read(BASE / "config.json")
    require(base["modules"] == meta["modules"] == run.module_hashes()
            and base["stage5_modules"] == s.handoff.code_hashes()
            and base["plan"] == [s.asdict(r) for r in control]
            and base["data"] == versions and not base["dry_run"]
            and base["lineage"][0]["id"] == ref
            and trial["coord_hash"] == proof["files"][KEY]
            and trial["baseline_hash"] == filehash(OUT/ref/"4_low"/"predictions.jsonl"),
            "Reference changed")
    if not args.dry_run:
        require(args.parent_run == ref and meta["lineage"] == ancestry["lineage"][1:]
                and meta["format_trial"]["reference"]["sha256"] == ancestry["lineage"][0]["sha256"],
                "Inconsistent stage 4 branch")
    ancestry.update(coord_reference=proof, comparison_sha256=filehash(TRIAL),
                    stage5_control=BASE.name, adapter_sha256=filehash(Path(__file__)))
    return ancestry, {"4_low": groups[KEY]}


def main():
    require(sys.argv[1:] in (["--dry-run"], ["--execute"]), "Select one mode")
    dry = sys.argv[1] == "--dry-run"
    cfg.EFFORTS = ("off", "low", "medium")
    job = preflight(SEQ, SEARCH)
    with patch.object(lineage, "validate", validate), patch.object(s.handoff, "resolve", resolve):
        if dry:
            cfg.F_STAR, cfg.R_STAR, cfg.BUDGET_STAR = "Coord-Row", "R3", 8192
            return s.experiment(True)
        with claim_gpu():
            queue = OUT / ("coord5_" + s.uuid.uuid4().hex[:12])
            queue.mkdir()
            return s.experiment(False, job, queue)


if __name__ == "__main__":
    main()
