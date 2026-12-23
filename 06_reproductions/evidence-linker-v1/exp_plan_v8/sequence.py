"""Opt-in Dev-only search, budget, effort and exploratory top-two comparison."""
import argparse
import json
import os
import uuid
from dataclasses import replace
from fractions import Fraction

import exp_config as cfg
import lineage
import metrics
import run
from sources import OUT, sha


POLICY = ["max mean(Yun Official EM, ICG Strict EM)", "min ICG CAER (undefined last)",
          "min failures", "min total input + output tokens", "plan order"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def priority(scores):
    y, i = scores["yun"], scores["icg"]
    if (y["n"], i["n"]) != (66, 54) or y["dry_run"] or i["dry_run"]:
        raise ValueError("Only complete live developer cohorts can determine a winner")
    acc = (Fraction(y["scores"]["official_em"]["correct"], 66) +
           Fraction(i["scores"]["strict_em"]["correct"], 54)) / 2
    caer = i["scores"]["caer"]
    tokens = sum((b[k]["mean"] or 0)*b[k]["n"] for b in (y,i)
                 for k in ("total_input_tokens", "output_tokens"))
    return -acc, 2 if caer is None else caer, y["failures"]+i["failures"], round(tokens)


def key(spec):
    return f"{spec.stage}_{spec.name}"


def signature(spec):
    return spec.fmt, spec.ranker, spec.budget, spec.effort, spec.bundle


class Sequence:
    def __init__(self, dry, full, resume_r0=None):
        self.dry, self.full = dry, full
        self.resume_r0 = resume_r0
        self.path = OUT / ("sequence_" + ("dry_" if dry else "live_") + uuid.uuid4().hex[:12])
        self.path.mkdir(parents=True)
        self.history = {}
        self.cross = None
        print(self.path, flush=True)
        run.save(self.path/"config.json", dict(dry_run=dry, parent=full, model=cfg.MODEL,
                 format=cfg.F_STAR, priority=POLICY, exploratory_cross=True, pid=os.getpid(),
                 resume_r0=resume_r0))

    def prepare(self, args, runs, versions, dev, ancestry, modules):
        # The ordinary winner's plan has already passed lineage.validate.
        # Only the separate exploratory run substitutes the runner-up search.
        cached, comparison = {}, {}
        if self.cross:
            ranker, efforts = self.cross
            if (args.experiment != "4" or ranker == cfg.R_STAR or ranker not in cfg.RANKERS
                    or len(set(efforts)) != 2 or not set(efforts) <= set(cfg.EFFORTS)):
                raise ValueError("Invalid exploratory grid")
            runs = [replace(s, name=f"cross_{ranker}_{s.effort}", ranker=ranker)
                    for s in runs if s.effort in efforts]
            ancestry["exploratory_cross"] = dict(runner_up=ranker, efforts=efforts)
        ancestry["sequence"] = self.path.name
        ancestry["reuse"] = {}
        self.specs = {key(s): s for s in runs}
        for label, (root, specs, digest) in self.history.items():
            meta, groups, ref = lineage.read_parent(root.name, versions, dev, dry=self.dry,
                    expected=specs, limits=(args.ctx_size,args.max_tokens))
            if (meta["modules"] != modules or sha((root/"summary.json").read_bytes()) != digest or
                    ref["files"] != self.hashes[label]):
                raise ValueError("Sequence source changed: "+label)
            if label == "effort":
                comparison = groups
                ancestry["exploratory_cross"]["reference"] = ref
            original = read(root/"summary.json")["conditions"]
            for target, spec in self.specs.items():
                for source, old in specs.items():
                    if signature(spec) != signature(old):
                        continue
                    origin = dict(id=root.name, condition=source, sha256=ref["files"][source])
                    ancestry["reuse"][target] = origin
                    cached[target] = origin, groups[source], original[source]
        return runs, cached, comparison

    def stage(self, label, experiment, parent, part="search"):
        cli = ["--experiment", experiment, "--part", part, "--ctx-size", "32768",
               "--max-tokens", "4096", "--dry-run" if self.dry else "--execute"]
        if not self.dry:
            cli.extend(["--parent-run", parent])
        print("Starting", label, flush=True)
        root = run.run_all(*run.arguments(cli), sequence=self)
        summary = read(root/"summary.json")
        scores = summary["conditions"]
        if summary["dry_run"] != self.dry or scores.keys() != self.specs.keys():
            raise ValueError("Incomplete stage")
        files = {"config.json": sha((root/"config.json").read_bytes())}
        for name, result in scores.items():
            raw = (root/name/"predictions.jsonl").read_bytes()
            files[name] = sha(raw)
            if len(raw.splitlines()) != 120 or any(b["status_counts"].get("failed") and
                    not b["status_counts"].get("ok") for b in result.values()):
                raise ValueError("Incomplete cohort or transport failure: "+name)
        self.hashes[label] = files
        self.history[label] = root, self.specs, sha((root/"summary.json").read_bytes())
        if self.dry:
            order = {"search":["3_R0","3_R1"], "budget":["3_budget_4096"],
                     "effort":["4_medium","4_low"], "cross":[]}[label]
        else:
            order = sorted(scores, key=lambda k: priority(scores[k]))
        run.save(self.path/(label+".json"), dict(run=root.name, dry_run=self.dry,
                 ranking=order if not self.dry else None, sources=files, reuse=summary["reuse"]))
        print("Finished", label, root.name, order, flush=True)
        return root.name, [self.specs[k] for k in order]

    def execute(self):
        self.hashes = {}
        search, ranked = self.stage("search", "3", self.full)
        cfg.R_STAR = ranked[0].ranker
        budget, sizes = self.stage("budget", "3", search, "budget")
        cfg.BUDGET_STAR = sizes[0].budget
        effort, levels = self.stage("effort", "4", budget)
        self.cross = ranked[1].ranker, [s.effort for s in levels[:2]]
        cross, _ = self.stage("cross", "4", budget)
        grid, data = {}, {}
        for label in ("effort","cross"):
            root, specs, _ = self.history[label]
            for name, spec in specs.items():
                if spec.effort not in self.cross[1]:
                    continue
                cell = f"{spec.ranker}_{spec.effort}"
                result = read(root/name/"summary.json")
                grid[cell] = dict(source=root.name, condition=name, scores=result)
                data[cell] = {"yun":{}, "icg":{}}
                for line in (root/name/"predictions.jsonl").read_bytes().splitlines():
                    row = json.loads(line)
                    data[cell][row["benchmark"]][row["question_id"]] = row
        if len(grid) != 4:
            raise ValueError("Incomplete exploratory grid")
        if not self.dry:
            for cell in grid:
                grid[cell]["paired"] = {
                    other:{b:metrics.pair(data[cell][b], data[other][b], b) for b in ("yun","icg")}
                    for other in grid if cell != other}
        run.save(self.path/"summary.json", dict(dry_run=self.dry, exploratory=True,
                 runs=[search,budget,effort,cross], grid=grid, budget=cfg.BUDGET_STAR,
                 ranking=None if self.dry else sorted(grid,key=lambda k:priority(grid[k]["scores"]))))
        print("Sequence complete", self.path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--parent-run")
    parser.add_argument("--resume-r0", help="Verify and reuse an interrupted initial BM25 run")
    parser.add_argument("--log", action="store_true", help="Capture output for an unattended launch")
    opts = parser.parse_args()
    if opts.log:
        import sys
        logs = OUT/("launch_"+uuid.uuid4().hex[:12])
        logs.mkdir()
        sys.stdout = (logs/"progress.log").open("x", encoding="utf-8", buffering=1)
        sys.stderr = (logs/"errors.log").open("x", encoding="utf-8", buffering=1)
    if opts.execute and (not opts.parent_run or not cfg.F_STAR or cfg.EXP2_INPUT_MODE != "full"):
        parser.error("Live sequence requires an experiment 2 full parent and confirmed F_STAR")
    if opts.execute and os.name == "nt":
        import msvcrt
        import ctypes
        lock = (OUT/"sequence.lock").open("a+b")
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    Sequence(opts.dry_run, opts.parent_run, opts.resume_r0).execute()
