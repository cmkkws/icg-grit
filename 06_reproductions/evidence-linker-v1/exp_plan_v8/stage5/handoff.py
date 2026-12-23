"""Accept a completed live sequence only. Keep the formal stage 3 winner for stage 5."""
import json
import re
from pathlib import Path

import exp_config as cfg
import lineage
import run
import sequence
from sources import OUT, sha


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(p):
    return json.loads(p.read_bytes())


def code_hashes():
    return {p.name:sha(p.read_bytes()) for p in Path(__file__).resolve().parent.glob("*.py")}


def preflight(sequence_id, search_id):
    require(re.fullmatch(r"sequence_live_[a-f0-9]{12}", sequence_id or ""), "Expected live sequence")
    require(re.fullmatch(r"live_\d{8}T\d{6}_[a-f0-9]{10}", search_id or ""), "Expected live search")
    root = OUT/sequence_id
    info = read(root/"config.json")
    source = read(OUT/search_id/"config.json")
    require(not info["dry_run"] and not source["dry_run"] and source["sequence"] == sequence_id
            and info["model"] == cfg.MODEL == source["model"]
            and cfg.F_STAR in cfg.FORMATS and cfg.F_STAR == info["format"] == source["effective"]["F_STAR"]
            and source["exp2_input_mode"] == cfg.EXP2_INPUT_MODE == "full"
            and source["lineage"][0]["id"] == info["parent"] and info["priority"] == sequence.POLICY
            and source["allow_sd_derivation"] is False and source["modules"] == run.module_hashes()
            and cfg.THINKING_STAR in cfg.EFFORTS, "Incompatible sequence, modules or parent")
    return dict(sequence=sequence_id, search=search_id, parent=info["parent"], pid=info["pid"],
                ctx=source["ctx_size"], max_tokens=source["max_tokens"], settings=cfg.settings(),
                sequence_hash=sha((root/"config.json").read_bytes()),
                search_hash=sha((OUT/search_id/"config.json").read_bytes()), adapter=code_hashes())


def wait_for_exit(job):
    """Wait on the original process handle. Never infer success from a missing PID."""
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x100000 | 0x1000, False, job["pid"])
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        print("Waiting for sequence process", job["pid"], flush=True)
        require(kernel.WaitForSingleObject(handle, 0xFFFFFFFF) == 0, "Failed to wait for parent")
        exit_code = wintypes.DWORD()
        require(kernel.GetExitCodeProcess(handle, ctypes.byref(exit_code)) and exit_code.value == 0,
                f"Parent failed, exit code {exit_code.value}")
    finally:
        kernel.CloseHandle(handle)


def claim_gpu():
    # Use the exact same Windows lock as sequence.py, held through process exit.
    import ctypes
    import msvcrt
    lock = (OUT/"sequence.lock").open("a+b")
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    return lock


def resolve(job, dev, versions):
    require(preflight(job["sequence"],job["search"]) == job, "Source changed while waiting")
    root = OUT/job["sequence"]
    final = read(root/"summary.json")
    require(final["dry_run"] is False and final["exploratory"] is True
            and len(final["runs"]) == len(set(final["runs"])) == 4
            and final["runs"][0] == job["search"], "Incomplete sequence")
    winners = {}
    hashes = {}
    rankers = levels = None
    for phase, rid in zip(("search","budget","effort","cross"),final["runs"]):
        record = read(root/(phase+".json"))
        require(record["run"] == rid and record["dry_run"] is False, "Unrelated stage")
        if phase == "search":
            specs = cfg.plan("3", False)[0]
        elif phase == "budget":
            specs = cfg.plan("3", False, "budget")[0]
        elif phase == "effort":
            specs = cfg.plan("4", False)[0]
        else:
            specs = [cfg.Run(4, f"cross_{rankers[1]}_{t}", cfg.F_STAR, rankers[1], cfg.BUDGET_STAR, t)
                     for t in cfg.EFFORTS if t in levels]
        expected = {sequence.key(s):s for s in specs}
        meta, _, proof = lineage.read_parent(rid, versions, dev, dry=False, expected=expected,
                                            limits=(job["ctx"],job["max_tokens"]))
        require(proof["files"] == record["sources"] and meta["modules"] == run.module_hashes()
                and meta["sequence"] == root.name, "Stage configuration or results changed")
        summary = read(OUT/rid/"summary.json")
        scores = summary["conditions"]
        for key in expected:
            require(scores[key] == read(OUT/rid/key/"summary.json"), "Condition summary mismatch")
        require(not summary["dry_run"] and scores.keys() == expected.keys() and
                sorted(scores,key=lambda k:sequence.priority(scores[k])) == record["ranking"],
                "Inconsistent stage ranking")
        order = [expected[k] for k in record["ranking"]]
        winners[phase] = record["ranking"]
        hashes[phase] = proof["sha256"]
        if phase == "search":
            rankers = [s.ranker for s in order[:2]]
            cfg.R_STAR = rankers[0]
        elif phase == "budget":
            cfg.BUDGET_STAR = order[0].budget
        elif phase == "effort":
            levels = [s.effort for s in order[:2]]
        else:
            require(meta["exploratory_cross"]["reference"]["sha256"] == hashes["effort"] and
                    meta["lineage"][0]["sha256"] == hashes["budget"], "Cross-run provenance mismatch")
    cells = {f"{r}_{t}" for r in rankers for t in levels}
    require(final["budget"] == cfg.BUDGET_STAR and set(final["grid"]) == cells
            and set(final["ranking"]) == cells and len(final["ranking"]) == 4, "Invalid 2x2 grid")
    for name, cell in final["grid"].items():
        r, t = name.split("_")
        source = final["runs"][2 if r == cfg.R_STAR else 3]
        key = "4_"+t if r == cfg.R_STAR else "4_cross_"+name
        require(cell["source"] == source and cell["condition"] == key
                and cell["scores"] == read(OUT/source/key/"summary.json"), "Grid result mismatch")
    require(sorted(final["grid"],key=lambda k:sequence.priority(final["grid"][k]["scores"])) ==
            final["ranking"], "Invalid exploratory ranking")
    return final["runs"][2], dict(stage_ranking=winners, source_hashes=hashes,
            runs=final["runs"], exploratory_ranking=final["ranking"],
            summary_sha256=sha((root/"summary.json").read_bytes()),
            policy="Stage 3 winner and budget. Configured THINKING_STAR. Grid is exploratory.")
