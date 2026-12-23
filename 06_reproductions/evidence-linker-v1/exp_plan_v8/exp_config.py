"""Uncomment one assignment per selection after reviewing the preceding run."""
from dataclasses import dataclass

MODEL = "Qwen3.8-27B-UD-IQ4_XS"
FORMATS = ("L0", "L2-L3", "L4", "LOO-4", "L4-Compact", "Coord-Row")
RANKERS = ("R0", "R1", "R2", "R3", "R4")
BUDGETS = (2048, 4096, 8192)
EFFORTS = ("off", "low", "medium", "xhigh")

EXP2_INPUT_MODE = "full"  # Option A: warn on L4 overflow and report the L4 input-fit subset.
# EXP2_INPUT_MODE = "r0_matched"  # requires full L4 overflow >= 12/120

# Option A, L4 input-fit subset: Yun 30/50, ICG 17/45, CAER 11/28.
F_STAR = "L2-L3"
# F_STAR = "L0"
# F_STAR = "L4"
# F_STAR = "LOO-4"
# F_STAR = "L4-Compact"
# F_STAR = "Coord-Row"

R_STAR = None
# R_STAR = "R0"
# R_STAR = "R1"
# R_STAR = "R2"
# R_STAR = "R3"
# R_STAR = "R4"

BUDGET_STAR = None
# BUDGET_STAR = 2048
# BUDGET_STAR = 4096
# BUDGET_STAR = 8192

THINKING_STAR = "low"
# THINKING_STAR = "off"
# THINKING_STAR = "medium"
# THINKING_STAR = "xhigh"


@dataclass(frozen=True)
class Run:
    stage: int
    name: str
    fmt: str
    ranker: str | None = None
    budget: int | None = None
    effort: str = "low"
    bundle: bool = False


def control_run():
    return Run(2, "No-Table", "L0")


def settings():
    return dict(F_STAR=F_STAR, R_STAR=R_STAR, BUDGET_STAR=BUDGET_STAR,
                THINKING_STAR=THINKING_STAR, EXP2_INPUT_MODE=EXP2_INPUT_MODE)


def plan(stage, dry, part="search", thinking=None):
    if stage not in ("2", "3", "4", "5", "all") or (stage == "all" and not dry):
        raise ValueError("all is dry-run only. Confirm each winner before execution.")
    if part not in ("search", "budget") or (part == "budget" and stage != "3"):
        raise ValueError("--part budget requires --experiment 3")
    if thinking is not None and stage != "5":
        raise ValueError("--thinking is only for experiment 5")
    if EXP2_INPUT_MODE not in ("full", "r0_matched"):
        raise ValueError("Invalid EXP2_INPUT_MODE")
    chosen = settings()
    candidates = dict(F_STAR=FORMATS, R_STAR=RANKERS, BUDGET_STAR=BUDGETS, THINKING_STAR=EFFORTS)
    for key, options in candidates.items():
        if chosen[key] is not None and chosen[key] not in options:
            raise ValueError(f"Invalid {key}")
    def pick(key, fallback):
        if chosen[key] is None:
            if not dry:
                raise ValueError(f"exp_config.py에서 {key} 후보 하나의 주석을 해제하세요.")
            chosen[key] = fallback
        return chosen[key]

    runs = []
    if stage in ("all", "2"):
        matched = EXP2_INPUT_MODE == "r0_matched"
        runs.extend(Run(2, f, f, "R0" if matched else None, 4096 if matched else None) for f in FORMATS)
    if stage != "2":
        f = pick("F_STAR", "Coord-Row")
        if stage == "all" or (stage == "3" and part == "search"):
            runs.extend(Run(3, r, f, r, 4096) for r in RANKERS)
        if stage != "3" or part == "budget":
            r = pick("R_STAR", "R0")
            if stage in ("all", "3"):
                runs.extend(Run(3, f"budget_{b}", f, r, b) for b in BUDGETS)
            if stage in ("all", "4", "5"):
                b = pick("BUDGET_STAR", 4096)
                if stage in ("all", "4"):
                    runs.extend(Run(4, t, f, r, b, t) for t in EFFORTS)
                if stage in ("all", "5"):
                    t = thinking or pick("THINKING_STAR", "low")
                    if t not in EFFORTS:
                        raise ValueError("Invalid thinking")
                    chosen["THINKING_STAR"] = t
                    runs.extend([Run(5, "first_pass", f, r, b, t), Run(5, "bundle", f, r, b, t, True)])
    return runs, chosen
