"""Source-level principles and separately authored ICG hypotheses."""
from dataclasses import dataclass, asdict

SOURCES = {
    "P": dict(url="https://doi.org/10.1136/bmj.j2835", location="Checklist 6a, 16",
              excerpt="Outcomes should be clearly defined as per site or per person"),
    "C": dict(url="https://training.cochrane.org/handbook/current/chapter-23", location="23.1.1, 23.2.1",
              excerpt="both eyes or to several teeth"),
    "L": dict(url="https://doi.org/10.1002/sim.3634", location="pp. 3470–3472",
              excerpt="quadrants or sextants"),
    "A": dict(url="https://doi.org/10.1111/opo.12009", location="pp. 9–10, Table 3"),
    "I": dict(path="01_plans/03_집계단위_국제표준_기준.md", location="§2, ICG operational mapping"),
}
UNITS = ("patient", "eye", "tooth", "site", "quadrant", "other")

@dataclass(frozen=True)
class Rule:
    subtype: str
    unit: str
    basis: str
    hypothesis: str

def rules(implant="site"):
    if implant not in ("site","tooth","other"):
        raise ValueError("Invalid implant mapping")
    return [
        Rule("participant","patient","PC","The reported outcome uses one observation per participant."),
        Rule("person_mean","patient","PCA","Measurements were averaged within each patient before group analysis."),
        Rule("study_eye","patient","AI","In a parallel trial one study eye was selected per participant."),
        Rule("eye","eye","PCA","Each individual eye contributes one observation to this outcome."),
        Rule("paired_eyes","eye","PA","Each participant contributes one eye to each treatment arm for this analysis."),
        Rule("natural_tooth","tooth","CLI","The denominator counts individual natural teeth evaluated for this outcome."),
        Rule("implant",implant,"I","The outcome was calculated separately per dental implant."),
        Rule("periodontal","site","LI","Each periodontal pocket or probing site was counted separately."),
        Rule("peri_implant","site","I","Individual measurement sites around each implant were counted separately."),
        Rule("socket","site","I","Healing was evaluated separately for each extraction socket."),
        Rule("eyelid","site","I","The denominator counts individual eyelids evaluated for this outcome."),
        Rule("body_site","site","PI","The reported number counts individual anatomical sites or lesions."),
        Rule("quadrant","quadrant","LI","A single summary outcome was calculated per dental quadrant."),
        Rule("restoration","other","I","Each dental restoration was evaluated as a separate observation."),
        Rule("procedure","other","I","Each operation contributes a separate surgical duration measurement."),
        Rule("trainee","other","I","The denominator counts the trainees assessed individually."),
    ]

def catalog(implant):
    return dict(sources=SOURCES,kind="ICG authored hypotheses, not verbatim source quotations",
                implant=implant,rules=[asdict(r) for r in rules(implant)])
