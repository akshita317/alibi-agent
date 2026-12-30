"""The gate between an accusation and a report.

It recomputes everything from the data. It never sees the planted answer, and
its rejections say what failed, not what the right answer is.
"""
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .data import BASE_DAYS, DIMS, RECENT_DAYS, day
from .evidence import CaseFile

MIN_RECOVERY = 0.70   # undoing the cause must bring back this much of the drop
MIN_SIGNAL = 3.0      # smaller moves are ordinary noise
MIN_FEED = 0.95       # below this, the data itself is suspect


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["rate_drop", "mix_shift", "data_problem", "no_real_change"]
    slices: list[dict[str, str]] = Field(max_length=3)
    change_id: str | None = None
    summary: str
    evidence: list[str]

    @field_validator("slices")
    @classmethod
    def known_slices(cls, slices):
        for s in slices:
            if not s:
                raise ValueError("an empty slice blames everything")
            for dim, value in s.items():
                if value not in DIMS.get(dim, []):
                    raise ValueError(f"unknown slice {dim}={value}")
        return slices


def unsupported_numbers(verdict: Verdict, case: CaseFile) -> list[str]:
    """Numbers in the summary that appear in none of the cited evidence."""
    known = {float(BASE_DAYS), float(RECENT_DAYS)}
    for eid in verdict.evidence:
        for row in case.log.get(eid, {}).get("rows", []):
            known |= {float(v) for v in row.values() if isinstance(v, (int, float))}
    text = re.sub(r"\b(?:CH-\d+|Q\d+|\d{4}-\d\d-\d\d)\b", " ", verdict.summary)
    bad = []
    for token in re.findall(r"\d[\d,]*(?:\.\d+)?", text):
        value = float(token.replace(",", ""))
        places = len(token.split(".")[1]) if "." in token else 0
        tol = 0.5 * 10 ** -places + 1e-9
        if not any(abs(abs(k) * scale - value) <= tol for k in known for scale in (1, 100)):
            bad.append(token)
    return bad


def check(verdict: Verdict, case: CaseFile) -> list[str]:
    """Reasons to reject. An empty list means the verdict stands."""
    problems = []
    missing = [e for e in verdict.evidence if e not in case.log]
    if missing or not verdict.evidence:
        problems.append(f"Cite evidence IDs that exist. Unknown: {missing}")
    if bad := unsupported_numbers(verdict, case):
        problems.append(f"These numbers are not in the cited evidence: {bad}")

    real = case.signal() < -MIN_SIGNAL
    if verdict.kind == "no_real_change":
        if real:
            problems.append("The drop is larger than ordinary noise, so it needs a cause.")
        if verdict.slices or verdict.change_id:
            problems.append("If nothing really changed, there is nothing to blame.")
        return problems
    if not real:
        return problems + ["The drop is within ordinary day-to-day noise. Nothing can be blamed for it."]
    if not verdict.slices:
        return problems + ["Name at least one slice."]

    short = {f["region"] for f in case.feeds() if f["loaded_share"] < MIN_FEED}
    if verdict.kind == "data_problem":
        if {s.get("region") for s in verdict.slices} != short:
            problems.append("The feed loads do not show missing data for exactly those slices.")
    elif short:
        problems.append("Some recent data did not load fully. Rule that out before blaming the business.")

    what = "volume" if verdict.kind == "mix_shift" else "rate"
    if (got := case.recovered(verdict.slices, what)) < MIN_RECOVERY:
        problems.append(f"Undoing this recovers only {100 * got:.0f}% of the drop. "
                        f"At least {100 * MIN_RECOVERY:.0f}% is needed.")
    elif case.leftover(verdict.slices, what) > MIN_SIGNAL:
        problems.append("What is left of the drop is still larger than ordinary noise. Something else is also wrong.")
    for s in verdict.slices:
        others = [o for o in verdict.slices if o is not s]
        if case.too_broad(s, what, others):
            problems.append(f"{s} is too broad: a narrower part of it explains nearly all of the effect.")
        if others and case.leftover(others, what) <= MIN_SIGNAL:
            problems.append(f"{s} has an alibi: the drop is explained without it.")

    if verdict.change_id:
        row = case.db.execute("SELECT day FROM change_log WHERE change_id = ?", (verdict.change_id,)).fetchone()
        if not row:
            problems.append(f"{verdict.change_id} is not in the change log.")
        elif not day(BASE_DAYS - 3) <= row[0] <= day(BASE_DAYS):
            problems.append(f"{verdict.change_id} happened at the wrong time to cause this.")
    return problems
