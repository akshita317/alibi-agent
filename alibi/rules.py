"""Investigators that use no LLM. They are the bar the agent has to beat."""
import itertools

from .data import BASE_DAYS, DIMS, day
from .evidence import CaseFile
from .gate import MIN_FEED, MIN_SIGNAL, Verdict, check


def latest_change(case: CaseFile) -> str | None:
    row = case.db.execute("SELECT change_id FROM change_log WHERE day BETWEEN ? AND ? ORDER BY day DESC LIMIT 1",
                          (day(BASE_DAYS - 3), day(BASE_DAYS))).fetchone()
    return row[0] if row else None


def quick_look(case: CaseFile) -> Verdict:
    """What a rushed analyst does: blame the slice that fell most and the latest change."""
    _, dim, value = min((r["rate_after"] - r["rate_before"], d, r[d])
                        for d in DIMS for r in case.compare(d)["rows"])
    return Verdict(kind="rate_drop", slices=[{dim: value}], change_id=latest_change(case),
                   summary=f"{dim}={value} fell the most.", evidence=list(case.log))


def all_slices() -> list[dict]:
    one = [{d: v} for d in DIMS for v in DIMS[d]]
    two = [{a: x, b: y} for a, b in itertools.combinations(DIMS, 2) for x in DIMS[a] for y in DIMS[b]]
    return one + two


def search(case: CaseFile) -> Verdict | None:
    """Try every small slice until one passes the gate. Cannot read the change log's text."""
    top = case.overview()
    row, ids = top["rows"][0], [top["evidence_id"]]
    if case.signal() > -MIN_SIGNAL:
        return Verdict(kind="no_real_change", slices=[], evidence=ids,
                       summary=f"The rate moved {row['change_points']} points, which is ordinary noise.")

    def build(kind, slices):
        ev = case.undo_test(slices, "volume" if kind == "mix_shift" else "rate")
        r = ev["rows"][0]
        return Verdict(kind=kind, slices=slices, change_id=latest_change(case), evidence=ids + [ev["evidence_id"]],
                       summary=f"Undoing this recovers {r['drop_recovered_pct']}% of a {abs(row['change_points'])} "
                               f"point drop, about {r['approvals_lost_per_day']} approvals a day.")

    short = [{"region": f["region"]} for f in case.feeds() if f["loaded_share"] < MIN_FEED]
    if short:
        return build("data_problem", short)

    singles = all_slices()
    for kind, what in (("rate_drop", "rate"), ("mix_shift", "volume")):
        score = lambda s: case.recovered(s, what)
        ranked = sorted(([s] for s in singles), key=score, reverse=True)
        useful = [g[0] for g in ranked if score(g) > 0.15 and not case.too_broad(g[0], what)][:12]
        pairs = sorted((list(p) for p in itertools.combinations(useful, 2)), key=score, reverse=True)
        for group in [*ranked[:15], *pairs[:15]]:
            draft = Verdict(kind=kind, slices=group, summary="", evidence=ids)
            if not check(draft, case):
                return build(kind, group)
    return None
