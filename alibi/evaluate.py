"""Score investigators against planted causes."""
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial

from .data import KINDS, make_case
from .evidence import CaseFile
from .gate import Verdict, check
from .rules import quick_look, search

HELD_OUT = 1000  # thresholds were set on seeds below this. Scores use seeds from here up.


def grade(verdict: Verdict | None, truth: dict) -> dict:
    if verdict is None:
        return {"kind": False, "slices": False, "change": False, "all": False, "wrong_blame": False, "no_answer": True}
    norm = lambda ss: {tuple(sorted(s.items())) for s in ss}
    out = {"kind": verdict.kind == truth["kind"], "slices": norm(verdict.slices) == norm(truth["slices"]),
           "change": verdict.change_id == truth["change_id"]}
    out["all"] = all(out.values())
    out["wrong_blame"] = verdict.kind != "no_real_change" and not (out["kind"] and out["slices"])
    out["no_answer"] = False
    return out


def run_one(who: str, job: tuple[str, int]) -> dict:
    kind, seed = job
    case = make_case(kind, seed)
    files = CaseFile(case.db)
    if who == "agent":
        from .agent import investigate
        verdict = investigate(files)
    else:
        verdict = {"quick_look": quick_look, "search": search}[who](files)
    return {"case": case.case_id, "type": kind, **grade(verdict, case.truth),
            "passes_gate": verdict is not None and not check(verdict, files)}


def evaluate(who: str, per_kind: int, first_seed: int = HELD_OUT) -> dict:
    jobs = [(k, first_seed + i) for k in KINDS for i in range(per_kind)]
    if who == "agent":  # network-bound
        with ThreadPoolExecutor(4) as pool:
            rows = list(pool.map(partial(run_one, who), jobs))
    else:
        with ProcessPoolExecutor(max(1, min(4, (os.cpu_count() or 2) // 2))) as pool:
            rows = list(pool.map(partial(run_one, who), jobs, chunksize=4))
    keys = ["kind", "slices", "change", "all", "wrong_blame", "no_answer", "passes_gate"]
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    mean = lambda rs: {k: round(sum(r[k] for r in rs) / len(rs), 3) for k in keys}
    return {"investigator": who, "cases": len(rows), "overall": mean(rows),
            "by_type": {t: mean(rs) for t, rs in by_type.items()}, "rows": rows}


def show(result: dict) -> str:
    line = lambda name, m: (f"{name:<12}" + "".join(f"{100 * m[k]:>10.0f}%" for k in
                            ("kind", "slices", "change", "all", "wrong_blame", "no_answer")))
    head = f"{result['investigator']} on {result['cases']} cases\n{'':<12}" + "".join(
        f"{h:>11}" for h in ("kind", "slices", "change", "all", "wrong blame", "no answer"))
    return "\n".join([head, *(line(t, m) for t, m in result["by_type"].items()), line("TOTAL", result["overall"])])


def save(result: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
