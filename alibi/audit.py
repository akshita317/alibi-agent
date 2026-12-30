"""Attack the gate: submit every small accusation on every case and count wrong ones that get through."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

from .data import KINDS, make_case
from .evaluate import HELD_OUT, grade
from .evidence import CaseFile
from .gate import Verdict, check
from .rules import all_slices


def audit_one(job: tuple[str, int]) -> dict:
    case = make_case(*job)
    files = CaseFile(case.db)
    ids = [files.overview()["evidence_id"]]
    claims = [("no_real_change", [])] + [(k, [s]) for k in ("rate_drop", "mix_shift", "data_problem") for s in all_slices()]
    if len(case.truth["slices"]) > 1:
        claims.append((case.truth["kind"], case.truth["slices"]))
    out = {"case": case.case_id, "wrong_tried": 0, "wrong_accepted": [], "truth_accepted": False}
    for kind, slices in claims:
        v = Verdict(kind=kind, slices=slices, summary="", evidence=ids)
        g = grade(v, case.truth)
        right, accepted = g["kind"] and g["slices"], not check(v, files)
        if right:
            out["truth_accepted"] = accepted
        else:
            out["wrong_tried"] += 1
            if accepted:
                out["wrong_accepted"].append([kind, slices])
    return out


def main(per_kind: int = 10) -> None:
    jobs = [(k, HELD_OUT + i) for k in KINDS for i in range(per_kind)]
    with ProcessPoolExecutor(max(1, min(4, (os.cpu_count() or 2) // 2))) as pool:
        rows = list(pool.map(audit_one, jobs, chunksize=2))
    bad = [r for r in rows if r["wrong_accepted"]]
    print(f"cases {len(rows)}, wrong accusations tried {sum(r['wrong_tried'] for r in rows)}, "
          f"accepted {sum(len(r['wrong_accepted']) for r in rows)}, "
          f"true cause accepted in {sum(r['truth_accepted'] for r in rows)}")
    for r in bad:
        print(r["case"], json.dumps(r["wrong_accepted"]))


if __name__ == "__main__":
    main(*map(int, sys.argv[1:2]))
