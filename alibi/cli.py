import argparse
import json

from .data import KINDS, make_case
from .evaluate import evaluate, grade, save, show
from .evidence import CaseFile
from .gate import check
from .rules import quick_look, search


def main() -> None:
    p = argparse.ArgumentParser(prog="alibi", description="A root-cause agent that must prove a cause before blaming it")
    sub = p.add_subparsers(dest="cmd", required=True)
    who = ["quick_look", "search", "agent"]
    s = sub.add_parser("solve", help="investigate one case")
    s.add_argument("kind", choices=KINDS)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--who", choices=who, default="search")
    e = sub.add_parser("eval", help="score an investigator on held-out cases")
    e.add_argument("--who", choices=who, default="search")
    e.add_argument("--per-kind", type=int, default=30)
    e.add_argument("--save")
    a = p.parse_args()

    if a.cmd == "eval":
        result = evaluate(a.who, a.per_kind)
        print(show(result))
        if a.save:
            save(result, a.save)
        return

    case = make_case(a.kind, a.seed)
    files, trace = CaseFile(case.db), []
    if a.who == "agent":
        from .agent import investigate
        verdict = investigate(files, trace=trace)
        for step in trace:
            print(json.dumps(step)[:400])
    else:
        verdict = {"quick_look": quick_look, "search": search}[a.who](files)
    print("\nVERDICT", verdict.model_dump_json(indent=2) if verdict else "none: a person should look at this one")
    if verdict:
        print("GATE   ", check(verdict, files) or "accepted")
    print("TRUTH  ", json.dumps(case.truth))
    print("GRADE  ", json.dumps(grade(verdict, case.truth)))


if __name__ == "__main__":
    main()
