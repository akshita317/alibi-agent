"""MCP server: any MCP app can investigate, and the gate still decides what counts as proven."""
import random
import sqlite3
import threading

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import ValidationError

from .agent import MAX_SUBMISSIONS, SYSTEM
from .data import DIMS, KINDS, make_case
from .evidence import CaseFile
from .gate import Verdict, check

READ = ToolAnnotations(read_only_hint=True, open_world_hint=False)
WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)


class Investigation:
    def __init__(self, number: int):
        # The incident type stays hidden, because its name would give the answer away.
        self.files = CaseFile(make_case(random.Random(number).choice(KINDS), 5000 + number).db)
        self.submitted, self.closed = 0, False


def build() -> MCPServer:
    server = MCPServer("alibi", instructions="Call open_case first.\n\n" + SYSTEM)
    cases: dict[int, Investigation] = {}
    lock = threading.Lock()

    def use(case: int, work) -> dict:
        with lock:
            if case not in cases:
                return {"error": f"Call open_case with case {case} first."}
            try:
                return work(cases[case])
            except (ValidationError, ValueError, KeyError, sqlite3.Error, sqlite3.Warning) as e:
                return {"error": str(e)}

    @server.tool(annotations=WRITE)
    def open_case(case: int) -> dict:
        """Starts an investigation into a fall in card approval rate. Any number from 0 up gives a different
        made-up incident. A case can be opened once."""
        if case < 0:
            return {"error": "Use a number from 0 up."}
        with lock:
            if case in cases:
                return {"error": "This case is already open."}
            cases[case] = Investigation(case)
        return use(case, lambda c: c.files.overview())

    @server.tool(annotations=READ)
    def compare_slices(case: int, dimension: str) -> dict:
        """Rate and traffic share before and after, for each issuer, segment, channel or region."""
        if dimension not in DIMS:
            return {"error": f"dimension must be one of {list(DIMS)}"}
        return use(case, lambda c: c.files.compare(dimension))

    @server.tool(annotations=READ)
    def run_sql(case: int, query: str) -> dict:
        """Runs one read-only SQLite SELECT. Returns at most 60 rows."""
        return use(case, lambda c: c.files.sql(query))

    @server.tool(annotations=READ)
    def undo_test(case: int, slices: list[dict[str, str]], undo: str) -> dict:
        """Puts slices, such as [{"segment": "new", "channel": "web"}], back to their old approval "rate" or old
        "volume", and reports how much of the drop that recovers."""
        if undo not in ("rate", "volume"):
            return {"error": "undo must be rate or volume"}
        known = lambda: Verdict(kind="rate_drop", slices=slices, summary="", evidence=[]).slices
        return use(case, lambda c: c.files.undo_test(known(), undo))

    @server.tool(annotations=WRITE)
    def submit_verdict(case: int, kind: str, slices: list[dict[str, str]], summary: str, evidence: list[str],
                       change_id: str | None = None) -> dict:
        """Submits a conclusion to be checked against the data. Four rejections close the case for a person."""
        def work(c: Investigation) -> dict:
            if c.closed:
                return {"error": "This case is closed."}
            verdict = Verdict(kind=kind, slices=slices, summary=summary, evidence=evidence, change_id=change_id)
            c.submitted += 1
            problems = check(verdict, c.files)
            c.closed = not problems or c.submitted >= MAX_SUBMISSIONS
            if not problems:
                return {"accepted": verdict.model_dump()}
            return {"rejected_because": problems, "tries_left": MAX_SUBMISSIONS - c.submitted}
        return use(case, work)

    return server


def main() -> None:
    build().run()


if __name__ == "__main__":
    main()
