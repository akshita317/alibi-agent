"""The numbers behind a case: read-only SQL, slice comparison, and the undo test."""
import sqlite3
import time

import numpy as np

from .data import BASE_DAYS, CELLS, DIM_NAMES, DIMS, RECENT_DAYS, day, mask

MAX_ROWS = 60
ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}


class CaseFile:
    """Everything an investigator may look at. Each result is stored under an ID such as Q3."""

    def __init__(self, db: sqlite3.Connection):
        self.db = db
        self.log: dict[str, dict] = {}
        rows = db.execute("SELECT day, issuer, segment, channel, region, attempts, approvals FROM daily").fetchall()
        cell = {c: i for i, c in enumerate(CELLS)}
        days = {day(i): i for i in range(BASE_DAYS + RECENT_DAYS)}
        n = np.zeros((len(days), len(CELLS)))
        k = np.zeros_like(n)
        for d, *c, a, p in rows:
            n[days[d], cell[tuple(c)]] += a
            k[days[d], cell[tuple(c)]] += p
        self.daily_rate = k.sum(1) / n.sum(1)
        self.n0, self.n1 = n[:BASE_DAYS].sum(0), n[BASE_DAYS:].sum(0)
        self.k0, self.k1 = k[:BASE_DAYS].sum(0), k[BASE_DAYS:].sum(0)
        self.r0 = self.k0 / np.maximum(self.n0, 1)
        self.r1 = self.k1 / np.maximum(self.n1, 1)
        self.before = self.k0.sum() / self.n0.sum()
        self.after = self.k1.sum() / self.n1.sum()

    def record(self, tool: str, args: dict, rows: list[dict]) -> dict:
        eid = f"Q{len(self.log) + 1}"
        self.log[eid] = {"evidence_id": eid, "tool": tool, "args": args, "rows": rows}
        return self.log[eid]

    # ---- tools -------------------------------------------------------------

    def sql(self, query: str, seconds: float = 3.0) -> dict:
        """One read-only statement, with a time limit and a row limit."""
        deadline = time.monotonic() + seconds
        self.db.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in ALLOWED else sqlite3.SQLITE_DENY)
        self.db.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
        try:
            cur = self.db.execute(query)
            names = [c[0] for c in cur.description or []]
            rows = [dict(zip(names, r)) for r in cur.fetchmany(MAX_ROWS)]
        finally:
            self.db.set_authorizer(None)
            self.db.set_progress_handler(None, 0)
        return self.record("run_sql", {"query": query}, rows)

    def overview(self) -> dict:
        return self.record("overview", {}, [{
            "rate_before": round(self.before, 4), "rate_after": round(self.after, 4),
            "change_points": round(100 * (self.after - self.before), 2),
            "size_vs_normal_noise": round(self.signal(), 1)}])

    def compare(self, dimension: str) -> dict:
        rows = []
        for value in DIMS[dimension]:
            m = mask({dimension: value})
            rows.append({
                dimension: value,
                "rate_before": round(self.k0[m].sum() / self.n0[m].sum(), 4),
                "rate_after": round(self.k1[m].sum() / self.n1[m].sum(), 4),
                "share_before": round(self.n0[m].sum() / self.n0.sum(), 4),
                "share_after": round(self.n1[m].sum() / self.n1.sum(), 4)})
        return self.record("compare_slices", {"dimension": dimension}, rows)

    def feeds(self) -> list[dict]:
        rows = self.db.execute(
            "SELECT region, SUM(expected_rows), SUM(loaded_rows) FROM feed_loads WHERE day >= ? GROUP BY region",
            (day(BASE_DAYS),)).fetchall()
        return [{"region": r, "loaded_share": round(got / exp, 4)} for r, exp, got in rows]

    def undo_test(self, slices: list[dict], what: str) -> dict:
        got = self.recovered(slices, what)
        lost = (self.rate_if_undone(slices, what) - self.after) * self.n1.sum() / RECENT_DAYS
        return self.record("undo_test", {"slices": slices, "undo": what}, [{
            "drop_recovered_pct": round(100 * got, 1), "approvals_lost_per_day": round(lost)}])

    # ---- maths -------------------------------------------------------------

    def signal(self) -> float:
        """Drop measured in units of ordinary day-to-day noise."""
        base, recent = self.daily_rate[:BASE_DAYS], self.daily_rate[BASE_DAYS:]
        return (recent.mean() - base.mean()) / (base.std(ddof=1) * np.sqrt(1 / BASE_DAYS + 1 / RECENT_DAYS))

    def _union(self, slices) -> np.ndarray:
        out = np.zeros(len(CELLS), dtype=bool)
        for s in slices:
            out |= mask(s)
        return out

    def rate_if_undone(self, slices: list[dict], what: str) -> float:
        """Overall rate if these slices had kept their old approval rate, or their old volume."""
        m = self._union(slices)
        if what == "rate":
            return (self.n1 * np.where(m, self.r0, self.r1)).sum() / self.n1.sum()
        old_volume = self.n0 * RECENT_DAYS / BASE_DAYS
        n = np.where(m, old_volume, self.n1)
        return (n * self.r1).sum() / n.sum()

    def recovered(self, slices: list[dict], what: str) -> float:
        drop = self.before - self.after
        return 0.0 if drop <= 0 else (self.rate_if_undone(slices, what) - self.after) / drop

    def leftover(self, slices: list[dict], what: str) -> float:
        """Drop still unexplained once these slices are undone, in units of normal noise."""
        noise = self.daily_rate[:BASE_DAYS].std(ddof=1) * np.sqrt(1 / BASE_DAYS + 1 / RECENT_DAYS)
        return (self.before - self.rate_if_undone(slices, what)) / noise

    def too_broad(self, s: dict, what: str, others: list[dict] = ()) -> bool:
        """True when one narrower part explains nearly all that the slice adds beyond the others."""
        others = list(others)
        rest = self.recovered(others, what) if others else 0.0
        adds = lambda part: self.recovered([*others, part], what) - rest
        whole, size = adds(s), self.n0[mask(s)].sum()
        for dim in DIM_NAMES:
            if dim in s:
                continue
            for value in DIMS[dim]:
                part = {**s, dim: value}
                if self.n0[mask(part)].sum() < 0.7 * size and adds(part) > 0.85 * whole:
                    return True
        return False
