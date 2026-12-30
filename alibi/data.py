"""Synthetic card-payment incidents with a known, planted cause.

The database never contains the answer. The answer lives only in Case.truth,
which the grader reads and the investigators do not.
"""
import itertools
import sqlite3
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

DIMS = {
    "issuer": ["Issuer A", "Issuer B", "Issuer C", "Issuer D", "Issuer E"],
    "segment": ["new", "returning", "premium"],
    "channel": ["app", "web", "in_store"],
    "region": ["North", "South", "East", "West"],
}
DIM_NAMES = list(DIMS)
CELLS = list(itertools.product(*DIMS.values()))
BASE_DAYS, RECENT_DAYS = 28, 7
START = date(2026, 1, 5)
KINDS = ["outage", "fraud_rule", "release", "mix_shift", "data_gap", "noise", "double"]

SHARES = {
    "issuer": [0.30, 0.25, 0.20, 0.15, 0.10],
    "segment": [0.25, 0.55, 0.20],
    "channel": [0.45, 0.30, 0.25],
    "region": [0.30, 0.27, 0.23, 0.20],
}
LOGIT = {
    "issuer": [0.10, 0.00, -0.05, 0.05, -0.10],
    "segment": [-0.75, 0.15, 0.55],
    "channel": [0.10, -0.35, 0.45],
    "region": [0.05, 0.00, -0.05, 0.00],
}
DECOYS = [
    "New homepage banner for the festive sale",
    "Font and colour refresh on the help centre",
    "Finance moved the monthly close report to a new template",
    "Referral bonus copy updated in marketing emails",
    "Office VPN certificates rotated",
    "Support chat hours extended to 10pm",
    "Statement PDF layout updated",
    "Data team renamed two internal dashboards",
]
SEGMENT_WORDS = {"new": "first-time customers", "returning": "repeat customers", "premium": "top-tier cardholders"}
CHANNEL_WORDS = {"app": "the mobile app", "web": "browser checkout", "in_store": "point-of-sale terminals"}


@dataclass
class Case:
    case_id: str
    kind: str
    db: sqlite3.Connection
    truth: dict  # {"kind", "slices", "change_id"}


def day(i: int) -> str:
    return (START + timedelta(days=i)).isoformat()


def mask(filters: dict) -> np.ndarray:
    """Which cells fall inside a slice such as {"segment": "new", "channel": "web"}."""
    out = np.ones(len(CELLS), dtype=bool)
    for dim, value in filters.items():
        i = DIM_NAMES.index(dim)
        out &= np.array([c[i] == value for c in CELLS])
    return out


def make_case(kind: str, seed: int) -> Case:
    rng = np.random.default_rng([KINDS.index(kind), seed])
    pick = lambda dim: str(rng.choice(DIMS[dim]))
    days = BASE_DAYS + RECENT_DAYS

    weight = np.array([np.prod([SHARES[d][DIMS[d].index(v)] for d, v in zip(DIM_NAMES, c)]) for c in CELLS])
    logit = 1.9 + np.array([sum(LOGIT[d][DIMS[d].index(v)] for d, v in zip(DIM_NAMES, c)) for c in CELLS])
    logit = logit + rng.normal(0, 0.05, len(CELLS))
    weekday = np.array([1.0, 0.95, 0.97, 1.0, 1.15, 1.25, 1.1])
    volume = 60_000 * weight[None, :] * weekday[np.arange(days) % 7][:, None]
    logits = logit[None, :] + rng.normal(0, 0.02, days)[:, None]
    recent = np.arange(days) >= BASE_DAYS
    slices, true_change, lost_rows = [], None, None

    def hurt(filters, amount):
        logits[np.ix_(recent, mask(filters))] -= amount
        slices.append(filters)

    if kind == "outage":
        f = {"issuer": pick("issuer")}
        hurt(f, rng.uniform(0.7, 1.1))
        if rng.random() < 0.5:  # otherwise nobody logged it, and the right answer is "not in the log"
            true_change = f"{f['issuer']} moved its authorisation servers to a new data centre"
    elif kind == "fraud_rule":
        f = {"segment": "new", "channel": pick("channel")}
        hurt(f, rng.uniform(1.0, 1.5))
        true_change = f"Velocity rule VR tightened for {SEGMENT_WORDS['new']} on {CHANNEL_WORDS[f['channel']]}"
    elif kind == "release":
        f = {"channel": pick("channel")}
        hurt(f, rng.uniform(0.5, 0.8))
        true_change = f"Payment SDK upgraded on {CHANNEL_WORDS[f['channel']]}"
    elif kind == "mix_shift":
        f = {"segment": "new", "channel": "web"}
        volume[np.ix_(recent, mask(f))] *= rng.uniform(3.0, 4.5)
        slices.append(f)
        true_change = "Paid acquisition campaign launched, landing visitors on browser checkout to open an account"
    elif kind == "data_gap":
        f = {"region": pick("region")}
        lost_rows = rng.uniform(0.15, 0.30)
        slices.append(f)
        true_change = f"Settlement file transfer for {f['region']} moved to a new job scheduler"
    elif kind == "double":
        hurt({"issuer": pick("issuer")}, rng.uniform(0.8, 1.1))
        hurt({"segment": "new", "channel": pick("channel")}, rng.uniform(1.0, 1.4))

    attempts = rng.poisson(volume)
    approvals = rng.binomial(attempts, 1 / (1 + np.exp(-logits)))
    if kind == "data_gap":
        ix = np.ix_(recent, mask(slices[0]))
        approvals[ix] = rng.binomial(approvals[ix], 1 - lost_rows)

    db = sqlite3.connect(":memory:", check_same_thread=False)
    db.executescript("""
        CREATE TABLE daily (day TEXT, issuer TEXT, segment TEXT, channel TEXT, region TEXT,
                            attempts INTEGER, approvals INTEGER);
        CREATE TABLE feed_loads (day TEXT, region TEXT, expected_rows INTEGER, loaded_rows INTEGER);
        CREATE TABLE change_log (change_id TEXT, day TEXT, description TEXT);
    """)
    db.executemany("INSERT INTO daily VALUES (?,?,?,?,?,?,?)", [
        (day(d), *c, int(attempts[d, j]), int(approvals[d, j])) for d in range(days) for j, c in enumerate(CELLS)])
    for d in range(days):
        for region in DIMS["region"]:
            expected = int(attempts[d, mask({"region": region})].sum())
            share = 1.0
            if kind == "data_gap" and recent[d] and region == slices[0]["region"]:
                share = 1 - lost_rows
            db.execute("INSERT INTO feed_loads VALUES (?,?,?,?)", (day(d), region, expected, round(expected * share)))

    # The real change, when it was logged, and two unrelated ones all land within
    # the same three days, so timing alone cannot tell them apart.
    near = lambda: BASE_DAYS - int(rng.integers(0, 3))
    decoys = list(rng.permutation(DECOYS))
    log = [(near(), decoys[0]), (near(), decoys[1])]
    log += [(int(rng.integers(3, BASE_DAYS - 4)), t) for t in decoys[2:5]]
    if true_change:
        log.append((near(), true_change))
    change_id = None
    order = rng.permutation(len(log))
    for n, i in enumerate(sorted(order, key=lambda i: log[i][0]), 1):
        cid = f"CH-{n:02d}"
        db.execute("INSERT INTO change_log VALUES (?,?,?)", (cid, day(log[i][0]), str(log[i][1])))
        if log[i][1] == true_change:
            change_id = cid
    db.commit()

    verdict = {"mix_shift": "mix_shift", "data_gap": "data_problem", "noise": "no_real_change"}.get(kind, "rate_drop")
    return Case(f"{kind}-{seed}", kind, db, {"kind": verdict, "slices": slices, "change_id": change_id})
