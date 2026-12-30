import sqlite3

import pytest
from pydantic import ValidationError

from alibi.data import KINDS, make_case
from alibi.evidence import CaseFile
from alibi.gate import Verdict, check


def open_case(kind, seed=1):
    case = make_case(kind, seed)
    files = CaseFile(case.db)
    files.overview()
    return case, files


def claim(kind, slices, **kw):
    return Verdict(**{"kind": kind, "slices": slices, "summary": "", "evidence": ["Q1"], **kw})


@pytest.mark.parametrize("kind", KINDS)
def test_true_cause_passes(kind):
    case, files = open_case(kind)
    truth = case.truth
    assert check(claim(truth["kind"], truth["slices"], change_id=truth["change_id"]), files) == []


def test_too_broad_and_too_narrow_are_rejected():
    _, files = open_case("fraud_rule")
    truth = make_case("fraud_rule", 1).truth["slices"][0]
    assert any("too broad" in p for p in check(claim("rate_drop", [{"segment": "new"}]), files))
    assert any("recovers only" in p for p in check(claim("rate_drop", [{**truth, "region": "West"}]), files))


def test_innocent_slice_has_an_alibi():
    case, files = open_case("outage")
    guilty = case.truth["slices"][0]
    other = {"issuer": "Issuer A" if guilty["issuer"] != "Issuer A" else "Issuer B"}
    assert any("alibi" in p for p in check(claim("rate_drop", [guilty, other]), files))


def test_half_of_a_double_cause_is_not_enough():
    for seed in range(6):
        case, files = open_case("double", seed)
        for s in case.truth["slices"]:
            assert check(claim("rate_drop", [s]), files)


def test_noise_cannot_be_blamed_on_anything():
    _, files = open_case("noise")
    assert any("noise" in p for p in check(claim("rate_drop", [{"issuer": "Issuer A"}]), files))


def test_missing_data_must_be_ruled_out_first():
    case, files = open_case("data_gap")
    assert any("did not load" in p for p in check(claim("rate_drop", case.truth["slices"]), files))


def test_invented_numbers_and_evidence_are_rejected():
    _, files = open_case("noise")
    v = claim("no_real_change", [], summary="We lost 98,765 approvals.", evidence=["Q1", "Q9"])
    problems = " ".join(check(v, files))
    assert "98,765" in problems and "Q9" in problems


def test_change_at_the_wrong_time_is_rejected():
    case, files = open_case("release")
    old = case.db.execute("SELECT change_id FROM change_log ORDER BY day LIMIT 1").fetchone()[0]
    assert any("wrong time" in p for p in check(claim("rate_drop", case.truth["slices"], change_id=old), files))


def test_unknown_or_empty_slices_are_invalid():
    for bad in ({}, {"issuer": "Issuer Z"}, {"planet": "Mars"}):
        with pytest.raises(ValidationError):
            claim("rate_drop", [bad])


@pytest.mark.parametrize("query", ["DELETE FROM daily", "DROP TABLE daily", "PRAGMA writable_schema=1",
                                   "ATTACH DATABASE 'x.db' AS x", "SELECT 1; SELECT 2"])
def test_sql_is_read_only(query):
    _, files = open_case("noise")
    with pytest.raises((sqlite3.Error, sqlite3.Warning)):
        files.sql(query)
    assert files.sql("SELECT COUNT(*) AS n FROM daily")["rows"][0]["n"] > 0


def test_runaway_sql_is_stopped():
    _, files = open_case("noise")
    with pytest.raises(sqlite3.OperationalError):
        files.sql("WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM r) SELECT COUNT(*) FROM r", seconds=0.2)


def test_database_does_not_contain_the_answer():
    case, _ = open_case("outage")
    tables = {r[0] for r in case.db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert tables == {"daily", "feed_loads", "change_log"}
