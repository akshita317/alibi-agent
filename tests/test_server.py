"""Starts the real server as a separate process and talks to it over MCP."""
import asyncio
import json
import random
import sys

from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

from alibi.data import KINDS, make_case


def test_an_investigation_over_mcp():
    number = next(n for n in range(50) if random.Random(n).choice(KINDS) == "fraud_rule")
    truth = make_case("fraud_rule", 5000 + number).truth

    async def go():
        params = StdioServerParameters(command=sys.executable, args=["-m", "alibi.server"])
        async with Client(stdio_client(params)) as client:
            async def call(tool, **kw):
                r = await client.call_tool(tool, {"case": number, **kw})
                assert not r.is_error, r.content
                return json.loads(r.content[0].text)

            assert {t.name for t in (await client.list_tools()).tools} == {
                "open_case", "compare_slices", "run_sql", "undo_test", "submit_verdict"}
            assert "error" in await call("compare_slices", dimension="issuer")
            opened = await call("open_case")
            assert "fraud" not in json.dumps(opened)
            assert "error" in await call("open_case")  # reopening would reset the number of tries
            assert "error" in await call("run_sql", query="DELETE FROM daily")
            assert "error" in await call("undo_test", slices=[{"planet": "Mars"}], undo="rate")
            claim = dict(kind="rate_drop", summary="Done.", evidence=[opened["evidence_id"]])
            wrong = await call("submit_verdict", slices=[{"segment": "new"}], **claim)
            assert wrong["tries_left"] == 3
            right = await call("submit_verdict", slices=truth["slices"], **claim)
            assert right["accepted"]["slices"] == truth["slices"]
            assert "closed" in (await call("submit_verdict", slices=truth["slices"], **claim))["error"]
    asyncio.run(go())
