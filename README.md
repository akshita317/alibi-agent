# Alibi

**An AI agent that finds why a business metric dropped, and cannot blame a cause until it proves it.**

"Approvals are down this week. Why?" An LLM will always give a confident answer. Often it picks the segment that
fell most, or whatever was released that morning. Alibi makes the agent earn its answer: before a verdict is
reported, code recomputes it from the data and asks one question.

> If we undo this cause, does the metric come back?

If not, the verdict is rejected with a reason and the agent keeps investigating. If it never finds a cause that holds,
it says so and hands over to a person.

## Example

New customers on browser checkout are being declined by a tightened fraud rule.

| The agent says | The gate says |
|---|---|
| "It's new customers" | Rejected. Too broad: a narrower part explains nearly all of the effect |
| "It's new customers, on web, in the West" | Rejected. Undoing this does not recover enough of the drop |
| "It's new customers on web" | Accepted |

## Where a business would use it

The bundled data is card payments, where each case type is a real kind of incident:

| Case | What happened | What a wrong answer costs |
|---|---|---|
| `outage` | One issuer declines more | Chasing your own release while the bank is down |
| `fraud_rule` | A rule hits one customer group on one channel | Good customers keep getting declined |
| `release` | A payment SDK upgrade hurts one channel | Slow rollback |
| `mix_shift` | A campaign brings in riskier traffic. No approval rate got worse | Loosening a fraud rule that was working |
| `data_gap` | A settlement file loaded partly | Waking up engineers for a reporting error |
| `noise` | Nothing happened | A week spent explaining randomness |
| `double` | Two causes at once | Fixing one and closing the ticket |

The same method suits any rate that can be split by segment, such as campaign conversion, on-time delivery, or claim
approval. The table and column names here are fixed to the payments example, so another dataset needs changes in
`data.py` and `evidence.py`.

## How it works

```mermaid
flowchart LR
    Q["Why is the rate down?"] --> A[Claude tool loop]
    A <--> T["Tools: overview, compare slices,<br/>read-only SQL, undo test"]
    A -->|submit verdict| G{Gate: plain code}
    G -->|rejected, with reasons| A
    G -->|accepted| R[Report]
    A -->|4 failed submissions| H[A person looks]
```

The gate (`alibi/gate.py`) contains no LLM. It checks that:

1. the drop is bigger than ordinary day-to-day noise
2. the data loaded fully, before the business is blamed
3. undoing the cause recovers at least 70% of the drop, and what is left is only noise
4. the cause is not too broad, and every slice named is needed
5. a blamed change happened at the right time
6. every number in the summary appears in evidence the agent cites

The gate never sees the planted answer. SQL is limited to reading, with time and row limits.

## Results

Causes are planted in synthetic data, so answers can be graded. Thresholds were set on separate development seeds.

**Can a wrong answer get past the gate?** I submitted every one- and two-filter accusation on 70 held-out cases:

| | |
|---|---|
| Wrong accusations accepted | **0 of 20,590** |
| True cause accepted | **70 of 70** |

**Investigators without an LLM**, on 210 held-out cases:

| | Right slices | Wrong blame | Right change-log entry | Everything right |
|---|---|---|---|---|
| Quick look: worst slice plus latest change | 43% | 71% | 21% | 8% |
| Search: try slices until the gate accepts | **100%** | **0%** | 36% | 36% |

Plain search finds *where* the problem is, so an LLM is not needed for that. It cannot find *which change* caused it,
because that means reading that "velocity rule tightened for first-time customers on browser checkout" matches
`segment=new, channel=web`. Reading the log, and explaining the result, is the LLM's job here. **64% of cases are still
open for it to win.**

**The LLM agent has not been scored yet.** Its loop is tested with scripted replies, not live ones.
`alibi eval --who agent` runs the same grading.

## Run

```
pip install -e ".[dev,llm,mcp]"
pytest
alibi solve fraud_rule              # one case, no API key needed
alibi eval --who search             # 210 cases, no API key needed
python -m alibi.audit               # attack the gate

ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
alibi solve mix_shift --who agent
alibi eval --who agent --per-kind 3 # 21 cases, costs API credit
```

The model is `claude-opus-5-6`. Set `ALIBI_MODEL` to change it.

## Use it from an MCP app

`alibi-mcp` is an MCP server, so an app such as Claude Code can investigate. No separate API key is needed, and the gate
still decides what counts as proven. The type of incident is hidden from the app.

```
claude mcp add alibi -- /full/path/to/alibi-mcp
```

Then ask: *"Open case 7 in alibi and find out why the approval rate fell."*

## Limits

- The data is synthetic and cleaner than real data. 100% for search means the method fits these cases, not that it
  would score 100% in production.
- Every drop starts on the first day of the recent window. Real incidents need the start date found first.
- The undo test shows a slice accounts for the drop. It does not prove that a change-log entry caused it, so that link
  is only checked for timing and stays a hypothesis.
- The number check confirms a figure exists in the cited evidence, not that the sentence uses it correctly.
- Causes that need three or more filters are not covered by search or the audit.
