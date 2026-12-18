"""Append the base-row tests for V41SchedulerMultiSeq.can_run.

Idempotent. The rule under test: a step runs one base row plus its drafts, so
the runner requires ``num_scheduled_tokens >= draft_len + 1``. Under PP the
next step is scheduled before the previous one's sampled token is appended
(engine/core.py:631 schedules before :724 updates), which leaves
``num_tokens == num_computed_tokens`` while ``spec_token_ids`` already holds
that step's drafts. Counting drafts in the admission test let such a request
through and the runner then saw fewer rows than ``draft_len + 1``.
"""

import sys

PATH = sys.argv[1]

BLOCK = '''
# -- the base row a step must carry under its drafts -----------------------
def _decode_req(req_id, tokens, computed, drafts=0):
    req = SimpleNamespace(
        request_id=req_id,
        num_tokens=tokens,
        num_computed_tokens=computed,
        num_output_placeholders=0,
        next_decode_eligible_step=0,
    )
    # can_run must not read spec_token_ids: counting drafts is the bug.
    req.num_tokens_with_spec = tokens + drafts
    return req


def test_can_run_refuses_drafts_without_a_base_row():
    """num_tokens == num_computed_tokens means no base row landed yet.

    The drafts attached for the in-flight step must not count as work: the
    runner asserts num_scheduled_tokens >= draft_len + 1 and would see 5 rows
    for a 5-draft request with no base row.
    """
    req = _decode_req("a", tokens=10384, computed=10384, drafts=5)
    assert not V41SchedulerMultiSeq.can_run(req, current_step=10)


def test_can_run_admits_once_the_sampled_token_is_appended():
    """One appended token is the base row: it runs with all five drafts."""
    req = _decode_req("a", tokens=10385, computed=10384, drafts=5)
    assert V41SchedulerMultiSeq.can_run(req, current_step=10)


def test_can_run_refuses_a_prefill_chunk_in_flight():
    """Token budget spent on a chunk: nothing computed, nothing to verify."""
    req = _decode_req("a", tokens=10384, computed=8180, drafts=0)
    assert not V41SchedulerMultiSeq.can_run(req, current_step=10)


def test_can_run_refuses_before_the_next_eligible_step():
    """PP wait: the step that would carry this request's token is in flight."""
    req = _decode_req("a", tokens=10385, computed=10384, drafts=5)
    req.next_decode_eligible_step = 11
    assert not V41SchedulerMultiSeq.can_run(req, current_step=10)
'''

src = open(PATH).read()
if "test_can_run_refuses_drafts_without_a_base_row" in src:
    print("already applied")
    sys.exit(0)

if "from types import SimpleNamespace" not in src:
    print("SimpleNamespace import missing", file=sys.stderr)
    sys.exit(1)

if not src.endswith("\n"):
    src += "\n"
with open(PATH, "w") as f:
    f.write(src + BLOCK)
print("appended")
