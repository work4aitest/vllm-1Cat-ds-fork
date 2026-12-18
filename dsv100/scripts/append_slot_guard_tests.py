"""Append the prefill-skip guard tests to tests/v1/core/test_v41_multi_seq.py.

Idempotent. The guard is the 0051 rule ported into T07's per-slot records:
a request freed inside or just after its skipped prefill chunks leaves window
rings that no same-session hit may read, so its slot must keep no record.
"""

import sys

PATH = sys.argv[1]

BLOCK = '''
# -- prefill-skip guard on the per-slot session records (0051 port) ---------
def _skipped_req(req_id, prompt_len, computed=0):
    return SimpleNamespace(
        request_id=req_id,
        all_token_ids=list(range(prompt_len)),
        num_computed_tokens=computed,
        num_prompt_tokens=prompt_len,
    )


def test_slot_record_refused_inside_skipped_prefill_chunks():
    """A request freed inside its skipped chunks must leave no session record.

    KVCacheManager.free refuses the record outright in that case
    (prefill_skip.session_record_ok). The slot table needs the same rule, or
    the next same-session request would read rows the skip left unpublished
    from the window rings as if they were exact.
    """
    rows = 3072
    table = V41SlotTable(2, 128, record_sessions=True, skip_rows=rows)
    early = _skipped_req("a", prompt_len=10000)
    assert table.assign(early) == 0
    early.num_computed_tokens = 9000  # inside the skipped chunk
    table.release(early)
    assert table.records[0] is None
    # With no record the slot advertises nothing a hit could continue.
    follow_up = _skipped_req("b", prompt_len=10050)
    assert not table.session_hit(follow_up, 8998)


def test_slot_record_kept_once_past_the_skip_minimum():
    rows = 3072
    table = V41SlotTable(2, 128, record_sessions=True, skip_rows=rows)
    done = _skipped_req("a", prompt_len=10000)
    assert table.assign(done) == 0
    done.num_computed_tokens = 10000  # finished the prompt
    table.release(done)
    assert table.records[0] == (list(range(10000)), 10000)


def test_slot_record_guard_off_without_the_knob():
    """skip_rows=0 is the pre-0051 behaviour: record unconditionally."""
    table = V41SlotTable(2, 128, record_sessions=True)
    req = _skipped_req("a", prompt_len=10000)
    assert table.assign(req) == 0
    req.num_computed_tokens = 9000
    table.release(req)
    assert table.records[0] == (list(range(10000)), 9000)
'''

src = open(PATH).read()
if "test_slot_record_refused_inside_skipped_prefill_chunks" in src:
    print("already applied")
    sys.exit(0)

if "from types import SimpleNamespace" not in src:
    print("SimpleNamespace import missing", file=sys.stderr)
    sys.exit(1)

if not src.endswith("\n"):
    src += "\n"
open(PATH, "w").write(src + BLOCK)
print("appended")
