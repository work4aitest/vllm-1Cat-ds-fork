"""Wire the 0051 prefill-skip guard into T07's per-slot session records.

T07's V41SlotTable.release() records (tokens, computed) unconditionally. The
single-slot path (KVCacheManager.free + prefill_skip.session_record_ok) refuses
that record when a request was freed inside or just after its skipped prefill
chunks, because layers 21+ hold unpublished ring rows there. Without the same
rule per slot, a multi-slot run would advertise those rows as exact and the
next same-session request would read them (silent wrong answer, not a crash).

Idempotent: re-running is a no-op once applied.
"""

import sys

PATH = sys.argv[1]

OLD_INIT = """    def __init__(self, num_slots: int, ring_reach: int, record_sessions: bool):
        if not 1 <= num_slots <= MAX_SLOTS:
            raise ValueError(f"{KNOB}: {num_slots} slots (supported 1..{MAX_SLOTS})")
        self.num_slots = num_slots
        self.ring_reach = ring_reach
        self.record_sessions = record_sessions
"""

NEW_INIT = '''    def __init__(
        self,
        num_slots: int,
        ring_reach: int,
        record_sessions: bool,
        skip_rows: int = 0,
    ):
        if not 1 <= num_slots <= MAX_SLOTS:
            raise ValueError(f"{KNOB}: {num_slots} slots (supported 1..{MAX_SLOTS})")
        self.num_slots = num_slots
        self.ring_reach = ring_reach
        self.record_sessions = record_sessions
        # VLLM_V41_PREFILL_SKIP_ROWS of the serving config: a request freed
        # inside or just after its skipped prefill chunks leaves window rings
        # no hit may read (prefill_skip.py:session_record_ok). 0 disables the
        # rule, which is the pre-0051 behaviour.
        self.skip_rows = skip_rows
'''

OLD_RELEASE = '''    def release(self, request: Request) -> None:
        """Blocks freed (finish, abort, preemption): record and free the slot."""
'''

NEW_RELEASE = '''    def _record_is_sound(self, request: Request) -> bool:
        """Whether this request's rings may serve a same-session hit.

        KVCacheManager.free applies prefill_skip.session_record_ok before it
        keeps ``_v41_last``; the slots need the same rule or a slot would
        advertise rows the skip left unpublished.
        """
        if not self.skip_rows:
            return True
        from vllm.models.deepseek_v41 import prefill_skip

        return prefill_skip.session_record_ok(
            request.num_computed_tokens,
            request.num_prompt_tokens,
            self.skip_rows,
        )

    def release(self, request: Request) -> None:
        """Blocks freed (finish, abort, preemption): record and free the slot."""
'''

OLD_RECORD = """        self.owner[slot] = None
        if self.record_sessions:
            self.records[slot] = (
                list(request.all_token_ids),
                request.num_computed_tokens,
            )
        else:
            self.records[slot] = None
"""

NEW_RECORD = """        self.owner[slot] = None
        if self.record_sessions and self._record_is_sound(request):
            self.records[slot] = (
                list(request.all_token_ids),
                request.num_computed_tokens,
            )
        else:
            self.records[slot] = None
"""

OLD_SCHED = """    def __init__(self, num_slots: int, ring_reach: int, record_sessions: bool):
        self.slots = V41SlotTable(num_slots, ring_reach, record_sessions)
"""

NEW_SCHED = '''    def __init__(
        self,
        num_slots: int,
        ring_reach: int,
        record_sessions: bool,
        skip_rows: int = 0,
    ):
        self.slots = V41SlotTable(num_slots, ring_reach, record_sessions, skip_rows)
'''

src = open(PATH).read()

if "_record_is_sound" in src:
    print("already applied")
    sys.exit(0)

for old, new, label in (
    (OLD_INIT, NEW_INIT, "V41SlotTable.__init__"),
    (OLD_RELEASE, NEW_RELEASE, "release"),
    (OLD_RECORD, NEW_RECORD, "record"),
    (OLD_SCHED, NEW_SCHED, "V41SchedulerMultiSeq.__init__"),
):
    if old not in src:
        print(f"MISSING anchor: {label}", file=sys.stderr)
        sys.exit(1)
    src = src.replace(old, new, 1)

open(PATH, "w").write(src)
print("applied")
