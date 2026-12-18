"""Pass the config's prefill-skip row count into V41SchedulerMultiSeq.

Without this the slots get skip_rows=0 and record sessions that the skip left
unpublished -- the guard added to v41_multi_seq.py would never fire.
"""

import sys

PATH = sys.argv[1]

OLD = """        self.v41_multi_seq = V41SchedulerMultiSeq(
            self.max_num_running_reqs,
            kv_cache_manager._V41_RING_REACH,
            kv_cache_manager._V41_SESSION_PREFIX,
        )
"""

NEW = """        self.v41_multi_seq = V41SchedulerMultiSeq(
            self.max_num_running_reqs,
            kv_cache_manager._V41_RING_REACH,
            kv_cache_manager._V41_SESSION_PREFIX,
            kv_cache_manager._V41_PREFILL_SKIP_ROWS,
        )
"""

src = open(PATH).read()
if "kv_cache_manager._V41_PREFILL_SKIP_ROWS," in src:
    print("already applied")
    sys.exit(0)
if OLD not in src:
    print("anchor missing", file=sys.stderr)
    sys.exit(1)
open(PATH, "w").write(src.replace(OLD, NEW, 1))
print("applied")
