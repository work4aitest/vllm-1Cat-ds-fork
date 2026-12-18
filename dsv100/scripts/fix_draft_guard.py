"""Widen the V4.1 draft MoE row guard from 5 to 15.

The docstring has always said "At most fifteen native TC rows"; the guard
below it only admitted five. Under VLLM_V41_MULTI_SEQ the DFlash profile run
asks for max_num_seqs * num_query_per_req = 3 * 5 = 15 rows, so the stale
guard aborts engine init. The DENSE/DENSE route issues one M=1 GEMM per slot,
so the batch size never reaches a kernel: only the guard needed fixing.
"""

import sys

PATH = sys.argv[1]

OLD = """    def _apply_v41_draft(self, layer, x, probabilities, ids):
        \"\"\"At most fifteen native TC rows, with probability before down FP16.\"\"\"
        if not 1 <= x.shape[0] <= 5 or layer.swiglu_limit != 10.0:
            raise ValueError("V4.1 draft experts require M1..5 and clamp 10")
"""

NEW = """    def _apply_v41_draft(self, layer, x, probabilities, ids):
        \"\"\"At most fifteen native TC rows, with probability before down FP16.\"\"\"
        if not 1 <= x.shape[0] <= 15 or layer.swiglu_limit != 10.0:
            raise ValueError("V4.1 draft experts require M1..15 and clamp 10")
"""

src = open(PATH).read()
hits = src.count(OLD)
if hits != 1:
    print(f"expected exactly one match, found {hits}", file=sys.stderr)
    sys.exit(1)
open(PATH, "w").write(src.replace(OLD, NEW))
print("patched", PATH)
