"""Offline check: does multi_seq_decision pass every gate for the intended config?

Reads only attributes, so no CUDA context and no GPU memory are touched.
Usage: probe_gate.py <mode: current|target>
"""

import os
import sys
from types import SimpleNamespace

mode = sys.argv[1] if len(sys.argv) > 1 else "target"

# --- the knobs the A path would change -------------------------------------
if mode == "target":
    os.environ["VLLM_V41_MULTI_SEQ"] = "1"
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    max_num_seqs = 3
else:  # current production
    os.environ.pop("VLLM_V41_MULTI_SEQ", None)
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    max_num_seqs = 1

from vllm.v1.core.sched.pp_keep_batch import pp_keep_batch_decision
from vllm.v1.core.sched.v41_multi_seq import (
    is_v41_model,
    multi_seq_decision,
    multi_seq_requested,
)

# --- a VllmConfig-shaped stub carrying serve-pp2.yaml's values --------------
speculative_config = SimpleNamespace(
    method="dspark",
    use_ngram_gpu=lambda: False,
    use_dflash_ddtree=lambda: False,
)

cfg = SimpleNamespace(
    use_v2_model_runner=os.environ["VLLM_USE_V2_MODEL_RUNNER"] == "1",
    parallel_config=SimpleNamespace(
        pipeline_parallel_size=2,
        tensor_parallel_size=4,
        distributed_executor_backend="mp",
    ),
    scheduler_config=SimpleNamespace(
        max_num_seqs=max_num_seqs,
        async_scheduling=False,
    ),
    model_config=SimpleNamespace(
        hf_text_config=SimpleNamespace(model_type="deepseek_v41_text"),
        enable_prompt_embeds=0,
        runner_type="generate",
        is_hybrid=False,
    ),
    speculative_config=speculative_config,
    kv_transfer_config=None,
    ec_transfer_config=None,
    lora_config=None,
)

print(f"mode={mode}")
print(f"  VLLM_V41_MULTI_SEQ={os.environ.get('VLLM_V41_MULTI_SEQ')!r}")
print(f"  VLLM_USE_V2_MODEL_RUNNER={os.environ.get('VLLM_USE_V2_MODEL_RUNNER')!r}")
print(f"  max_num_seqs={max_num_seqs}")
print(f"  VLLM_V41_TRUNC_CUTOFF={os.environ.get('VLLM_V41_TRUNC_CUTOFF')!r}")
print(f"  requested={multi_seq_requested()}")
print(f"  is_v41_model={is_v41_model(cfg)}")

enabled, reason = multi_seq_decision(cfg)
print(f"  multi_seq_decision={enabled}  reason={reason!r}")

keep, keep_reason = pp_keep_batch_decision(cfg)
print(f"  pp_keep_batch={keep}  reason={keep_reason!r}")

sys.exit(0 if enabled == (mode == "target") else 1)
