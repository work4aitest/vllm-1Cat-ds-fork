"""Build the real VllmConfig for the A-path candidate, without a GPU allocation.

This exercises config validation (V41's own hard checks, the V2 runner
resolution, spec-config checks) and then asks the two knobs for their
decision. It loads the model config and the tokenizer, so it is not free,
but it never allocates GPU memory.
"""

import os
import sys

os.environ.setdefault("VLLM_V41_MULTI_SEQ", "1")
os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "0")
os.environ.setdefault("VLLM_V41_PP_KEEP_BATCH", "1")

from vllm.entrypoints.openai.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser

profile = sys.argv[1] if len(sys.argv) > 1 else "/tmp/serve-conc.yaml"

parser = FlexibleArgumentParser()
parser = make_arg_parser(parser)
args = parser.parse_args(["--config", profile])

print("parsed config ok; max_num_seqs =", args.max_num_seqs)

from vllm.engine.arg_utils import AsyncEngineArgs

engine_args = AsyncEngineArgs.from_cli_args(args)
cfg = engine_args.create_engine_config()

print("VllmConfig built")
print("  use_v2_model_runner =", cfg.use_v2_model_runner)
print("  max_num_seqs        =", cfg.scheduler_config.max_num_seqs)
print("  pp / tp             =", cfg.parallel_config.pipeline_parallel_size,
      "/", cfg.parallel_config.tensor_parallel_size)
print("  max_num_batched     =", cfg.scheduler_config.max_num_batched_tokens)
print("  async_scheduling    =", cfg.scheduler_config.async_scheduling)
print("  cudagraph_mode      =", cfg.compilation_config.cudagraph_mode)
print("  capture_sizes       =", cfg.compilation_config.cudagraph_capture_sizes)

from vllm.v1.core.sched.pp_keep_batch import pp_keep_batch_decision
from vllm.v1.core.sched.v41_multi_seq import multi_seq_decision

enabled, reason = multi_seq_decision(cfg)
print("  multi_seq_decision  =", enabled, "|", reason)
keep, keep_reason = pp_keep_batch_decision(cfg)
print("  pp_keep_batch       =", keep, "|", keep_reason)

from vllm.v1.spec_decode.static_draft_vocab import resolve_mtp_draft_vocab_config

dv = resolve_mtp_draft_vocab_config(
    cfg.speculative_config.method,
    cfg.parallel_config.tensor_parallel_size,
    cfg.model_config.architecture,
    cfg.model_config.model,
    policy=cfg.speculative_config.sampling_policy,
)
print("  draft prefill_topk  =", dv.prefill_topk)

sys.exit(0 if enabled else 1)
