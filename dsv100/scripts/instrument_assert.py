#!/usr/bin/env python3
"""Instrument the spec-decode accounting in site-packages only.

Three warning-only probes, no behaviour change:

  gpu_model_runner._prepare_inputs : rolling history per request of
      (computed, scheduled, num_tokens, prompt, discarded), so the steps
      leading up to a bad attach can be read after the fact.
  scheduler.update_from_output : what each long-prompt request appended.
  gpu_model_runner spec metadata : dump the rolling history for a short attach.

Site-packages is what env.sh puts first on PYTHONPATH, so this is the running
copy; src-pp2 stays clean.

Usage: instrument_assert.py <site-packages>/vllm [--revert]
"""
import sys
from pathlib import Path

MARK_BEGIN = "# --- T07 DEBUG INSTRUMENT BEGIN ---"
MARK_END = "# --- T07 DEBUG INSTRUMENT END ---"

# ---------------------------------------------------------------- runner
DISCARD_ANCHOR = "        self._copy_buffer_to_gpu(self.discard_request_mask, num_reqs)\n"

DISCARD_INSTR = f'''{MARK_BEGIN}
        try:
            _hist = getattr(self, "_t07_hist", None)
            if _hist is None:
                _hist = self._t07_hist = {{}}
            for _i in range(num_reqs):
                _rid = self.input_batch.req_ids[_i]
                _req = self.requests.get(_rid)
                _hist.setdefault(_rid, []).append(
                    (
                        int(self.input_batch.num_computed_tokens_cpu[_i]),
                        int(num_scheduled_tokens[_i]),
                        int(_req.num_tokens) if _req is not None else -1,
                        int(self.input_batch.num_prompt_tokens[_i]),
                        bool(self.discard_request_mask.np[_i]),
                    )
                )
                del _hist[_rid][:-6]
        except Exception as _e:
            logger.warning("T07DBG history failed: %r", _e)
{MARK_END}
'''

RUNNER_ANCHOR = "                # request's hidden states.\n"

RUNNER_INSTR = f'''{MARK_BEGIN}
                if num_scheduled_tokens[req_idx] < draft_len + 1:
                    _batch = self.input_batch
                    logger.warning(
                        "T07DBG runner short-spec req=%s rank=%s/%s "
                        "sched=%d draft=%d tokens_no_spec=%d computed=%d "
                        "prompt=%d hist=%s",
                        req_id,
                        get_pp_group().rank_in_group,
                        get_pp_group().world_size,
                        int(num_scheduled_tokens[req_idx]),
                        draft_len,
                        int(_batch.num_tokens_no_spec[req_idx]),
                        int(_batch.num_computed_tokens_cpu[req_idx]),
                        int(_batch.num_prompt_tokens[req_idx]),
                        getattr(self, "_t07_hist", {{}}).get(req_id),
                    )
{MARK_END}
'''

# -------------------------------------------------------------- scheduler
SCHED_ANCHOR = "            num_output_tokens_before = len(request._output_token_ids)\n"

SCHED_INSTR = f'''{MARK_BEGIN}
            if request.num_prompt_tokens > 8192:
                logger.warning(
                    "T07DBG sched-output req=%.8s scheduled=%d generated=%d "
                    "out_before=%d computed=%d num_tokens=%d prompt=%d "
                    "prefill=%s spec_len=%d",
                    req_id,
                    num_tokens_scheduled,
                    len(generated_token_ids or ()),
                    num_output_tokens_before,
                    request.num_computed_tokens,
                    request.num_tokens,
                    request.num_prompt_tokens,
                    request.is_prefill_chunk,
                    len(request.spec_token_ids),
                )
{MARK_END}
'''


def strip_marks(src: str) -> str:
    while MARK_BEGIN in src:
        start = src.index(MARK_BEGIN)
        end = src.index(MARK_END, start) + len(MARK_END)
        if src[end : end + 1] == "\n":
            end += 1
        src = src[:start] + src[end:]
    return src


def apply(path: Path, edits: list[tuple[str, str]], revert: bool) -> str:
    src = path.read_text()
    had = MARK_BEGIN in src
    src = strip_marks(src)
    if revert:
        path.write_text(src)
        return "reverted" if had else "clean"
    for anchor, payload in edits:
        if anchor not in src:
            raise SystemExit(f"anchor not found in {path}: {anchor!r}")
        src = src.replace(anchor, anchor + payload, 1)
    path.write_text(src)
    return "patched"


if __name__ == "__main__":
    sp = Path(sys.argv[1])
    revert = "--revert" in sys.argv
    print(
        "scheduler.py:",
        apply(sp / "v1/core/sched/scheduler.py", [(SCHED_ANCHOR, SCHED_INSTR)], revert),
    )
    print(
        "gpu_model_runner.py:",
        apply(
            sp / "v1/worker/gpu_model_runner.py",
            [(DISCARD_ANCHOR, DISCARD_INSTR), (RUNNER_ANCHOR, RUNNER_INSTR)],
            revert,
        ),
    )
