# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_MULTI_SEQ: serve up to four DeepSeek-V4.1 requests at once.

The V4.1 package keeps per-request state on the device outside the vLLM block
pool: the window rings, the ratio-2 compressor states, the Engram hash
history, the pending commit buffers, the first stage's commit protocol and the
packed long-context KV store (host arena, hot ring, GPU index keys). All of it
is sized for one request, so the model refuses ``max_num_seqs != 1``.

With the knob on, every running request owns one *slot*: a private copy of
that state. A step still runs exactly one request (M <= 6 verify rows, the
fast single-request kernels and their numerics), so nothing in the model's
forward changes. With pipeline parallelism (PP=2) the engine's batch queue
already keeps two steps in flight; two running requests then alternate, one
in each stage, instead of one request leaving a stage idle on every other
step. Three or four requests time-slice the same two stages.

Pieces, all keyed off this module's decision:

- scheduler (``V41SchedulerMultiSeq``): at most one request per step, chosen
  least-recently-scheduled among the running requests that can run, with a
  turn for waiting requests; a slot per running request, released when its
  blocks are freed (finish, abort, preemption), sent to the workers as
  ``SchedulerOutput.v41_slots``; the previous-step record keeps every running
  request the runner holds, so a request's token history is not resent after
  another request's step; one session-prefix record per slot.
- runner (``vllm/v1/worker/v41_multi_seq_runner.py``): binds the step's slot
  before the forward, parks an unscheduled request's token row instead of
  rebuilding it from Python lists, replays one CUDA graph set per slot, and
  hands each step's drafts back with its output.
- model (``vllm/models/deepseek_v41/slots.py``): the slot copies and the
  binding (dictionary swaps, only when the slot changes).

With the knob off, nothing here runs and the one-request path is unchanged.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import vllm.envs as envs

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.request import Request

KNOB = "VLLM_V41_MULTI_SEQ"
MAX_SLOTS = 4
# Slot k > 0 replays CUDA graphs keyed by graph_variant SLOT_VARIANT_BASE - k.
# Negative variants get their own graph memory pool (cuda_graph.py); slot 0
# keeps the default variant, so its graphs are the ones captured today.
SLOT_VARIANT_BASE = -1000
V41_MODEL_TYPE = "deepseek_v41_text"


def multi_seq_requested() -> bool:
    """Whether the knob is set to 1. Any value other than unset, 0 or 1 is an
    error, so a typo cannot leave the operator believing the path ran."""
    value = (envs.VLLM_V41_MULTI_SEQ or "0").strip()
    if value not in ("0", "1"):
        raise ValueError(f"{KNOB} must be 0 or 1, got {value!r}")
    return value == "1"


def is_v41_model(vllm_config: VllmConfig) -> bool:
    model_config = vllm_config.model_config
    if model_config is None:
        return False
    text_config = getattr(model_config, "hf_text_config", None)
    return getattr(text_config, "model_type", None) == V41_MODEL_TYPE


def _unsupported(vllm_config: VllmConfig) -> list[str]:
    """Every configuration this path does not cover, in words."""
    parallel_config = vllm_config.parallel_config
    scheduler_config = vllm_config.scheduler_config
    model_config = vllm_config.model_config
    speculative_config = vllm_config.speculative_config
    problems = []
    max_num_seqs = scheduler_config.max_num_seqs
    if not 1 <= max_num_seqs <= MAX_SLOTS:
        problems.append(f"max_num_seqs={max_num_seqs} (supported: 1..{MAX_SLOTS})")
    if scheduler_config.async_scheduling:
        problems.append(
            "async scheduling (its PP path rebuilds requests from the history "
            "and broadcasts drafts by batch row)"
        )
    if parallel_config.pipeline_parallel_size not in (1, 2):
        problems.append(
            f"pipeline_parallel_size={parallel_config.pipeline_parallel_size}"
        )
    if vllm_config.use_v2_model_runner:
        problems.append("the V2 model runner (VLLM_USE_V2_MODEL_RUNNER)")
    if parallel_config.distributed_executor_backend == "external_launcher":
        problems.append("the external_launcher backend")
    if vllm_config.kv_transfer_config is not None:
        problems.append("a KV connector")
    if vllm_config.ec_transfer_config is not None:
        problems.append("an encoder-cache connector")
    if vllm_config.lora_config is not None:
        problems.append("LoRA")
    if model_config is not None and getattr(model_config, "enable_prompt_embeds", 0):
        problems.append("prompt embeddings")
    if speculative_config is not None:
        if speculative_config.use_ngram_gpu():
            problems.append("ngram_gpu drafting (GPU token tensors per batch row)")
        if speculative_config.use_dflash_ddtree():
            problems.append("dflash_ddtree (tree payloads per batch row)")
    if int(envs.VLLM_V41_TRUNC_CUTOFF or 0):
        problems.append(
            "VLLM_V41_TRUNC_CUTOFF (decided on the previous step's batch, which "
            "can be another request)"
        )
    return problems


def multi_seq_decision(vllm_config: VllmConfig) -> tuple[bool, str]:
    """Return ``(enabled, reason)``; the same answer in every process.

    Knob off: ``(False, "")``. Knob on for a model other than V4.1: ``(False,
    reason)``, the knob is inert. Knob on for V4.1: ``(True, reason)``, or a
    ``ValueError`` naming every unsupported setting (fail closed: never fall
    back silently to a path the operator did not ask for).
    """
    if not multi_seq_requested():
        return False, ""
    if not is_v41_model(vllm_config):
        return False, "the model is not DeepSeek-V4.1"
    problems = _unsupported(vllm_config)
    if problems:
        raise ValueError(
            f"{KNOB}=1 does not support: "
            + "; ".join(problems)
            + f". Unset {KNOB} or change the configuration."
        )
    pp_size = vllm_config.parallel_config.pipeline_parallel_size
    max_num_seqs = vllm_config.scheduler_config.max_num_seqs
    overlap = (
        "two pipeline stages overlap two requests"
        if pp_size == 2
        else "PP=1: requests time-slice one stage (no overlap)"
    )
    return True, (
        f"{max_num_seqs} slot(s), one request per step (M<=6 single-request "
        f"kernels), {overlap}"
    )


def slot_variant(slot: int) -> int:
    """CUDA graph variant of a slot (0 keeps today's graphs)."""
    if not 0 <= slot < MAX_SLOTS:
        raise ValueError(f"{KNOB}: slot {slot} outside 0..{MAX_SLOTS - 1}")
    return 0 if slot == 0 else SLOT_VARIANT_BASE - slot


def _session_tokens_match(request: Request, tokens: Sequence[int], hit: int) -> bool:
    return list(request.all_token_ids)[:hit] == list(tokens[:hit])


class V41SlotTable:
    """Which running request owns which slot, plus one session record per slot.

    A slot's device state continues the last sequence that ran in it, so a
    same-session prefix hit is admissible only in the slot that ran that
    session, and only while the slot is free.
    """

    def __init__(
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
        self.owner: list[str | None] = [None] * num_slots
        self.by_req: dict[str, int] = {}
        # Per slot: (all token ids, num computed tokens) of the last request
        # freed from it, like KVCacheManager._v41_last for one request.
        self.records: list[tuple[list[int], int] | None] = [None] * num_slots
        # Request id -> the free slot its admitted session hit continues.
        self.matched: dict[str, int] = {}

    def slot_of(self, req_id: str) -> int | None:
        return self.by_req.get(req_id)

    def free_slots(self) -> list[int]:
        return [k for k, owner in enumerate(self.owner) if owner is None]

    def session_hit(self, request: Request, hit: int) -> bool:
        """KVCacheManager._v41_session_hit, per slot. Remembers the slot."""
        self.matched.pop(request.request_id, None)
        if hit % 2:
            return False
        for slot in self.free_slots():
            record = self.records[slot]
            if record is None:
                continue
            tokens, processed = record
            if not processed - self.ring_reach <= hit <= processed:
                continue
            if _session_tokens_match(request, tokens, hit):
                self.matched[request.request_id] = slot
                return True
        return False

    def assign(self, request: Request) -> int:
        """Give an admitted (new or resumed) request its slot."""
        req_id = request.request_id
        if req_id in self.by_req:
            raise RuntimeError(f"{KNOB}: request {req_id} already owns a slot")
        free = self.free_slots()
        if not free:
            raise RuntimeError(
                f"{KNOB}: no free slot for request {req_id} "
                f"({self.num_slots} slots, owners {self.owner})"
            )
        matched = self.matched.pop(req_id, None)
        if request.num_computed_tokens > 0:
            # A prefix hit continues one slot's device state; any other slot
            # would read another sequence's rings and packed rows.
            if matched is None or matched not in free:
                raise RuntimeError(
                    f"{KNOB}: request {req_id} starts at "
                    f"{request.num_computed_tokens} cached tokens without a "
                    "free slot that holds that session"
                )
            slot = matched
        else:
            # Fresh prefill: prefer a slot without a session record worth
            # keeping (an unused slot), else the lowest free slot.
            unused = [k for k in free if self.records[k] is None]
            slot = unused[0] if unused else free[0]
        self.owner[slot] = req_id
        self.by_req[req_id] = slot
        return slot

    def _record_is_sound(self, request: Request) -> bool:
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
        req_id = request.request_id
        self.matched.pop(req_id, None)
        slot = self.by_req.pop(req_id, None)
        if slot is None:
            return
        self.owner[slot] = None
        if self.record_sessions and self._record_is_sound(request):
            self.records[slot] = (
                list(request.all_token_ids),
                request.num_computed_tokens,
            )
        else:
            self.records[slot] = None


_WAITING = "waiting"


class V41SchedulerMultiSeq:
    """Scheduler side: the step policy, slots and the held record."""

    def __init__(
        self,
        num_slots: int,
        ring_reach: int,
        record_sessions: bool,
        skip_rows: int = 0,
    ):
        self.slots = V41SlotTable(num_slots, ring_reach, record_sessions, skip_rows)
        self.last_step: dict[str, int] = {}
        self.turn: str | None = None  # a running request id, _WAITING or None
        self.last_turn_running = False
        self.waiting_backoff = False

    # -- the step policy -------------------------------------------------
    @staticmethod
    def can_run(request: Request, current_step: int) -> bool:
        """A running request with a base row to verify and no step in flight.

        A step must have at least one *base* row: it runs that row plus the
        drafts. The runner rejects a request scheduled with drafts but fewer
        than ``draft_len + 1`` rows, and the scheduler would otherwise hand
        ``_calc_spec_decode_metadata`` one row too few, which reads the
        preceding request's hidden states.

        Under pipeline parallelism ``schedule(k+1)`` runs before
        ``update_from_output(k)`` (engine/core.py:631 then :724), so a
        request's sampled token is not appended yet while the drafts attached
        for step ``k`` already sit on ``spec_token_ids``. Summing
        ``num_tokens_with_spec`` then reports > 0 on drafts alone. Counting
        only ``num_tokens`` makes the request wait one turn for its token,
        which is the same rule the upstream batch-queue path enforces by
        taking drafts only when no step of the request is in flight
        (engine/core.py:740-751).
        """
        if current_step < request.next_decode_eligible_step:
            return False
        return (
            request.num_tokens + request.num_output_placeholders
            - request.num_computed_tokens
            >= 1
        )

    def begin_step(
        self,
        running: Iterable[Request],
        has_waiting: bool,
        can_admit: bool,
        current_step: int,
    ) -> None:
        """Choose this step's turn: one running request or the waiting queue.

        Waiting requests get every other turn (and any turn when no running
        request can run); a waiting turn that schedules nothing hands the
        next turn to the running requests, so a full KV pool cannot stall
        the requests that would free it. Among running requests, the least
        recently scheduled goes first.
        """
        candidates = [r for r in running if self.can_run(r, current_step)]
        admit = has_waiting and can_admit and not self.waiting_backoff
        self.waiting_backoff = False
        if admit and (self.last_turn_running or not candidates):
            self.turn = _WAITING
            self.last_turn_running = False
            return
        if candidates:
            chosen = min(candidates, key=lambda r: self.last_step.get(r.request_id, -1))
            self.turn = chosen.request_id
            self.last_turn_running = True
            return
        self.turn = None

    def skip_running(self, request: Request) -> bool:
        return self.turn != request.request_id

    def skip_waiting(self, num_scheduled: int) -> bool:
        return self.turn != _WAITING or num_scheduled > 0

    def end_step(
        self,
        scheduled_req_ids: Iterable[str],
        new_or_resumed: Iterable[Request],
        current_step: int,
    ) -> dict[str, int]:
        """After a step: slots for newly admitted requests, the LRU stamps and
        the step's ``v41_slots`` (request id -> slot, every scheduled one)."""
        scheduled = list(scheduled_req_ids)
        if len(scheduled) > 1:
            raise RuntimeError(
                f"{KNOB}: the scheduler scheduled {len(scheduled)} requests in "
                "one step; V4.1 runs one request per step"
            )
        for request in new_or_resumed:
            self.slots.assign(request)
        if self.turn == _WAITING and not scheduled:
            self.waiting_backoff = True
        slots = {}
        for req_id in scheduled:
            slot = self.slots.slot_of(req_id)
            if slot is None:
                raise RuntimeError(f"{KNOB}: scheduled request {req_id} has no slot")
            slots[req_id] = slot
            self.last_step[req_id] = current_step
        return slots

    def forget(self, req_id: str) -> None:
        self.last_step.pop(req_id, None)

    @staticmethod
    def held_record(
        previous: set[str], scheduled: Iterable[str], running_ids: set[str]
    ) -> None:
        """The runner holds every running request it has seen (in its batch
        or parked); a preempted or finished request leaves the record, so a
        resumed request is never treated as held. Updates ``previous``."""
        previous.update(scheduled)
        previous.intersection_update(running_ids)
