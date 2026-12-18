# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_MULTI_SEQ, scheduler side and the shared decision.

The real scheduler runs through the PP=2 synchronous batch-queue cadence
(``EngineCore.step_with_batch_queue`` with two steps in flight). With the knob
on, every step schedules one request, two running requests alternate between
the two pipeline stages, three or four take turns least-recently-scheduled
first, every running request owns a slot, and no request's history is resent.
With the knob off (or for a model other than V4.1) the default path runs.
"""

from collections import deque
from types import SimpleNamespace

import pytest

from vllm.v1.core.sched import v41_multi_seq
from vllm.v1.core.sched.v41_multi_seq import (
    SLOT_VARIANT_BASE,
    V41SchedulerMultiSeq,
    V41SlotTable,
    multi_seq_decision,
    multi_seq_requested,
    slot_variant,
)
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import RequestStatus

from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test

KNOB = "VLLM_V41_MULTI_SEQ"


@pytest.fixture(autouse=True)
def two_devices(monkeypatch):
    # Scheduler bookkeeping is CPU-only; do not require two physical GPUs.
    monkeypatch.setattr("vllm.config.parallel.current_platform.device_count", lambda: 2)


@pytest.fixture
def v41(monkeypatch):
    """Knob on, and the small test model stands in for DeepSeek-V4.1."""
    monkeypatch.setenv(KNOB, "1")
    monkeypatch.setattr(v41_multi_seq, "is_v41_model", lambda vllm_config: True)


def _output(scheduler_output, sampled_by_req):
    req_ids = list(scheduler_output.num_scheduled_tokens)
    return ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
        sampled_token_ids=[sampled_by_req[req_id] for req_id in req_ids],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


class Engine:
    """EngineCore.step_with_batch_queue with a queue of two (PP=2), sync.

    Schedule while the queue has room; a step with tokens returns early while
    the queue is not full (its result is not ready yet); otherwise the oldest
    step's output is applied, then its drafts (as the knob's runner returns
    them with the output). ``accept(step, req_id, drafts)`` says how many of a
    step's drafts are accepted.
    """

    def __init__(self, scheduler, num_drafts=0, accept=None, on_schedule=None):
        self.scheduler = scheduler
        self.queue = deque()
        self.steps = []
        self.applied = []
        self.num_drafts = num_drafts
        self.accept = accept or (lambda step, req_id, drafts: 0)
        self.on_schedule = on_schedule
        self.token = 1000

    def step(self):
        if len(self.queue) < 2 and self.scheduler.has_requests():
            scheduled = self.scheduler.schedule()
            self.steps.append(scheduled)
            if self.on_schedule is not None:
                self.on_schedule(scheduled)
            self.queue.appendleft(scheduled)
            if scheduled.total_num_scheduled_tokens and len(self.queue) < 2:
                return
        if not self.queue:
            return
        oldest = self.queue.pop()
        sampled = {}
        for req_id in oldest.num_scheduled_tokens:
            drafts = list(oldest.scheduled_spec_decode_tokens.get(req_id, []))
            num_accepted = self.accept(len(self.applied), req_id, drafts)
            sampled[req_id] = drafts[:num_accepted] + [self.token]
            self.token += 10
        self.scheduler.update_from_output(oldest, _output(oldest, sampled))
        self.applied.append(oldest)
        if self.num_drafts and oldest.num_scheduled_tokens:
            req_ids = list(oldest.num_scheduled_tokens)
            self.scheduler.update_draft_token_ids(
                DraftTokenIds(
                    req_ids,
                    [
                        [self.token + 1 + k for k in range(self.num_drafts)]
                        for _ in req_ids
                    ],
                )
            )

    def run(self, max_steps=400):
        for _ in range(max_steps):
            if not self.scheduler.has_requests() and not self.queue:
                return
            self.step()
        raise AssertionError("the engine did not drain")


def _scheduled_ids(steps):
    return [list(s.num_scheduled_tokens) for s in steps]


# -- the knob and the decision ---------------------------------------------
@pytest.mark.parametrize(
    ("value", "expected"), [(None, False), ("0", False), ("1", True), (" 1 ", True)]
)
def test_knob_values(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv(KNOB, raising=False)
    else:
        monkeypatch.setenv(KNOB, value)
    assert multi_seq_requested() is expected


@pytest.mark.parametrize("value", ["2", "yes", "true", "on"])
def test_knob_typo_fails(monkeypatch, value):
    monkeypatch.setenv(KNOB, value)
    with pytest.raises(ValueError, match=KNOB):
        multi_seq_requested()


def _config(**overrides):
    speculative = SimpleNamespace(
        use_ngram_gpu=lambda: False, use_dflash_ddtree=lambda: False
    )
    values = dict(
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=2, distributed_executor_backend="mp"
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=3, async_scheduling=False),
        model_config=SimpleNamespace(enable_prompt_embeds=False),
        speculative_config=speculative,
        use_v2_model_runner=False,
        kv_transfer_config=None,
        ec_transfer_config=None,
        lora_config=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_decision_knob_off(monkeypatch):
    monkeypatch.delenv(KNOB, raising=False)
    assert multi_seq_decision(_config()) == (False, "")


def test_decision_inert_for_other_models(monkeypatch):
    monkeypatch.setenv(KNOB, "1")
    enabled, reason = multi_seq_decision(_config())
    assert not enabled
    assert "not DeepSeek-V4.1" in reason


def test_decision_enabled(v41):
    enabled, reason = multi_seq_decision(_config())
    assert enabled
    assert "3 slot(s)" in reason and "two pipeline stages" in reason
    enabled, reason = multi_seq_decision(
        _config(
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=1, distributed_executor_backend="mp"
            )
        )
    )
    assert enabled and "PP=1" in reason


@pytest.mark.parametrize(
    ("overrides", "words"),
    [
        (
            {
                "scheduler_config": SimpleNamespace(
                    max_num_seqs=5, async_scheduling=False
                )
            },
            "max_num_seqs=5",
        ),
        (
            {
                "scheduler_config": SimpleNamespace(
                    max_num_seqs=0, async_scheduling=False
                )
            },
            "max_num_seqs=0",
        ),
        (
            {
                "scheduler_config": SimpleNamespace(
                    max_num_seqs=2, async_scheduling=True
                )
            },
            "async scheduling",
        ),
        (
            {
                "parallel_config": SimpleNamespace(
                    pipeline_parallel_size=4, distributed_executor_backend="mp"
                )
            },
            "pipeline_parallel_size=4",
        ),
        ({"use_v2_model_runner": True}, "V2 model runner"),
        (
            {
                "parallel_config": SimpleNamespace(
                    pipeline_parallel_size=2,
                    distributed_executor_backend="external_launcher",
                )
            },
            "external_launcher",
        ),
        ({"kv_transfer_config": object()}, "KV connector"),
        ({"ec_transfer_config": object()}, "encoder-cache connector"),
        ({"lora_config": object()}, "LoRA"),
        (
            {"model_config": SimpleNamespace(enable_prompt_embeds=True)},
            "prompt embeddings",
        ),
        (
            {
                "speculative_config": SimpleNamespace(
                    use_ngram_gpu=lambda: True, use_dflash_ddtree=lambda: False
                )
            },
            "ngram_gpu",
        ),
        (
            {
                "speculative_config": SimpleNamespace(
                    use_ngram_gpu=lambda: False, use_dflash_ddtree=lambda: True
                )
            },
            "dflash_ddtree",
        ),
    ],
)
def test_decision_fails_closed(v41, overrides, words):
    with pytest.raises(ValueError, match=KNOB) as error:
        multi_seq_decision(_config(**overrides))
    assert words in str(error.value)


def test_decision_fails_closed_trunc_cutoff(v41, monkeypatch):
    monkeypatch.setenv("VLLM_V41_TRUNC_CUTOFF", "4096")
    with pytest.raises(ValueError, match="VLLM_V41_TRUNC_CUTOFF"):
        multi_seq_decision(_config())


def test_decision_names_every_problem(v41):
    config = _config(
        scheduler_config=SimpleNamespace(max_num_seqs=9, async_scheduling=True),
        lora_config=object(),
    )
    with pytest.raises(ValueError) as error:
        multi_seq_decision(config)
    message = str(error.value)
    assert "max_num_seqs=9" in message
    assert "async scheduling" in message
    assert "LoRA" in message


def test_slot_variant():
    assert slot_variant(0) == 0
    assert [slot_variant(k) for k in (1, 2, 3)] == [
        SLOT_VARIANT_BASE - 1,
        SLOT_VARIANT_BASE - 2,
        SLOT_VARIANT_BASE - 3,
    ]
    # Never the long-context variant (-1) or a drafter variant (>= 0).
    assert all(slot_variant(k) < -1 for k in (1, 2, 3))
    for bad in (-1, 4):
        with pytest.raises(ValueError):
            slot_variant(bad)


# -- the knob off ----------------------------------------------------------
@pytest.mark.parametrize("value", [None, "0"])
def test_knob_off_scheduler_unchanged(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(KNOB, raising=False)
    else:
        monkeypatch.setenv(KNOB, value)
    scheduler = create_scheduler(pipeline_parallel_size=2, max_num_seqs=4)
    assert scheduler.v41_multi_seq is None
    assert scheduler.kv_cache_manager.v41_multi_seq_slots is None
    for request in create_requests(num_requests=2, num_tokens=20):
        scheduler.add_request(request)
    first = scheduler.schedule()
    # Default path: both requests in one step, no slots sent.
    assert set(first.num_scheduled_tokens) == {"0", "1"}
    assert first.v41_slots is None


def _trace(scheduler, num_drafts=0):
    for request in create_requests(num_requests=3, num_tokens=24, max_tokens=7):
        scheduler.add_request(request)
    engine = Engine(scheduler, num_drafts=num_drafts)
    engine.run()
    return [
        (
            dict(s.num_scheduled_tokens),
            s.scheduled_cached_reqs.req_ids,
            s.scheduled_cached_reqs.new_token_ids,
            s.scheduled_cached_reqs.num_computed_tokens,
            sorted(s.scheduled_cached_reqs.all_token_ids),
            s.v41_slots,
        )
        for s in engine.steps
    ]


def test_knob_inert_for_other_models_matches_default(monkeypatch):
    monkeypatch.setenv(KNOB, "0")
    off = _trace(create_scheduler(pipeline_parallel_size=2, max_num_seqs=4))
    monkeypatch.setenv(KNOB, "1")
    inert = create_scheduler(pipeline_parallel_size=2, max_num_seqs=4)
    assert inert.v41_multi_seq is None
    assert _trace(inert) == off


# -- the knob on: cadence --------------------------------------------------
def test_two_requests_alternate_between_stages(v41):
    scheduler = create_scheduler(pipeline_parallel_size=2, max_num_seqs=2)
    assert scheduler.v41_multi_seq is not None
    request_a, request_b = create_requests(num_requests=2, num_tokens=20, max_tokens=9)
    scheduler.add_request(request_a)
    scheduler.add_request(request_b)
    engine = Engine(scheduler)
    engine.run()

    ids = _scheduled_ids(engine.steps)
    assert all(len(step) <= 1 for step in ids)
    # Admission takes the first two steps (one request each), then the two
    # requests alternate with no empty step until the first one finishes.
    assert ids[:2] == [["0"], ["1"]]
    steady = ids[2 : 2 + 2 * 8]
    assert steady == [["0"], ["1"]] * 8
    for step in engine.steps:
        if step.num_scheduled_tokens:
            (req_id,) = step.num_scheduled_tokens
            assert step.v41_slots == {req_id: int(req_id)}
        else:
            assert step.v41_slots == {}
        # The held record: no request's history is ever resent.
        assert not step.scheduled_cached_reqs.all_token_ids
    assert request_a.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert request_b.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert request_a.num_output_tokens == request_b.num_output_tokens == 9


def test_three_requests_take_turns(v41):
    scheduler = create_scheduler(pipeline_parallel_size=2, max_num_seqs=3)
    requests = create_requests(num_requests=3, num_tokens=20, max_tokens=12)
    for request in requests:
        scheduler.add_request(request)
    engine = Engine(scheduler)
    engine.run()

    ids = [step[0] for step in _scheduled_ids(engine.steps) if step]
    # A waiting request gets every other turn while one can be admitted.
    assert ids[:4] == ["0", "1", "0", "2"]
    # Least recently scheduled first: every window of three is a permutation.
    steady = ids[4:30]
    for i in range(len(steady) - 2):
        assert sorted(steady[i : i + 3]) == ["0", "1", "2"]
    # With three runnable requests and two stages there is no empty step.
    first_finish = min(
        i for i, step in enumerate(engine.steps) if step.finished_req_ids
    )
    assert all(s.num_scheduled_tokens for s in engine.steps[:first_finish])
    assert sorted(
        set(s for step in engine.steps for s in (step.v41_slots or {}).values())
    ) == [
        0,
        1,
        2,
    ]
    assert all(r.num_output_tokens == 12 for r in requests)


def test_waiting_request_takes_the_freed_slot(v41):
    scheduler = create_scheduler(pipeline_parallel_size=2, max_num_seqs=2)
    request_a, request_b, request_c = create_requests(
        num_requests=3, num_tokens=20, max_tokens=4
    )
    request_b.max_tokens = 20
    scheduler.add_request(request_a)
    scheduler.add_request(request_b)
    scheduler.add_request(request_c)
    engine = Engine(scheduler)
    engine.run()

    admitted = {}
    for step in engine.steps:
        assert len(scheduler.running) <= 2
        for new_req in step.scheduled_new_reqs:
            admitted[new_req.req_id] = step.v41_slots[new_req.req_id]
    # C waits for a slot, then reuses the one A freed (slot 0).
    assert admitted == {"0": 0, "1": 1, "2": 0}
    c_admit = next(
        i
        for i, s in enumerate(engine.steps)
        if any(r.req_id == "2" for r in s.scheduled_new_reqs)
    )
    a_finish = next(i for i, s in enumerate(engine.steps) if "0" in s.finished_req_ids)
    assert c_admit >= a_finish
    assert request_c.num_output_tokens == 4


def test_spec_decode_drafts_and_new_tokens(v41):
    """Drafts travel with each step's output; the first stage gets the bonus
    token only, and the accepted count moves num_computed_tokens."""
    scheduler = create_scheduler(
        pipeline_parallel_size=2, max_num_seqs=2, num_speculative_tokens=3
    )
    request_a, request_b = create_requests(num_requests=2, num_tokens=20, max_tokens=40)
    scheduler.add_request(request_a)
    scheduler.add_request(request_b)
    pattern = [0, 3, 1, 2, 3, 0, 2]
    engine = Engine(
        scheduler,
        num_drafts=3,
        accept=lambda step, req_id, drafts: min(len(drafts), pattern[step % 7]),
    )
    engine.run()
    decode_steps = [s for s in engine.steps if s.scheduled_cached_reqs.req_ids]
    assert decode_steps
    for step in decode_steps:
        (req_id,) = step.num_scheduled_tokens
        drafts = step.scheduled_spec_decode_tokens.get(req_id, [])
        assert len(drafts) == 3
        assert step.num_scheduled_tokens[req_id] == 1 + len(drafts)
        (sent,) = step.scheduled_cached_reqs.new_token_ids
        assert len(sent) == 1
        assert not step.scheduled_cached_reqs.all_token_ids
    assert request_a.num_output_tokens >= 40
    assert request_b.num_output_tokens >= 40


def test_preempted_request_returns_with_a_slot(v41):
    # 9 blocks of 16 (one is the null block): two requests cannot both
    # grow to 4 blocks, so the scheduler preempts one.
    scheduler = create_scheduler(
        pipeline_parallel_size=2, max_num_seqs=2, num_blocks=7, block_size=16
    )
    request_a, request_b = create_requests(
        num_requests=2, num_tokens=30, max_tokens=40, block_size=16
    )
    scheduler.add_request(request_a)
    scheduler.add_request(request_b)
    engine = Engine(scheduler)
    engine.run(max_steps=2000)

    preempted = [s for s in engine.steps if s.preempted_req_ids]
    assert preempted, "the test did not preempt"
    resumed = [s for s in engine.steps if s.scheduled_cached_reqs.resumed_req_ids]
    assert resumed
    for step in resumed:
        for req_id in step.scheduled_cached_reqs.resumed_req_ids:
            assert req_id in step.v41_slots
            # A resumed request is never treated as held.
            assert req_id in step.scheduled_cached_reqs.all_token_ids
    multi = scheduler.v41_multi_seq
    assert multi.slots.owner == [None, None]
    assert request_a.num_output_tokens == request_b.num_output_tokens == 40


# -- the step policy (no scheduler) ----------------------------------------
def _req(req_id, computed=10, tokens=11, eligible=0, placeholders=0):
    return SimpleNamespace(
        request_id=req_id,
        next_decode_eligible_step=eligible,
        num_tokens=tokens,
        num_tokens_with_spec=tokens,
        num_output_placeholders=placeholders,
        num_computed_tokens=computed,
    )


def test_policy_lru_among_runnable():
    multi = V41SchedulerMultiSeq(3, 128, False)
    a, b, c = _req("a"), _req("b"), _req("c")
    multi.last_step.update({"a": 5, "b": 3, "c": 4})
    multi.begin_step([a, b, c], False, False, 6)
    assert multi.turn == "b"
    assert multi.skip_running(a) and not multi.skip_running(b)
    assert multi.skip_waiting(0)
    # b in flight (no work left): c is next.
    multi.begin_step([a, _req("b", computed=11), c], False, False, 7)
    assert multi.turn == "c"
    # not eligible yet
    multi.begin_step([_req("a", eligible=9)], False, False, 8)
    assert multi.turn is None


def test_policy_waiting_turns_and_backoff():
    multi = V41SchedulerMultiSeq(2, 128, False)
    a = _req("a")
    multi.begin_step([a], True, True, 1)
    assert multi.turn == "a"  # the previous turn was not a running one
    admitted = SimpleNamespace(request_id="a", num_computed_tokens=0)
    assert multi.end_step(["a"], [admitted], 1) == {"a": 0}
    multi.begin_step([a], True, True, 2)
    assert multi.turn == v41_multi_seq._WAITING
    assert multi.skip_running(a) and not multi.skip_waiting(0)
    assert multi.skip_waiting(1)  # one request per step
    # The waiting turn admitted nothing (e.g. no KV room): back off once.
    multi.end_step([], [], 2)
    multi.begin_step([a], True, True, 3)
    assert multi.turn == "a"
    multi.end_step(["a"], [], 3)
    multi.begin_step([a], True, True, 4)
    assert multi.turn == v41_multi_seq._WAITING
    # Nothing runnable: the waiting queue gets the turn.
    multi.begin_step([_req("a", computed=11)], True, True, 5)
    assert multi.turn == v41_multi_seq._WAITING
    # Cannot admit: running only.
    multi.begin_step([a], True, False, 6)
    assert multi.turn == "a"


def test_policy_end_step_rejects_two_requests():
    multi = V41SchedulerMultiSeq(2, 128, False)
    with pytest.raises(RuntimeError, match="one request per step"):
        multi.end_step(["a", "b"], [], 1)
    with pytest.raises(RuntimeError, match="has no slot"):
        multi.end_step(["a"], [], 1)


def test_held_record():
    previous = {"a", "x"}
    V41SchedulerMultiSeq.held_record(previous, ["b"], {"a", "b"})
    assert previous == {"a", "b"}


# -- slots and their session records ---------------------------------------
def _sreq(req_id, tokens, computed=0):
    return SimpleNamespace(
        request_id=req_id, all_token_ids=list(tokens), num_computed_tokens=computed
    )


def test_slot_assign_and_release():
    table = V41SlotTable(3, 128, record_sessions=False)
    a, b = _sreq("a", range(10)), _sreq("b", range(10))
    assert table.assign(a) == 0
    assert table.assign(b) == 1
    with pytest.raises(RuntimeError, match="already owns"):
        table.assign(a)
    table.release(a)
    assert table.free_slots() == [0, 2]
    assert table.records == [None, None, None]
    # A fresh request prefers a slot without a record: here the lowest.
    assert table.assign(_sreq("c", range(5))) == 0
    table.assign(_sreq("d", range(5)))
    with pytest.raises(RuntimeError, match="no free slot"):
        table.assign(_sreq("e", range(5)))
    table.release(_sreq("zz", []))  # unknown request: no-op


def test_slot_sessions():
    table = V41SlotTable(2, 128, record_sessions=True)
    first = _sreq("a", range(300))
    assert table.assign(first) == 0
    first.num_computed_tokens = 300
    table.release(first)
    assert table.records[0] == (list(range(300)), 300)

    follow_up = _sreq("b", list(range(300)) + [7, 8])
    assert not table.session_hit(follow_up, 255)  # odd
    assert not table.session_hit(follow_up, 160)  # outside the rings' reach
    assert table.session_hit(follow_up, 288)
    other = _sreq("c", [5] * 302)
    assert not table.session_hit(other, 288)  # different tokens
    # A fresh request avoids the slot that holds a session.
    fresh = _sreq("d", range(4))
    assert table.assign(fresh) == 1
    follow_up.num_computed_tokens = 288
    assert table.assign(follow_up) == 0
    # The session's slot is taken now: a hit cannot be admitted anywhere.
    late = _sreq("e", list(range(300)), computed=0)
    assert not table.session_hit(late, 288)


def test_slot_hit_needs_its_own_free_slot():
    table = V41SlotTable(2, 128, record_sessions=True)
    req = _sreq("a", range(40), computed=32)
    with pytest.raises(RuntimeError, match="without a free slot"):
        table.assign(req)


# -- session prefix hits, per slot -----------------------------------------
def _request(req_id, prompt, max_tokens):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher
    from vllm.v1.request import Request

    (template,) = create_requests(num_requests=1, max_tokens=max_tokens)
    return Request(
        request_id=req_id,
        prompt_token_ids=list(prompt),
        sampling_params=template.sampling_params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(16, sha256),
    )


def test_session_hit_only_in_the_freed_slot_of_that_session(v41, monkeypatch):
    from vllm.v1.core import kv_cache_manager

    monkeypatch.setattr(kv_cache_manager, "_V41_SESSION_PREFIX", True)
    scheduler = create_scheduler(
        pipeline_parallel_size=2,
        max_num_seqs=2,
        enable_prefix_caching=True,
        block_size=16,
    )
    first = _request("a", [11] * 40, max_tokens=10)
    other = _request("c", [22] * 40, max_tokens=30)
    scheduler.add_request(first)
    scheduler.add_request(other)
    engine = Engine(scheduler)
    while first.status != RequestStatus.FINISHED_LENGTH_CAPPED:
        engine.step()
    multi = scheduler.v41_multi_seq
    assert multi.slots.records[0] is not None  # a's slot keeps its session
    assert multi.slots.owner[1] == "c"

    # The next turn of a's conversation, and a request that shares c's prompt
    # while c still runs (its slot holds another live sequence).
    follow_up = _request("b", list(first.all_token_ids) + [33] * 6, max_tokens=4)
    same_as_running = _request("d", [22] * 40 + [44] * 3, max_tokens=4)
    scheduler.add_request(follow_up)
    engine.run()
    new = {
        r.req_id: (r.num_computed_tokens, step.v41_slots[r.req_id])
        for step in engine.steps
        for r in step.scheduled_new_reqs
    }
    hit, slot = new["b"]
    assert hit == 48 and slot == 0
    assert new["c"][1] == 1

    scheduler2 = create_scheduler(
        pipeline_parallel_size=2,
        max_num_seqs=2,
        enable_prefix_caching=True,
        block_size=16,
    )
    other2 = _request("c", [22] * 40, max_tokens=30)
    scheduler2.add_request(other2)
    engine2 = Engine(scheduler2)
    for _ in range(6):
        engine2.step()
    assert other2.status == RequestStatus.RUNNING
    table = scheduler2.v41_multi_seq.slots
    asked = []
    real_hit = table.session_hit

    def recording_hit(request, hit):
        result = real_hit(request, hit)
        asked.append((request.request_id, hit, result))
        return result

    monkeypatch.setattr(table, "session_hit", recording_hit)
    scheduler2.add_request(same_as_running)
    engine2.run()
    # The block pool had c's prompt blocks; the slot table refused them.
    assert ("d", 32, False) in asked
    new2 = {
        r.req_id: r.num_computed_tokens
        for step in engine2.steps
        for r in step.scheduled_new_reqs
    }
    # The cached blocks exist, but no free slot holds that sequence.
    assert new2["d"] == 0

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


def test_can_run_counts_no_drafts_as_work():
    """The drafts alone are never enough, however many are attached.

    The failing admission counted ``num_tokens_with_spec``, so five drafts at
    num_tokens == num_computed_tokens made the difference positive. Holding a
    single draft to the same rule pins the distinction to the draft count
    rather than to five specifically.
    """
    for drafts in (1, 5):
        req = _decode_req("a", tokens=10384, computed=10384, drafts=drafts)
        assert not V41SchedulerMultiSeq.can_run(req, current_step=10), drafts


def test_can_run_refuses_before_the_next_eligible_step():
    """PP wait: the step that would carry this request's token is in flight."""
    req = _decode_req("a", tokens=10385, computed=10384, drafts=5)
    req.next_decode_eligible_step = 11
    assert not V41SchedulerMultiSeq.can_run(req, current_step=10)


def test_no_step_carries_drafts_without_its_base_row(v41):
    """Every decode step sends exactly one base row plus its drafts.

    Reproduces the pipeline cadence that broke the runner: ``schedule(k+1)``
    runs before ``update_from_output(k)`` appends the sampled token, so the
    request still reports ``num_tokens == num_computed_tokens`` while step k's
    drafts sit on ``spec_token_ids``. The step must then wait a turn instead of
    scheduling 6 tokens for a 5-draft request whose rows number 5.
    """
    scheduler = create_scheduler(
        pipeline_parallel_size=2, max_num_seqs=2, num_speculative_tokens=3
    )
    request_a, request_b = create_requests(num_requests=2, num_tokens=20, max_tokens=40)
    scheduler.add_request(request_a)
    scheduler.add_request(request_b)

    def withhold_sampled_token(_scheduled):
        # Model the PP gap: a request whose next step was already scheduled has
        # not had this step's sampled token appended yet, so its drafts are the
        # only thing past num_computed_tokens.
        for request in scheduler.running:
            if request.spec_token_ids:
                request.num_tokens = request.num_computed_tokens

    engine = Engine(
        scheduler,
        num_drafts=3,
        accept=lambda step, req_id, drafts: 0,
        on_schedule=withhold_sampled_token,
    )
    engine.run(max_steps=400)

    decode_steps = [s for s in engine.steps if s.scheduled_cached_reqs.req_ids]
    assert decode_steps
    for step in decode_steps:
        for req_id, num_scheduled in step.num_scheduled_tokens.items():
            drafts = step.scheduled_spec_decode_tokens.get(req_id, [])
            # The rule the runner asserts: at least one row under the drafts.
            assert num_scheduled >= len(drafts) + 1, (
                f"req {req_id}: {num_scheduled} rows for {len(drafts)} drafts"
            )
