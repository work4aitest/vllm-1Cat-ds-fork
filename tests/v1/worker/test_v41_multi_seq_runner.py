# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_MULTI_SEQ, V1 runner side.

The real scheduler (knob on, PP=2, three drafts per decode step) drives the
real ``GPUModelRunner._update_states`` of a first-stage and a last-stage
runner on CPU ``InputBatch`` objects through the batch-queue cadence. Two or
three requests interleave, so every request leaves the persistent batch on
the steps of the others: its row is parked and re-added by memcpy, the first
stage rebuilds its accepted drafts from the parked drafts (the scheduler no
longer resends the history), and the model is bound to the step's slot. The
runners are built without ``__init__`` (no GPU, no process group).
"""

import dataclasses
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import vllm.v1.worker.gpu_model_runner as gpu_model_runner
import vllm.v1.worker.v41_multi_seq_runner as multi_runner
from tests.v1.core.utils import create_requests, create_scheduler
from vllm.config import CUDAGraphMode
from vllm.forward_context import BatchDescriptor
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched import v41_multi_seq
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm.v1.worker.v41_multi_seq_runner import (
    ParkedRow,
    V41MultiSeqRunner,
    copy_parked_row,
)

pytestmark = pytest.mark.cpu_test

KNOB = "VLLM_V41_MULTI_SEQ"
BLOCK_SIZE = 16
MAX_MODEL_LEN = 512
NUM_DRAFTS = 3


@pytest.fixture(autouse=True)
def two_devices(monkeypatch):
    monkeypatch.setattr("vllm.config.parallel.current_platform.device_count", lambda: 2)


@pytest.fixture(autouse=True)
def no_process_groups(monkeypatch):
    monkeypatch.setattr(multi_runner, "get_pp_group", lambda: _pp(True))
    monkeypatch.setattr(
        multi_runner, "get_tp_group", lambda: SimpleNamespace(rank_in_group=0)
    )


@pytest.fixture
def v41(monkeypatch):
    monkeypatch.setenv(KNOB, "1")
    monkeypatch.setattr(v41_multi_seq, "is_v41_model", lambda vllm_config: True)


class FakeModel:
    """Records what the runner asks of the V4.1 model."""

    def __init__(self):
        self.binds = []
        self.restores = []

    def v41_bind_slot(self, slot, new_sequence=False):
        self.binds.append((slot, new_sequence))

    def restore_prefix(self, cached, token_ids):
        self.restores.append((cached, list(token_ids)))


def _pp(is_last_rank):
    return SimpleNamespace(
        is_last_rank=is_last_rank,
        is_first_rank=not is_last_rank,
        rank_in_group=1 if is_last_rank else 0,
        world_size=2,
    )


def _input_batch():
    return InputBatch(
        max_num_reqs=4,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_MODEL_LEN,
        device=torch.device("cpu"),
        pin_memory=False,
        vocab_size=50272,
        block_sizes=[BLOCK_SIZE],
        kernel_block_sizes=[BLOCK_SIZE],
        num_spec_tokens=NUM_DRAFTS,
    )


def _runner(is_last_rank, num_slots, monkeypatch):
    monkeypatch.setattr(multi_runner, "get_pp_group", lambda: _pp(is_last_rank))
    runner = object.__new__(GPUModelRunner)
    runner.pp_keep_batch = False
    runner._pp_keep_batch_kept_logged = False
    runner.device = torch.device("cpu")
    runner.input_batch = _input_batch()
    runner.requests = {}
    runner.num_prompt_logprobs = {}
    runner.encoder_cache = {}
    runner.late_interaction_runner = Mock()
    runner._dynamic_draft_vocab_prefill_bootstrap = Mock()
    runner.dynamic_draft_vocab_prefill_topk = 0
    runner.speculative_config = SimpleNamespace(
        method="dspark", use_ngram_gpu=lambda: False
    )
    runner.scheduler_config = SimpleNamespace(max_num_seqs=num_slots)
    runner.use_async_spec_decode = False
    runner.sync_spec_decode_accept_counts = False
    runner.use_async_scheduling = False
    runner.is_pooling_model = False
    runner.uses_mrope = False
    runner.uses_xdrope_dim = 0
    runner.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    runner.model = FakeModel()
    runner.v41_multi_seq = V41MultiSeqRunner(runner, "test")
    adds = []
    real_add = runner.input_batch.add_request

    def counting_add(request, **kwargs):
        adds.append((request.req_id, kwargs.get("v41_multi_seq_row") is not None))
        return real_add(request, **kwargs)

    runner.input_batch.add_request = counting_add
    runner.adds = adds
    return runner


def _row(runner, req_id):
    batch = runner.input_batch
    idx = batch.req_id_to_index[req_id]
    num_tokens = int(batch.num_tokens_no_spec[idx])
    return {
        "tokens": batch.token_ids_cpu[idx, :num_tokens].tolist(),
        "is_token": bool(batch.is_token_ids[idx, :num_tokens].all()),
        "num_computed": int(batch.num_computed_tokens_cpu[idx]),
        "spec": list(batch.spec_token_ids[idx]),
    }


def _last_rank_bookkeeping(runner, req_id, sampled):
    """What _bookkeeping_sync does with the sampled tokens of a step."""
    batch = runner.input_batch
    idx = batch.req_id_to_index[req_id]
    start = int(batch.num_tokens_no_spec[idx])
    end = start + len(sampled)
    batch.token_ids_cpu[idx, start:end] = sampled
    batch.is_token_ids[idx, start:end] = True
    batch.num_tokens_no_spec[idx] = end
    runner.requests[req_id].output_token_ids.extend(sampled)


def _output(req_id, sampled):
    return ModelRunnerOutput(
        req_ids=[req_id],
        req_id_to_index={req_id: 0},
        sampled_token_ids=[sampled],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def _simulate(monkeypatch, num_requests, accepted, max_tokens=60):
    """The PP=2 batch queue (depth two) with a first-stage and a last-stage
    runner. Each scheduled step's sampled tokens are fixed when it is
    scheduled (the last stage samples them in that step); the scheduler
    applies them when the step leaves the queue, then the step's drafts."""
    scheduler = create_scheduler(
        pipeline_parallel_size=2,
        max_num_seqs=num_requests,
        num_speculative_tokens=NUM_DRAFTS,
        block_size=BLOCK_SIZE,
        max_model_len=MAX_MODEL_LEN,
    )
    assert scheduler.v41_multi_seq is not None
    first = _runner(False, num_requests, monkeypatch)
    last = _runner(True, num_requests, monkeypatch)
    requests = create_requests(
        num_requests=num_requests,
        num_tokens=37,
        max_tokens=max_tokens,
        block_size=BLOCK_SIZE,
    )
    by_id = {r.request_id: r for r in requests}
    for request in requests:
        scheduler.add_request(request)

    queue = deque()
    checks = 0
    token = 1000
    step_index = 0
    for _ in range(2000):
        if not scheduler.has_requests() and not queue:
            break
        if len(queue) < 2 and scheduler.has_requests():
            scheduled = scheduler.schedule()
            sampled = {}
            monkeypatch.setattr(gpu_model_runner, "get_pp_group", lambda: _pp(False))
            first._update_states(scheduled)
            monkeypatch.setattr(gpu_model_runner, "get_pp_group", lambda: _pp(True))
            last._update_states(scheduled)
            for req_id, num in scheduled.num_scheduled_tokens.items():
                request = by_id[req_id]
                drafts = list(scheduled.scheduled_spec_decode_tokens.get(req_id, []))
                # The first stage holds exactly the history it feeds the
                # model, then this step's drafts.
                cached = scheduled.scheduled_cached_reqs
                if req_id in cached.req_ids:
                    i = cached.req_ids.index(req_id)
                    computed = cached.num_computed_tokens[i]
                    expected = computed + len(cached.new_token_ids[i])
                else:
                    (new,) = [
                        r for r in scheduled.scheduled_new_reqs if r.req_id == req_id
                    ]
                    computed = new.num_computed_tokens
                    expected = request.num_prompt_tokens
                row = _row(first, req_id)
                assert row["tokens"] == request.all_token_ids[:expected]
                assert row["is_token"]
                assert row["spec"] == drafts
                # The last stage holds the prompt and every sampled token.
                last_row = _row(last, req_id)
                assert last_row["tokens"] == list(request.all_token_ids)
                assert last_row["spec"] == drafts
                for runner, state in ((first, row), (last, last_row)):
                    # Positions: the runner feeds num_computed + arange(num)
                    # from the row's num_computed, so it must be the
                    # scheduler's, after any park and re-add.
                    assert state["num_computed"] == computed
                    assert runner.requests[req_id].num_computed_tokens == computed
                    # The step runs in the request's own slot.
                    assert runner.model.binds[-1][0] == scheduled.v41_slots[req_id]
                checks += 1
                n = min(len(drafts), accepted[step_index % len(accepted)])
                step_index += 1
                sampled[req_id] = drafts[:n] + [token]
                token += 10
                _last_rank_bookkeeping(last, req_id, sampled[req_id])
            queue.appendleft((scheduled, sampled))
            if scheduled.total_num_scheduled_tokens and len(queue) < 2:
                continue
        if not queue:
            continue
        oldest, sampled = queue.pop()
        for req_id, tokens in sampled.items():
            scheduler.update_from_output(oldest, _output(req_id, tokens))
            scheduler.update_draft_token_ids(
                DraftTokenIds([req_id], [[tokens[-1] + k + 1 for k in range(3)]])
            )
        if not sampled:
            scheduler.update_from_output(
                oldest,
                ModelRunnerOutput(
                    req_ids=[],
                    req_id_to_index={},
                    sampled_token_ids=[],
                    logprobs=None,
                    prompt_logprobs_dict={},
                    pooler_output=[],
                ),
            )
    else:
        raise AssertionError("did not drain")
    return requests, first, last, checks


ACCEPTED = [0, 3, 1, 2, 3, 0, 2, 3, 1]


@pytest.mark.parametrize("num_requests", [2, 3])
def test_interleaved_rows_parked_and_exact(v41, monkeypatch, num_requests):
    requests, first, last, checks = _simulate(monkeypatch, num_requests, ACCEPTED)
    assert checks > 20
    for request in requests:
        assert request.num_output_tokens >= 60
    for runner in (first, last):
        # Every re-add after the first one is a parked-row copy.
        by_req = {}
        for req_id, parked in runner.adds:
            by_req.setdefault(req_id, []).append(parked)
        for flags in by_req.values():
            assert flags[0] is False
            assert all(flags[1:]) and len(flags) > 5
        # Finished requests leave no parked row behind.
        assert runner.v41_multi_seq.parks == {}
        binds = runner.model.binds
        slots = {slot for slot, _ in binds}
        assert slots <= set(range(num_requests))
        # A fresh request starts a sequence in its slot exactly once.
        assert sum(1 for _, fresh in binds if fresh) == num_requests


def test_bind_follows_the_step(v41, monkeypatch):
    first = _runner(False, 2, monkeypatch)
    scheduler = create_scheduler(
        pipeline_parallel_size=2, max_num_seqs=2, block_size=BLOCK_SIZE
    )
    monkeypatch.setattr(gpu_model_runner, "get_pp_group", lambda: _pp(False))
    for request in create_requests(num_requests=2, num_tokens=20):
        scheduler.add_request(request)
    step_a = scheduler.schedule()
    first._update_states(step_a)
    step_b = scheduler.schedule()
    first._update_states(step_b)
    assert first.model.binds == [(0, True), (1, True)]
    assert set(step_a.v41_slots.items()) == {("0", 0)}
    assert set(step_b.v41_slots.items()) == {("1", 1)}


def test_begin_update_fails_closed():
    runner = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=2),
        dynamic_draft_vocab_prefill_topk=0,
        speculative_config=None,
        get_model=FakeModel,
    )
    helper = V41MultiSeqRunner(runner, "test")
    output = SimpleNamespace(
        v41_slots=None,
        finished_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=set()),
    )
    with pytest.raises(RuntimeError, match="sent no slots"):
        helper.begin_update(output)
    output.v41_slots = {"a": 0, "b": 1}
    with pytest.raises(RuntimeError, match="one"):
        helper.begin_update(output)


def test_runner_fails_closed_for_unsupported_features():
    runner = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=2),
        dynamic_draft_vocab_prefill_topk=8,
        speculative_config=None,
    )
    with pytest.raises(ValueError, match="dynamic draft-vocabulary"):
        V41MultiSeqRunner(runner, "test")


def test_park_skips_preempted_and_resumed(v41, monkeypatch):
    monkeypatch.setattr(gpu_model_runner, "get_pp_group", lambda: _pp(True))
    runner = _runner(True, 3, monkeypatch)
    scheduler = create_scheduler(
        pipeline_parallel_size=2, max_num_seqs=3, block_size=BLOCK_SIZE
    )
    for request in create_requests(num_requests=1, num_tokens=20):
        scheduler.add_request(request)
    runner._update_states(scheduler.schedule())
    empty = scheduler.schedule()
    assert not empty.num_scheduled_tokens
    runner._update_states(dataclasses.replace(empty, preempted_req_ids={"0"}))
    assert runner.v41_multi_seq.parks == {}
    assert "0" not in runner.input_batch.req_id_to_index


def test_prepend_uses_parked_drafts():
    helper = multi_runner.V41MultiSeqRunner.__new__(multi_runner.V41MultiSeqRunner)
    helper.parks = {"r": multi_runner.ParkedRow(np.arange(11), [7, 8, 9])}
    req_state = SimpleNamespace(num_tokens=11)
    assert helper.is_parked("r") and not helper.is_parked("s")
    # 2 of 3 parked drafts accepted: computed 11 -> 13, the bonus token at 13.
    assert helper.prepend_parked_drafts("r", req_state, 13, [42]) == [7, 8, 42]
    assert helper.prepend_parked_drafts("r", req_state, 11, [42]) == [42]
    # More accepted than parked: fail closed (the default path only warns).
    with pytest.raises(RuntimeError, match="3 parked"):
        helper.prepend_parked_drafts("r", req_state, 15, [42])


# -- the parked-row copy -----------------------------------------------------
def _state(prompt, output):
    return CachedRequestState(
        req_id="r",
        prompt_token_ids=list(prompt),
        mm_features=[],
        sampling_params=None,
        generator=None,
        block_ids=([],),
        num_computed_tokens=0,
        output_token_ids=list(output),
    )


def _copy(request, parked):
    tokens = np.full((2, 64), -7, dtype=np.int32)
    is_token = np.zeros((2, 64), dtype=bool)
    copy_parked_row(tokens, is_token, 1, request, parked)
    return tokens, is_token


@pytest.mark.parametrize(
    ("prompt", "parked_len", "output"),
    [
        (range(10, 30), 23, [5, 6, 7]),  # nothing new since the park
        (range(10, 30), 21, [5, 6, 7, 8, 9]),  # tokens appended since
        (range(10, 30), 25, [5, 6]),  # output tail trimmed since
        (range(10, 30), 12, []),  # parked mid-prefill
        (range(10, 30), 12, [5]),  # parked mid-prefill, then sampled
        (range(10, 30), 0, [5]),  # empty row
    ],
)
def test_copy_parked_row_matches_lists(prompt, parked_len, output):
    request = _state(prompt, output)
    full = list(prompt) + list(output)
    parked_tokens = np.array((full + [99] * 10)[:parked_len], dtype=np.int32)
    if parked_len > len(full):
        parked_tokens[len(full) :] = 99
    tokens, is_token = _copy(request, ParkedRow(parked_tokens, []))
    assert tokens[1, : len(full)].tolist() == full
    assert is_token[1, : len(full)].all()
    assert not is_token[1, len(full) :].any()
    assert (tokens[0] == -7).all()


def test_copy_parked_row_detects_a_stale_row():
    request = _state(range(10, 30), [5, 6, 7])
    parked = np.array(list(range(10, 30)) + [5, 66], dtype=np.int32)
    with pytest.raises(RuntimeError, match="disagrees"):
        _copy(request, ParkedRow(parked, []))


def test_add_request_with_parked_row_equals_default():
    batch_default, batch_parked = _input_batch(), _input_batch()
    prompt = list(range(100, 137))
    request = _state(prompt, [1, 2, 3, 4])
    request.sampling_params = SamplingParams(temperature=0.0)
    batch_default.add_request(request)
    parked = ParkedRow(np.array(prompt + [1, 2], dtype=np.int32), [9])
    batch_parked.add_request(request, v41_multi_seq_row=parked)
    for name in ("token_ids_cpu", "is_token_ids", "num_tokens_no_spec"):
        assert np.array_equal(
            getattr(batch_default, name), getattr(batch_parked, name)
        ), name
    assert batch_default.req_id_to_index == batch_parked.req_id_to_index


# -- graphs and drafts -------------------------------------------------------
def _helper(num_slots=3, last=True, spec=True, monkeypatch=None):
    if monkeypatch is not None:
        monkeypatch.setattr(multi_runner, "get_pp_group", lambda: _pp(last))
    runner = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=num_slots),
        dynamic_draft_vocab_prefill_topk=0,
        speculative_config=object() if spec else None,
    )
    return V41MultiSeqRunner(runner, "test"), runner


def test_slot_descriptor(monkeypatch):
    helper, _ = _helper(monkeypatch=monkeypatch)
    desc = BatchDescriptor(num_tokens=6, num_reqs=1, uniform=False)
    helper.slot = None
    assert helper.slot_descriptor(CUDAGraphMode.FULL, desc) is desc
    helper.slot = 0
    assert helper.slot_descriptor(CUDAGraphMode.FULL, desc) is desc
    helper.slot = 2
    assert helper.slot_descriptor(CUDAGraphMode.NONE, desc) is desc
    slot_desc = helper.slot_descriptor(CUDAGraphMode.FULL, desc)
    assert slot_desc == dataclasses.replace(desc, graph_variant=-1002)


@pytest.mark.parametrize(
    ("last", "spec", "attached"),
    [(True, True, True), (False, True, False), (True, False, False)],
)
def test_attach_drafts(monkeypatch, last, spec, attached):
    helper, runner = _helper(last=last, spec=spec, monkeypatch=monkeypatch)
    drafts = DraftTokenIds(["a"], [[1, 2]])
    runner.take_draft_token_ids = lambda: drafts
    output = SimpleNamespace(v41_multi_seq_drafts=None)
    helper.attach_drafts(output)
    assert (output.v41_multi_seq_drafts is drafts) is attached
    if attached:
        # No drafts this step: an empty set, so the engine takes nothing.
        runner.take_draft_token_ids = lambda: None
        helper.attach_drafts(output)
        assert output.v41_multi_seq_drafts == DraftTokenIds([], [])


def test_capture_slot_graphs(monkeypatch):
    monkeypatch.setattr(multi_runner.torch.accelerator, "synchronize", lambda: None)
    helper, runner = _helper(num_slots=3, monkeypatch=monkeypatch)
    model = FakeModel()
    runner.get_model = lambda: model
    descs = [
        BatchDescriptor(num_tokens=n, num_reqs=1, uniform=False) for n in (6, 3, 1)
    ]
    runner.cudagraph_dispatcher = SimpleNamespace(
        get_capture_descs=lambda: [(CUDAGraphMode.FULL, descs)]
    )
    calls = []

    def capture(desc, cudagraph_runtime_mode, batch_descriptor_override):
        calls.append((model.binds[-1][0], desc, batch_descriptor_override))

    runner._warmup_and_capture = capture
    helper.capture_slot_graphs()
    assert [(slot, d.num_tokens, d.graph_variant) for slot, d, _ in calls] == [
        (1, 6, -1001),
        (1, 3, -1001),
        (1, 1, -1001),
        (2, 6, -1002),
        (2, 3, -1002),
        (2, 1, -1002),
    ]
    assert all(d is o for _, d, o in calls)
    assert model.binds[-1] == (0, True)
    assert helper.captured_variants == [-1001, -1002]

    descs.append(
        BatchDescriptor(num_tokens=6, num_reqs=1, attention_context_bucket=8192)
    )
    with pytest.raises(ValueError, match="context-specialized"):
        helper.capture_slot_graphs()


def test_capture_slot_graphs_one_slot(monkeypatch):
    helper, runner = _helper(num_slots=1, monkeypatch=monkeypatch)
    runner.cudagraph_dispatcher = None  # never touched
    helper.capture_slot_graphs()
    assert helper.captured_variants == []
