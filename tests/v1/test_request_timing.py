# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request_timing import (
    KVConnectorTraceEvent,
    QueueWaitReason,
    RequestTimingState,
    WorkerRequestTiming,
    activate_kv_connector_trace_scope,
    deactivate_kv_connector_trace_scope,
    record_kv_connector_prefetch_completed,
    record_kv_connector_prefetch_started,
    record_kv_connector_retrieve,
    record_kv_connector_retrieve_completed,
    trace_kv_connector_call,
    trace_layerwise_kv_connector_call,
)


def test_request_timing_state_chunked_prefill_decomposition():
    state = RequestTimingState(frontend_started_at=100.0)
    state.mark_queued(timestamp=10.0, wall_timestamp=100.2)
    state.mark_scheduled(10.1)

    state.observe_worker_step(
        WorkerRequestTiming(
            worker_started_at=10.2,
            forward_started_at=10.3,
            forward_ended_at=10.5,
            sampling_started_at=10.6,
            worker_ended_at=10.7,
            compute_started_at=10.25,
            compute_ended_at=10.55,
        )
    )
    state.observe_worker_step(
        WorkerRequestTiming(
            worker_started_at=11.0,
            forward_started_at=11.1,
            forward_ended_at=11.4,
            sampling_started_at=11.5,
            worker_ended_at=11.6,
            compute_started_at=11.08,
            compute_ended_at=11.52,
        ),
        first_token_at=11.6,
    )

    timing = state.snapshot()
    assert timing is not None
    assert timing.frontend_preprocess_seconds == pytest.approx(0.2)
    assert timing.queue_wait_seconds == pytest.approx(0.1)
    assert timing.queue_ready_seconds == pytest.approx(0.1)
    assert timing.queue_remote_kv_seconds == 0.0
    assert timing.queue_capacity_seconds == 0.0
    assert timing.queue_constraint_seconds == 0.0
    assert timing.scheduler_dispatch_seconds == pytest.approx(0.1)
    assert timing.prefill_forward_active_seconds == pytest.approx(0.74)
    assert timing.prefill_inter_step_gap_seconds == pytest.approx(0.58)
    assert timing.first_token_postprocess_seconds == pytest.approx(0.08)
    assert timing.first_token_wall_time > 0.0
    assert timing.total_seconds == pytest.approx(1.8)
    assert [step.phase for step in state.worker_steps] == ["prefill", "prefill"]
    assert state.worker_steps[-1].produced_first_token
    assert len(state.queue_wait_intervals) == 1
    assert state.queue_wait_intervals[0].reason == QueueWaitReason.READY
    assert state.queue_wait_intervals[0].ended_at == pytest.approx(10.1)


def test_request_timing_state_incomplete_request_has_no_snapshot():
    state = RequestTimingState(frontend_started_at=100.0)
    state.mark_queued(timestamp=10.0, wall_timestamp=100.2)
    state.mark_scheduled(10.1)
    state.observe_worker_step(
        WorkerRequestTiming(
            worker_started_at=10.2,
            forward_started_at=10.3,
            forward_ended_at=10.5,
            sampling_started_at=10.6,
            worker_ended_at=10.7,
            compute_started_at=10.3,
            compute_ended_at=10.5,
        )
    )

    assert state.snapshot() is None


def test_request_timing_state_queue_wait_is_mutually_exclusive():
    state = RequestTimingState(frontend_started_at=100.0)
    state.mark_queued(timestamp=10.0, wall_timestamp=100.2)

    state.close_queue_wait_interval(10.1)
    state.set_queue_wait_reason(QueueWaitReason.REMOTE_KV, 10.1)
    state.close_queue_wait_interval(10.3)
    state.set_queue_wait_reason(QueueWaitReason.CAPACITY, 10.3)
    state.close_queue_wait_interval(10.4)
    state.set_queue_wait_reason(QueueWaitReason.CONSTRAINT, 10.4)
    state.close_queue_wait_interval(10.6)
    state.set_queue_wait_reason(QueueWaitReason.READY, 10.6)
    state.mark_scheduled(10.8)

    state.observe_worker_step(
        WorkerRequestTiming(
            worker_started_at=10.9,
            forward_started_at=11.0,
            forward_ended_at=11.1,
            sampling_started_at=11.2,
            worker_ended_at=11.3,
            compute_started_at=11.0,
            compute_ended_at=11.1,
        ),
        first_token_at=11.3,
    )

    timing = state.snapshot()
    assert timing is not None
    assert timing.queue_wait_seconds == pytest.approx(0.8)
    assert timing.queue_remote_kv_seconds == pytest.approx(0.2)
    assert timing.queue_capacity_seconds == pytest.approx(0.1)
    assert timing.queue_constraint_seconds == pytest.approx(0.2)
    assert timing.queue_ready_seconds == pytest.approx(0.3)
    assert [interval.reason for interval in state.queue_wait_intervals] == [
        QueueWaitReason.READY,
        QueueWaitReason.REMOTE_KV,
        QueueWaitReason.CAPACITY,
        QueueWaitReason.CONSTRAINT,
        QueueWaitReason.READY,
    ]


def test_request_timing_state_retains_decode_steps_and_claims_trace_once():
    state = RequestTimingState(frontend_started_at=100.0)
    state.mark_queued(timestamp=10.0, wall_timestamp=100.1)
    state.mark_scheduled(10.1, 100.2)
    state.observe_worker_step(
        WorkerRequestTiming(
            worker_started_at=10.2,
            forward_started_at=10.3,
            forward_ended_at=10.5,
            sampling_started_at=10.6,
            worker_ended_at=10.7,
            compute_started_at=10.4,
            compute_ended_at=10.65,
        ),
        first_token_at=10.7,
        first_token_wall_at=100.8,
    )
    state.observe_worker_step(
        WorkerRequestTiming(
            worker_started_at=10.8,
            forward_started_at=10.9,
            forward_ended_at=11.0,
            sampling_started_at=11.1,
            worker_ended_at=11.2,
            compute_started_at=10.95,
            compute_ended_at=11.05,
        ),
        is_prefill=False,
    )
    state.mark_finished(11.3, 101.4)

    assert [step.phase for step in state.worker_steps] == ["prefill", "decode"]
    assert state.first_token_wall_at == pytest.approx(100.8)
    assert state.finished_at == pytest.approx(11.3)
    assert state.claim_trace()
    assert not state.claim_trace()


def test_trace_kv_connector_call_records_interface_and_requests():
    events = []

    with trace_kv_connector_call(
        [events],
        interface="start_load_kv",
        scope="worker",
        request_ids=("request-1", "request-2"),
    ):
        record_kv_connector_retrieve(("request-2",))

    assert len(events) == 1
    event = events[0]
    assert event.interface == "start_load_kv"
    assert event.scope == "worker"
    assert event.call_index >= 1
    assert event.request_ids == ("request-1", "request-2")
    assert event.retrieve_request_ids == ("request-2",)
    assert event.ended_at >= event.started_at
    assert event.ended_wall_time >= event.started_wall_time


def test_record_kv_connector_retrieve_without_active_call_is_noop():
    record_kv_connector_retrieve(("request-1",))


def test_trace_kv_connector_call_records_retrieve_completion():
    events = []

    with trace_kv_connector_call(
        [events],
        interface="get_finished",
        scope="worker",
        request_ids=("running-request",),
    ):
        record_kv_connector_retrieve_completed(("loading-request",))

    assert len(events) == 1
    event = events[0]
    assert event.interface == "get_finished"
    assert event.call_index >= 1
    assert event.request_ids == ("running-request",)
    assert event.retrieve_completed_request_ids == ("loading-request",)


def test_trace_kv_connector_call_records_prefetch_markers():
    events = []

    with trace_kv_connector_call(
        [events],
        interface="get_num_new_matched_tokens",
        scope="scheduler",
        request_ids=("request-1",),
    ):
        record_kv_connector_prefetch_started(("request-1",))
        record_kv_connector_prefetch_started(("request-1",))
        record_kv_connector_prefetch_completed(("request-1",))

    assert len(events) == 1
    event = events[0]
    assert event.prefetch_trigger_request_ids == ("request-1",)
    assert event.prefetch_completed_request_ids == ("request-1",)


def test_record_kv_connector_prefetch_without_active_call_is_noop():
    record_kv_connector_prefetch_started(("request-1",))
    record_kv_connector_prefetch_completed(("request-1",))


def test_trace_layerwise_kv_connector_call_records_layer_metadata():
    events = []
    token = activate_kv_connector_trace_scope(
        [events],
        ("request-1", "request-2"),
    )
    try:
        with trace_layerwise_kv_connector_call(
            "wait_for_layer_load",
            "model.layers.7.self_attn.attn",
        ):
            pass
    finally:
        deactivate_kv_connector_trace_scope(token)

    assert len(events) == 1
    event = events[0]
    assert event.interface == "wait_for_layer_load"
    assert event.scope == "worker"
    assert event.request_ids == ("request-1", "request-2")
    assert event.layer_name == "model.layers.7.self_attn.attn"
    assert event.layer_index == 7


def test_trace_kv_connector_call_records_completion_without_scheduled_ids():
    events = []

    with trace_kv_connector_call(
        [events],
        interface="get_finished",
        scope="worker",
        request_ids=(),
    ):
        record_kv_connector_retrieve_completed(("loading-request",))

    assert len(events) == 1
    event = events[0]
    assert event.request_ids == ()
    assert event.retrieve_completed_request_ids == ("loading-request",)


def test_scheduler_attaches_connector_event_to_retrieve_request():
    scheduled_request = SimpleNamespace(
        request_timing=SimpleNamespace(connector_events=[])
    )
    retrieve_request = SimpleNamespace(
        request_timing=SimpleNamespace(connector_events=[])
    )
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.collect_request_timing = True
    scheduler.requests = {
        "scheduled-request": scheduled_request,
        "retrieve-request": retrieve_request,
    }
    event = KVConnectorTraceEvent(
        interface="start_load_kv",
        scope="worker",
        call_index=1,
        started_at=10.0,
        ended_at=10.1,
        started_wall_time=100.0,
        ended_wall_time=100.1,
        request_ids=("scheduled-request",),
        retrieve_request_ids=("retrieve-request",),
    )

    Scheduler._record_worker_connector_trace_events(
        scheduler,
        SimpleNamespace(request_trace_events=[event]),
    )

    assert retrieve_request.request_timing.connector_events == [event]
    assert scheduled_request.request_timing.connector_events == [event]
