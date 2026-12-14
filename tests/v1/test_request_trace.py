# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest

from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreEventType
from vllm.v1.request import Request, RequestStatus
from vllm.v1.request_timing import (
    KVConnectorTraceEvent,
    QueueWaitReason,
    WorkerRequestTiming,
)
from vllm.v1.request_trace import RequestTraceWriter


def _make_finished_request(request_id: str) -> Request:
    request = Request(
        request_id=request_id,
        prompt_token_ids=[1, 2, 3, 4],
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        client_index=2,
        arrival_time=100.1,
        frontend_started_at=100.0,
    )
    request.mark_queued(timestamp=10.0, wall_timestamp=100.1)
    request.record_event(EngineCoreEventType.QUEUED, 10.0)
    request.set_queue_wait_reason(QueueWaitReason.REMOTE_KV, 10.0, 100.1)
    request.mark_scheduled(10.2, 100.3)
    request.record_event(EngineCoreEventType.SCHEDULED, 10.2)
    request.observe_prefill_worker_step(
        WorkerRequestTiming(
            worker_started_at=10.3,
            forward_started_at=10.4,
            forward_ended_at=10.6,
            sampling_started_at=10.7,
            worker_ended_at=10.8,
            compute_started_at=10.45,
            compute_ended_at=10.65,
        ),
        first_token_at=10.8,
        first_token_wall_at=100.9,
    )
    request.append_output_token_ids([7])
    request.observe_prefill_worker_step(
        WorkerRequestTiming(
            worker_started_at=10.9,
            forward_started_at=11.0,
            forward_ended_at=11.1,
            sampling_started_at=11.2,
            worker_ended_at=11.3,
            compute_started_at=11.0,
            compute_ended_at=11.1,
        ),
        is_prefill=False,
    )
    request.append_output_token_ids([8])
    request.request_timing.connector_events.append(
        KVConnectorTraceEvent(
            interface="get_num_new_matched_tokens",
            scope="scheduler",
            call_index=1,
            started_at=10.05,
            ended_at=10.15,
            started_wall_time=100.15,
            ended_wall_time=100.25,
            request_ids=(request_id,),
            prefetch_trigger_request_ids=(request_id,),
            prefetch_completed_request_ids=(request_id,),
        )
    )
    request.status = RequestStatus.FINISHED_LENGTH_CAPPED
    request.mark_finished(11.4, 101.5)
    return request


def test_request_trace_writer_emits_one_json_record_per_request(tmp_path):
    trace_file = tmp_path / "request-trace.jsonl"
    writer = RequestTraceWriter(str(trace_file), engine_index=3)
    request = _make_finished_request("request-1")

    writer.write(request)
    writer.write(request)

    records = [
        json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 1

    record = records[0]
    assert record["schema_version"] == 8
    assert record["request_id"] == "request-1"
    assert record["engine_index"] == 3
    assert record["finish_reason"] == "length"
    assert record["status"] == "FINISHED_LENGTH_CAPPED"
    timestamps = record["timestamps_ms"]
    assert timestamps["arrival_wall"] == 100100
    assert timestamps["frontend_started_wall"] == 100000
    assert timestamps["queued_wall"] == 100100
    assert timestamps["scheduled_wall"] == 100300
    assert timestamps["first_token_wall"] == 100900
    assert timestamps["finished_wall"] == 101500
    assert all(
        isinstance(value, int) for value in timestamps.values() if value is not None
    )
    assert not any(key.endswith("_monotonic_s") for key in timestamps)
    assert len(record["queue_wait_intervals"]) == 1
    queue_interval = record["queue_wait_intervals"][0]
    assert queue_interval["reason"] == "remote_kv"
    assert queue_interval["started_wall_ms"] == 100100
    assert queue_interval["ended_wall_ms"] == 100300
    assert queue_interval["duration_ms"] == pytest.approx(200.0)
    assert [event["event"] for event in record["schedule_events"]] == [
        "QUEUED",
        "SCHEDULED",
    ]
    assert all(
        isinstance(event["event_wall_ms"], int) for event in record["schedule_events"]
    )
    assert [event["elapsed_ms"] for event in record["schedule_events"]] == [
        pytest.approx(0.0),
        pytest.approx(200.0),
    ]
    assert [step["phase"] for step in record["worker_steps"]] == [
        "prefill",
        "decode",
    ]
    assert record["connector_calls"] == [
        {
            "interface": "get_num_new_matched_tokens",
            "scope": "scheduler",
            "call_index": 1,
            "request_ids": ["request-1"],
            "retrieve_request_ids": [],
            "retrieve_completed_request_ids": [],
            "prefetch_trigger_request_ids": ["request-1"],
            "prefetch_completed_request_ids": ["request-1"],
            "started_wall_ms": 100150,
            "ended_wall_ms": 100250,
            "duration_ms": pytest.approx(100.0),
        }
    ]
    first_step = record["worker_steps"][0]
    assert first_step["worker_started_wall_ms"] == 100400
    assert first_step["forward_started_wall_ms"] == 100500
    assert first_step["forward_ended_wall_ms"] == 100700
    assert first_step["sampling_started_wall_ms"] == 100800
    assert first_step["compute_started_wall_ms"] == 100550
    assert first_step["compute_ended_wall_ms"] == 100750
    assert first_step["compute_duration_ms"] == pytest.approx(200.0)
    assert first_step["worker_ended_wall_ms"] == 100900
    assert first_step["produced_first_token"]
    assert not any(
        key.endswith("_monotonic_s") for step in record["worker_steps"] for key in step
    )


def test_request_trace_connector_call_includes_layer_metadata():
    event = KVConnectorTraceEvent(
        interface="save_kv_layer",
        scope="worker",
        call_index=3,
        started_at=10.0,
        ended_at=10.2,
        started_wall_time=100.0,
        ended_wall_time=100.2,
        request_ids=("request-1",),
        layer_name="model.layers.12.self_attn.attn",
        layer_index=12,
    )

    record = RequestTraceWriter._connector_call_record(event)

    assert record["interface"] == "save_kv_layer"
    assert record["layer_name"] == "model.layers.12.self_attn.attn"
    assert record["layer_index"] == 12
