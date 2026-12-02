# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest

from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreEventType
from vllm.v1.request import Request, RequestStatus
from vllm.v1.request_timing import QueueWaitReason, WorkerRequestTiming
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
        ),
        is_prefill=False,
    )
    request.append_output_token_ids([8])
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
    assert record["request_id"] == "request-1"
    assert record["engine_index"] == 3
    assert record["finish_reason"] == "length"
    assert record["status"] == "FINISHED_LENGTH_CAPPED"
    assert record["timestamps"]["first_token_wall_s"] == pytest.approx(100.9)
    assert record["timestamps"]["finished_wall_s"] == pytest.approx(101.5)
    assert len(record["queue_wait_intervals"]) == 1
    assert record["queue_wait_intervals"][0]["reason"] == "remote_kv"
    assert [event["event"] for event in record["schedule_events"]] == [
        "QUEUED",
        "SCHEDULED",
    ]
    assert [step["phase"] for step in record["worker_steps"]] == [
        "prefill",
        "decode",
    ]
    assert record["worker_steps"][0]["produced_first_token"]
