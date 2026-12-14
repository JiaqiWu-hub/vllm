# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
from typing import TYPE_CHECKING, Any

from vllm import envs
from vllm.logger import init_logger
from vllm.v1.request_timing import (
    KVConnectorTraceEvent,
    QueueWaitInterval,
    WorkerStepTrace,
)

if TYPE_CHECKING:
    from vllm.v1.request import Request

logger = init_logger(__name__)


class RequestTraceWriter:
    """Write one complete JSONL trace record when a request finishes."""

    SCHEMA_VERSION = 8

    def __init__(self, trace_file: str, engine_index: int) -> None:
        self.trace_file = trace_file
        self.engine_index = engine_index
        self._write_failed = False

    @classmethod
    def from_env(cls, engine_index: int) -> "RequestTraceWriter | None":
        """Create a writer from the request trace environment variables."""
        if not envs.VLLM_REQUEST_TRACE_ENABLED:
            return None
        trace_file = envs.VLLM_REQUEST_TRACE_FILE
        if not trace_file:
            return None
        return cls(trace_file, engine_index)

    def write(self, request: "Request") -> None:
        """Append one request trace record to the JSONL file.

        The timing state claims the record before serialization so concurrent or
        repeated completion paths cannot write the same request twice.

        Args:
            request: Finished scheduler request with retained timing state.
        """
        timing = request.request_timing
        if not timing.claim_trace():
            return

        record = self._build_record(request)
        payload = (
            json.dumps(
                record,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
            + b"\n"
        )

        try:
            fd = os.open(
                self.trace_file,
                os.O_APPEND | os.O_CREAT | os.O_WRONLY,
                0o644,
            )
            try:
                written = os.write(fd, payload)
                if written != len(payload):
                    raise OSError(
                        f"partial request trace write: {written}/{len(payload)} bytes"
                    )
            finally:
                os.close(fd)
        except OSError:
            if not self._write_failed:
                logger.exception(
                    "Failed to write request trace record to %s",
                    self.trace_file,
                )
            self._write_failed = True
            return

        self._write_failed = False

    def _build_record(self, request: "Request") -> dict[str, Any]:
        timing = request.request_timing
        finish_reason = request.get_finished_reason()
        wall_offset = timing.finished_wall_at - timing.finished_at

        queued_to_finished = self._elapsed_seconds(
            timing.queued_at,
            timing.finished_at,
        )
        queued_to_first_token = self._elapsed_seconds(
            timing.queued_at,
            timing.first_token_at,
        )
        first_token_to_finished = self._elapsed_seconds(
            timing.first_token_at,
            timing.finished_at,
        )

        return {
            "schema_version": self.SCHEMA_VERSION,
            "request_id": request.request_id,
            "external_request_id": request.external_request_id,
            "client_index": request.client_index,
            "engine_index": self.engine_index,
            "pid": os.getpid(),
            "status": str(request.status),
            "finish_reason": str(finish_reason) if finish_reason is not None else None,
            "prompt_tokens": request.num_prompt_tokens,
            "output_tokens": request.num_output_tokens,
            "max_tokens": request.max_tokens,
            "num_preemptions": request.num_preemptions,
            "timestamps_ms": {
                "arrival_wall": self._wall_time_to_ms(request.arrival_time),
                "frontend_started_wall": self._wall_time_to_ms(
                    timing.frontend_started_at
                ),
                "queued_wall": self._wall_time_to_ms(timing.queued_wall_at),
                "scheduled_wall": self._wall_time_to_ms(timing.scheduled_wall_at),
                "first_token_wall": self._wall_time_to_ms(timing.first_token_wall_at),
                "finished_wall": self._wall_time_to_ms(timing.finished_wall_at),
            },
            "durations_ms": {
                "frontend_preprocess": self._seconds_to_ms(
                    max(0.0, timing.queued_wall_at - timing.frontend_started_at)
                ),
                "queue_wait": self._seconds_to_ms(
                    self._elapsed_seconds(timing.queued_at, timing.scheduled_at)
                ),
                "queue_remote_kv": self._seconds_to_ms(timing.queue_remote_kv_seconds),
                "queue_capacity": self._seconds_to_ms(timing.queue_capacity_seconds),
                "queue_constraint": self._seconds_to_ms(
                    timing.queue_constraint_seconds
                ),
                "queue_ready": self._seconds_to_ms(timing.queue_ready_seconds),
                "scheduler_dispatch": self._seconds_to_ms(
                    self._elapsed_seconds(
                        timing.scheduled_at,
                        timing.worker_started_at,
                    )
                ),
                "prefill_forward_active": self._seconds_to_ms(
                    timing.prefill_forward_active_seconds
                ),
                "prefill_inter_step_gap": self._seconds_to_ms(
                    timing.prefill_inter_step_gap_seconds
                ),
                "queued_to_first_token": self._seconds_to_ms(queued_to_first_token),
                "first_token_to_finished": self._seconds_to_ms(first_token_to_finished),
                "queued_to_finished": self._seconds_to_ms(queued_to_finished),
            },
            "queue_wait_intervals": [
                self._queue_interval_record(interval, wall_offset)
                for interval in timing.queue_wait_intervals
            ],
            "schedule_events": [
                {
                    "event": event.event,
                    "event_wall_ms": self._wall_time_to_ms(event.wall_time),
                    "elapsed_ms": self._seconds_to_ms(
                        max(0.0, event.timestamp - timing.queued_at)
                    )
                    if timing.queued_at != 0.0
                    else None,
                }
                for event in timing.schedule_events
            ],
            "connector_calls": [
                self._connector_call_record(event) for event in timing.connector_events
            ],
            "worker_steps": [
                self._worker_step_record(index, step, wall_offset)
                for index, step in enumerate(timing.worker_steps)
            ],
        }

    @staticmethod
    def _queue_interval_record(
        interval: QueueWaitInterval,
        wall_offset: float,
    ) -> dict[str, Any]:
        return {
            "reason": interval.reason.value,
            "started_wall_ms": RequestTraceWriter._wall_time_to_ms(
                interval.started_wall_time or (interval.started_at + wall_offset)
            ),
            "ended_wall_ms": RequestTraceWriter._wall_time_to_ms(
                interval.ended_wall_time or (interval.ended_at + wall_offset)
            ),
            "duration_ms": RequestTraceWriter._seconds_to_ms(
                max(0.0, interval.ended_at - interval.started_at)
            ),
        }

    @staticmethod
    def _connector_call_record(event: KVConnectorTraceEvent) -> dict[str, Any]:
        record: dict[str, Any] = {
            "interface": event.interface,
            "scope": event.scope,
            "call_index": event.call_index,
            "request_ids": list(event.request_ids),
            "retrieve_request_ids": list(event.retrieve_request_ids),
            "retrieve_completed_request_ids": list(
                event.retrieve_completed_request_ids
            ),
            "prefetch_trigger_request_ids": list(
                event.prefetch_trigger_request_ids
            ),
            "prefetch_completed_request_ids": list(
                event.prefetch_completed_request_ids
            ),
            "started_wall_ms": RequestTraceWriter._wall_time_to_ms(
                event.started_wall_time
            ),
            "ended_wall_ms": RequestTraceWriter._wall_time_to_ms(event.ended_wall_time),
            "duration_ms": RequestTraceWriter._seconds_to_ms(
                max(0.0, event.ended_at - event.started_at)
            ),
        }
        if event.layer_name:
            record["layer_name"] = event.layer_name
            record["layer_index"] = event.layer_index
        return record

    @staticmethod
    def _worker_step_record(
        index: int,
        step: WorkerStepTrace,
        wall_offset: float,
    ) -> dict[str, Any]:
        return {
            "index": index,
            "phase": step.phase,
            "worker_started_wall_ms": RequestTraceWriter._wall_time_to_ms(
                step.worker_started_at + wall_offset
            ),
            "forward_started_wall_ms": RequestTraceWriter._wall_time_to_ms(
                step.forward_started_at + wall_offset
            ),
            "forward_ended_wall_ms": RequestTraceWriter._wall_time_to_ms(
                step.forward_ended_at + wall_offset
            ),
            "sampling_started_wall_ms": RequestTraceWriter._wall_time_to_ms(
                step.sampling_started_at + wall_offset
            ),
            "compute_started_wall_ms": RequestTraceWriter._wall_time_to_ms(
                step.compute_started_at + wall_offset
            ),
            "compute_ended_wall_ms": RequestTraceWriter._wall_time_to_ms(
                step.compute_ended_at + wall_offset
            ),
            "worker_ended_wall_ms": RequestTraceWriter._wall_time_to_ms(
                step.worker_ended_at + wall_offset
            ),
            "worker_duration_ms": RequestTraceWriter._seconds_to_ms(
                max(0.0, step.worker_ended_at - step.worker_started_at)
            ),
            "forward_duration_ms": RequestTraceWriter._seconds_to_ms(
                max(0.0, step.forward_ended_at - step.forward_started_at)
            ),
            "compute_duration_ms": RequestTraceWriter._seconds_to_ms(
                max(0.0, step.compute_ended_at - step.compute_started_at)
            ),
            "sampling_to_worker_end_ms": RequestTraceWriter._seconds_to_ms(
                max(0.0, step.worker_ended_at - step.sampling_started_at)
            ),
            "produced_first_token": step.produced_first_token,
        }

    @staticmethod
    def _elapsed_seconds(start: float, end: float) -> float:
        if start == 0.0 or end == 0.0:
            return 0.0
        return max(0.0, end - start)

    @staticmethod
    def _seconds_to_ms(seconds: float) -> float:
        return seconds * 1000.0

    @staticmethod
    def _wall_time_to_ms(value: float) -> int | None:
        return round(value * 1000) if value != 0.0 else None
