# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import enum
import re
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field

import msgspec


class QueueWaitReason(enum.StrEnum):
    """Mutually exclusive reasons for time spent in the request queue."""

    REMOTE_KV = "remote_kv"
    CAPACITY = "capacity"
    CONSTRAINT = "constraint"
    READY = "ready"


class KVConnectorTraceEvent(
    msgspec.Struct,
    array_like=True,
    omit_defaults=True,
    gc=False,
):
    """One external KV connector API call retained for request tracing."""

    interface: str
    scope: str
    call_index: int
    started_at: float
    ended_at: float
    started_wall_time: float
    ended_wall_time: float
    request_ids: tuple[str, ...]
    retrieve_request_ids: tuple[str, ...] = ()
    retrieve_completed_request_ids: tuple[str, ...] = ()
    prefetch_trigger_request_ids: tuple[str, ...] = ()
    prefetch_completed_request_ids: tuple[str, ...] = ()
    layer_name: str = ""
    layer_index: int = -1


_active_kv_connector_trace_event: ContextVar[KVConnectorTraceEvent | None] = ContextVar(
    "active_kv_connector_trace_event", default=None
)
_active_kv_connector_trace_context: ContextVar[
    tuple[tuple[list[KVConnectorTraceEvent], ...], tuple[str, ...]] | None
] = ContextVar("active_kv_connector_trace_context", default=None)
_connector_call_indices: dict[tuple[str, str], int] = {}
_LAYER_INDEX_PATTERN = re.compile(r"(?:^|[._])layers?[._](\d+)(?:[._]|$)")


def _next_kv_connector_call_index(scope: str, interface: str) -> int:
    call_index_key = (scope, interface)
    call_index = _connector_call_indices.get(call_index_key, 0) + 1
    _connector_call_indices[call_index_key] = call_index
    return call_index


def record_kv_connector_retrieve(
    request_ids: Iterable[str],
) -> None:
    """Mark the active connector call as having submitted RETRIEVE work.

    Args:
        request_ids: Requests for which RETRIEVE work was successfully submitted.
    """
    target_request_ids = tuple(request_ids)
    if not target_request_ids:
        return

    event = _active_kv_connector_trace_event.get()
    if event is None:
        return

    merged_request_ids = tuple(
        dict.fromkeys((*event.retrieve_request_ids, *target_request_ids))
    )
    event.retrieve_request_ids = merged_request_ids


def record_kv_connector_retrieve_completed(
    request_ids: Iterable[str],
) -> None:
    """Mark the active connector call as observing completed RETRIEVE work.

    Args:
        request_ids: Requests whose RETRIEVE work was observed as complete.
    """
    event = _active_kv_connector_trace_event.get()
    if event is None:
        return

    merged_request_ids = tuple(
        dict.fromkeys((*event.retrieve_completed_request_ids, *request_ids))
    )
    event.retrieve_completed_request_ids = merged_request_ids


def record_kv_connector_prefetch_started(request_ids: Iterable[str]) -> None:
    """Mark the active connector call as triggering PREFETCH work.

    Args:
        request_ids: Requests whose PREFETCH work was triggered by this call.
    """
    event = _active_kv_connector_trace_event.get()
    if event is None:
        return

    merged_request_ids = tuple(
        dict.fromkeys((*event.prefetch_trigger_request_ids, *request_ids))
    )
    event.prefetch_trigger_request_ids = merged_request_ids


def record_kv_connector_prefetch_completed(request_ids: Iterable[str]) -> None:
    """Mark the active connector call as observing completed PREFETCH work.

    Args:
        request_ids: Requests whose PREFETCH work was observed as complete.
    """
    event = _active_kv_connector_trace_event.get()
    if event is None:
        return

    merged_request_ids = tuple(
        dict.fromkeys((*event.prefetch_completed_request_ids, *request_ids))
    )
    event.prefetch_completed_request_ids = merged_request_ids


@contextmanager
def trace_kv_connector_call(
    event_lists: Iterable[list[KVConnectorTraceEvent]],
    interface: str,
    scope: str,
    request_ids: Iterable[str],
    layer_name: str = "",
    layer_index: int = -1,
) -> Iterator[None]:
    """Record one external KV connector API call in request trace event lists.

    Args:
        event_lists: Request-owned event lists that should receive the call.
        interface: Connector API method name.
        scope: Process-side scope, either ``scheduler`` or ``worker``.
        request_ids: Requests associated with the connector call.
        layer_name: Model layer associated with a layer-wise call.
        layer_index: Parsed model layer index, or ``-1`` when unavailable.
    """
    target_event_lists = tuple(event_lists)
    target_request_ids = tuple(request_ids)
    if not target_event_lists:
        yield
        return

    started_at = time.monotonic()
    started_wall_time = time.time()
    event = KVConnectorTraceEvent(
        interface=interface,
        scope=scope,
        call_index=_next_kv_connector_call_index(scope, interface),
        started_at=started_at,
        ended_at=started_at,
        started_wall_time=started_wall_time,
        ended_wall_time=started_wall_time,
        request_ids=target_request_ids,
        layer_name=layer_name,
        layer_index=layer_index,
    )
    token = _active_kv_connector_trace_event.set(event)
    try:
        yield
    finally:
        event.ended_at = time.monotonic()
        event.ended_wall_time = time.time()
        _active_kv_connector_trace_event.reset(token)
        for event_list in target_event_lists:
            event_list.append(event)


def activate_kv_connector_trace_scope(
    event_lists: Iterable[list[KVConnectorTraceEvent]],
    request_ids: Iterable[str],
) -> Token[
    tuple[tuple[list[KVConnectorTraceEvent], ...], tuple[str, ...]] | None
]:
    """Activate request trace collection for layer-wise connector calls.

    Args:
        event_lists: Request-owned event lists that should receive layer calls.
        request_ids: Requests scheduled in the current worker step.

    Returns:
        Context token used to restore the previous trace scope.
    """
    target_event_lists = tuple(event_lists)
    if not target_event_lists:
        return _active_kv_connector_trace_context.set(None)
    return _active_kv_connector_trace_context.set(
        (target_event_lists, tuple(request_ids))
    )


def deactivate_kv_connector_trace_scope(
    token: Token[
        tuple[tuple[list[KVConnectorTraceEvent], ...], tuple[str, ...]] | None
    ],
) -> None:
    """Restore the request trace scope active before a worker step."""
    _active_kv_connector_trace_context.reset(token)


def _layer_index_from_name(layer_name: str) -> int:
    match = _LAYER_INDEX_PATTERN.search(layer_name)
    return int(match.group(1)) if match is not None else -1


@contextmanager
def trace_layerwise_kv_connector_call(
    interface: str,
    layer_name: str,
) -> Iterator[None]:
    """Trace one per-layer KV connector call in the active worker step."""
    trace_context = _active_kv_connector_trace_context.get()
    if trace_context is None:
        yield
        return

    event_lists, request_ids = trace_context
    with trace_kv_connector_call(
        event_lists,
        interface=interface,
        scope="worker",
        request_ids=request_ids,
        layer_name=layer_name,
        layer_index=_layer_index_from_name(layer_name),
    ):
        yield


class WorkerRequestTiming(
    msgspec.Struct,
    array_like=True,
    omit_defaults=True,
    gc=False,
):
    """Monotonic timestamps recorded by a worker for one scheduled step."""

    worker_started_at: float
    forward_started_at: float
    forward_ended_at: float
    sampling_started_at: float
    worker_ended_at: float
    compute_started_at: float = 0.0
    compute_ended_at: float = 0.0


@dataclass
class WorkerStepTrace:
    """Monotonic timestamps retained for one scheduled worker step."""

    phase: str
    worker_started_at: float
    forward_started_at: float
    forward_ended_at: float
    sampling_started_at: float
    worker_ended_at: float
    compute_started_at: float = 0.0
    compute_ended_at: float = 0.0
    produced_first_token: bool = False


@dataclass
class QueueWaitInterval:
    """One contiguous interval spent waiting for a specific reason."""

    reason: QueueWaitReason
    started_at: float
    ended_at: float
    started_wall_time: float
    ended_wall_time: float


@dataclass
class RequestScheduleEvent:
    """One scheduler lifecycle event retained for request tracing."""

    event: str
    timestamp: float
    wall_time: float


class RequestTiming(
    msgspec.Struct,
    array_like=True,
    omit_defaults=True,
    gc=False,
):
    """Request-level TTFT decomposition emitted for tracing and metrics."""

    frontend_preprocess_seconds: float = 0.0
    queue_wait_seconds: float = 0.0
    queue_remote_kv_seconds: float = 0.0
    queue_capacity_seconds: float = 0.0
    queue_constraint_seconds: float = 0.0
    queue_ready_seconds: float = 0.0
    scheduler_dispatch_seconds: float = 0.0
    prefill_forward_active_seconds: float = 0.0
    prefill_inter_step_gap_seconds: float = 0.0
    first_token_postprocess_seconds: float = 0.0
    # Wall-clock timestamp when the engine core observed the first token.
    first_token_wall_time: float = 0.0

    @property
    def total_seconds(self) -> float:
        return (
            self.frontend_preprocess_seconds
            + self.queue_wait_seconds
            + self.scheduler_dispatch_seconds
            + self.prefill_forward_active_seconds
            + self.prefill_inter_step_gap_seconds
            + self.first_token_postprocess_seconds
        )


@dataclass
class RequestTimingState:
    """Mutable request timing state maintained by the scheduler."""

    frontend_started_at: float
    queued_at: float = 0.0
    queued_wall_at: float = 0.0
    scheduled_at: float = 0.0
    scheduled_wall_at: float = 0.0
    worker_started_at: float = 0.0
    last_worker_ended_at: float = 0.0
    prefill_forward_active_seconds: float = 0.0
    prefill_inter_step_gap_seconds: float = 0.0
    sampling_started_at: float = 0.0
    first_token_compute_ended_at: float = 0.0
    first_token_at: float = 0.0
    first_token_wall_at: float = 0.0
    queue_wait_reason: QueueWaitReason = QueueWaitReason.READY
    queue_reason_started_at: float = 0.0
    queue_reason_started_wall_at: float = 0.0
    queue_remote_kv_seconds: float = 0.0
    queue_capacity_seconds: float = 0.0
    queue_constraint_seconds: float = 0.0
    queue_ready_seconds: float = 0.0
    queue_wait_intervals: list[QueueWaitInterval] = field(default_factory=list)
    worker_steps: list[WorkerStepTrace] = field(default_factory=list)
    schedule_events: list[RequestScheduleEvent] = field(default_factory=list)
    connector_events: list[KVConnectorTraceEvent] = field(default_factory=list)
    finished_at: float = 0.0
    finished_wall_at: float = 0.0
    trace_emitted: bool = False

    def mark_queued(self, timestamp: float, wall_timestamp: float) -> None:
        """Record when the request first entered the waiting queue.

        Args:
            timestamp: Monotonic timestamp from the engine core.
            wall_timestamp: Wall-clock timestamp used for frontend durations.
        """
        if self.queued_at == 0.0:
            self.queued_at = timestamp
            self.queued_wall_at = wall_timestamp
            self.queue_wait_reason = QueueWaitReason.READY
            self.queue_reason_started_at = timestamp
            self.queue_reason_started_wall_at = wall_timestamp

    def record_schedule_event(
        self,
        event: str,
        timestamp: float,
        wall_timestamp: float,
    ) -> None:
        """Retain one scheduler lifecycle event."""
        self.schedule_events.append(
            RequestScheduleEvent(
                event=event,
                timestamp=timestamp,
                wall_time=wall_timestamp,
            )
        )

    def close_queue_wait_interval(
        self,
        timestamp: float,
        wall_timestamp: float = 0.0,
    ) -> None:
        """Accumulate time spent in the current queue-wait reason.

        Args:
            timestamp: Engine-core monotonic timestamp when the interval ends.
            wall_timestamp: Wall-clock timestamp when the interval ends.
        """
        if self.queued_at == 0.0 or self.scheduled_at != 0.0:
            return
        if self.queue_reason_started_at == 0.0:
            return

        elapsed = max(0.0, timestamp - self.queue_reason_started_at)
        if self.queue_wait_reason == QueueWaitReason.REMOTE_KV:
            self.queue_remote_kv_seconds += elapsed
        elif self.queue_wait_reason == QueueWaitReason.CAPACITY:
            self.queue_capacity_seconds += elapsed
        elif self.queue_wait_reason == QueueWaitReason.CONSTRAINT:
            self.queue_constraint_seconds += elapsed
        else:
            self.queue_ready_seconds += elapsed
        if elapsed > 0.0:
            if (
                self.queue_wait_intervals
                and self.queue_wait_intervals[-1].reason == self.queue_wait_reason
                and self.queue_wait_intervals[-1].ended_at
                == self.queue_reason_started_at
            ):
                self.queue_wait_intervals[-1].ended_at = timestamp
                self.queue_wait_intervals[-1].ended_wall_time = wall_timestamp
            else:
                self.queue_wait_intervals.append(
                    QueueWaitInterval(
                        reason=self.queue_wait_reason,
                        started_at=self.queue_reason_started_at,
                        ended_at=timestamp,
                        started_wall_time=self.queue_reason_started_wall_at,
                        ended_wall_time=wall_timestamp,
                    )
                )
        self.queue_reason_started_at = 0.0
        self.queue_reason_started_wall_at = 0.0

    def set_queue_wait_reason(
        self,
        reason: QueueWaitReason,
        timestamp: float,
        wall_timestamp: float = 0.0,
    ) -> None:
        """Set the reason that applies until the next scheduler observation.

        Args:
            reason: Mutually exclusive reason for the upcoming wait interval.
            timestamp: Engine-core monotonic timestamp when the reason starts.
            wall_timestamp: Wall-clock timestamp when the reason starts.
        """
        if self.queued_at == 0.0 or self.scheduled_at != 0.0:
            return
        if self.queue_reason_started_at != 0.0:
            if self.queue_wait_reason == reason:
                return
            self.close_queue_wait_interval(timestamp, wall_timestamp)
        self.queue_wait_reason = reason
        self.queue_reason_started_at = timestamp
        self.queue_reason_started_wall_at = wall_timestamp

    def mark_scheduled(self, timestamp: float, wall_timestamp: float = 0.0) -> None:
        """Record when the request was first admitted by the scheduler.

        Args:
            timestamp: Monotonic timestamp from the engine core.
            wall_timestamp: Wall-clock timestamp for this transition.
        """
        if self.scheduled_at == 0.0:
            self.close_queue_wait_interval(timestamp, wall_timestamp)
            self.scheduled_at = timestamp
            self.scheduled_wall_at = wall_timestamp

    def observe_worker_step(
        self,
        timing: WorkerRequestTiming,
        first_token_at: float | None = None,
        first_token_wall_at: float | None = None,
        is_prefill: bool = True,
    ) -> None:
        """Retain one worker step and accumulate prefill timing.

        Args:
            timing: Worker timestamps for the scheduled step.
            first_token_at: Engine-core timestamp when the first output token
                became visible, or ``None`` when this step did not produce a
                token.
            first_token_wall_at: Wall-clock timestamp paired with
                ``first_token_at``.
            is_prefill: Whether the worker step belongs to the prefill phase.
        """
        produced_first_token = first_token_at is not None
        self.worker_steps.append(
            WorkerStepTrace(
                phase="prefill" if is_prefill else "decode",
                worker_started_at=timing.worker_started_at,
                forward_started_at=timing.forward_started_at,
                forward_ended_at=timing.forward_ended_at,
                sampling_started_at=timing.sampling_started_at,
                worker_ended_at=timing.worker_ended_at,
                compute_started_at=timing.compute_started_at,
                compute_ended_at=timing.compute_ended_at,
                produced_first_token=produced_first_token,
            )
        )

        if not is_prefill:
            return

        if self.worker_started_at == 0.0:
            self.worker_started_at = timing.worker_started_at
        else:
            self.prefill_inter_step_gap_seconds += max(
                0.0, timing.worker_started_at - self.last_worker_ended_at
            )

        self.prefill_inter_step_gap_seconds += max(
            0.0, timing.compute_started_at - timing.worker_started_at
        )
        self.prefill_forward_active_seconds += max(
            0.0, timing.compute_ended_at - timing.compute_started_at
        )

        if first_token_at is None:
            self.prefill_inter_step_gap_seconds += max(
                0.0, timing.worker_ended_at - timing.compute_ended_at
            )
            self.last_worker_ended_at = timing.worker_ended_at
            return

        self.sampling_started_at = timing.sampling_started_at
        self.first_token_compute_ended_at = timing.compute_ended_at
        self.first_token_at = first_token_at
        self.first_token_wall_at = first_token_wall_at or time.time()

    def mark_finished(self, timestamp: float, wall_timestamp: float) -> None:
        """Record terminal timestamps and close any active queue interval."""
        if self.finished_at != 0.0:
            return
        self.close_queue_wait_interval(timestamp, wall_timestamp)
        self.finished_at = timestamp
        self.finished_wall_at = wall_timestamp

    def claim_trace(self) -> bool:
        """Claim ownership for emitting this request's trace record."""
        if self.trace_emitted:
            return False
        self.trace_emitted = True
        return True

    def snapshot(self) -> RequestTiming | None:
        """Return the completed TTFT decomposition, if the request has one.

        Returns:
            A request timing snapshot after the first output token is observed;
            otherwise, ``None``.
        """
        if (
            self.queued_at == 0.0
            or self.scheduled_at == 0.0
            or self.worker_started_at == 0.0
            or self.first_token_at == 0.0
        ):
            return None

        return RequestTiming(
            frontend_preprocess_seconds=max(
                0.0, self.queued_wall_at - self.frontend_started_at
            ),
            queue_wait_seconds=max(0.0, self.scheduled_at - self.queued_at),
            queue_remote_kv_seconds=self.queue_remote_kv_seconds,
            queue_capacity_seconds=self.queue_capacity_seconds,
            queue_constraint_seconds=self.queue_constraint_seconds,
            queue_ready_seconds=self.queue_ready_seconds,
            scheduler_dispatch_seconds=max(
                0.0, self.worker_started_at - self.scheduled_at
            ),
            prefill_forward_active_seconds=self.prefill_forward_active_seconds,
            prefill_inter_step_gap_seconds=self.prefill_inter_step_gap_seconds,
            first_token_postprocess_seconds=max(
                0.0, self.first_token_at - self.first_token_compute_ended_at
            ),
            first_token_wall_time=self.first_token_wall_at,
        )
