# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

import msgspec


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


class RequestTiming(
    msgspec.Struct,
    array_like=True,
    omit_defaults=True,
    gc=False,
):
    """Request-level TTFT decomposition emitted for tracing and metrics."""

    frontend_preprocess_seconds: float = 0.0
    queue_wait_seconds: float = 0.0
    scheduler_dispatch_seconds: float = 0.0
    prefill_forward_active_seconds: float = 0.0
    prefill_inter_step_gap_seconds: float = 0.0
    first_token_postprocess_seconds: float = 0.0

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
    worker_started_at: float = 0.0
    last_worker_ended_at: float = 0.0
    prefill_forward_active_seconds: float = 0.0
    prefill_inter_step_gap_seconds: float = 0.0
    sampling_started_at: float = 0.0
    first_token_at: float = 0.0

    def mark_queued(self, timestamp: float, wall_timestamp: float) -> None:
        """Record when the request first entered the waiting queue.

        Args:
            timestamp: Monotonic timestamp from the engine core.
            wall_timestamp: Wall-clock timestamp used for frontend durations.
        """
        if self.queued_at == 0.0:
            self.queued_at = timestamp
            self.queued_wall_at = wall_timestamp

    def mark_scheduled(self, timestamp: float) -> None:
        """Record when the request was first admitted by the scheduler.

        Args:
            timestamp: Monotonic timestamp from the engine core.
        """
        if self.scheduled_at == 0.0:
            self.scheduled_at = timestamp

    def observe_worker_step(
        self,
        timing: WorkerRequestTiming,
        first_token_at: float | None = None,
    ) -> None:
        """Accumulate one prefill step using an exclusive time decomposition.

        Args:
            timing: Worker timestamps for the scheduled step.
            first_token_at: Engine-core timestamp when the first output token
                became visible, or ``None`` when this step did not produce a
                token.
        """
        if self.worker_started_at == 0.0:
            self.worker_started_at = timing.worker_started_at
        else:
            self.prefill_inter_step_gap_seconds += max(
                0.0, timing.worker_started_at - self.last_worker_ended_at
            )

        self.prefill_inter_step_gap_seconds += max(
            0.0, timing.forward_started_at - timing.worker_started_at
        )
        self.prefill_forward_active_seconds += max(
            0.0, timing.forward_ended_at - timing.forward_started_at
        )

        if first_token_at is None:
            self.prefill_inter_step_gap_seconds += max(
                0.0, timing.worker_ended_at - timing.forward_ended_at
            )
            self.last_worker_ended_at = timing.worker_ended_at
            return

        self.sampling_started_at = timing.sampling_started_at
        self.first_token_at = first_token_at
        self.prefill_inter_step_gap_seconds += max(
            0.0, self.sampling_started_at - timing.forward_ended_at
        )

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
            scheduler_dispatch_seconds=max(
                0.0, self.worker_started_at - self.scheduled_at
            ),
            prefill_forward_active_seconds=self.prefill_forward_active_seconds,
            prefill_inter_step_gap_seconds=self.prefill_inter_step_gap_seconds,
            first_token_postprocess_seconds=max(
                0.0, self.first_token_at - self.sampling_started_at
            ),
        )
