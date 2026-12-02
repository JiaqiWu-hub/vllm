# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.v1.request_timing import RequestTimingState, WorkerRequestTiming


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
        )
    )
    state.observe_worker_step(
        WorkerRequestTiming(
            worker_started_at=11.0,
            forward_started_at=11.1,
            forward_ended_at=11.4,
            sampling_started_at=11.5,
            worker_ended_at=11.6,
        ),
        first_token_at=11.6,
    )

    timing = state.snapshot()
    assert timing is not None
    assert timing.frontend_preprocess_seconds == pytest.approx(0.2)
    assert timing.queue_wait_seconds == pytest.approx(0.1)
    assert timing.scheduler_dispatch_seconds == pytest.approx(0.1)
    assert timing.prefill_forward_active_seconds == pytest.approx(0.5)
    assert timing.prefill_inter_step_gap_seconds == pytest.approx(0.8)
    assert timing.first_token_postprocess_seconds == pytest.approx(0.1)
    assert timing.total_seconds == pytest.approx(1.8)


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
        )
    )

    assert state.snapshot() is None
