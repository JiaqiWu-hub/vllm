# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from vllm.distributed.kv_transfer.kv_connector.v1.example_connector import (  # noqa: E501
    ExampleConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_transfer_state import (
    ensure_kv_transfer_initialized,
    ensure_kv_transfer_shutdown,
    get_kv_transfer_group,
)
from vllm.forward_context import set_forward_context
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request_timing import trace_layerwise_kv_connector_call
from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector
from vllm.v1.worker.kv_connector_model_runner_mixin import KVConnectorModelRunnerMixin

# Importing utils registers TestExampleConnector with the factory
from .utils import create_vllm_config


def _make_scheduler_output(
    request_id: str = "request-1",
    external_kv_load_req_ids: set[str] | None = None,
):
    return SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={request_id: 1},
        total_num_scheduled_tokens=1,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=[],
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        kv_connector_metadata=ExampleConnectorMetadata(),
        collect_request_timing=True,
        external_kv_load_req_ids=external_kv_load_req_ids or set(),
    )


def test_kv_connector_mixin_clears_metadata():
    vllm_config = create_vllm_config(
        kv_connector="TestExampleConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"name": "unit"},
    )

    kv_cache_config = KVCacheConfig(
        num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]
    )
    # Initialize the global connector instance.
    # kv_transfer init now syncs engine_id across TP, so unit tests need
    # a minimal mocked TP group.
    mock_tp_group = MagicMock()
    mock_tp_group.broadcast_object.side_effect = lambda value, src=0: value

    with patch(
        "vllm.distributed.parallel_state.get_tp_group",
        return_value=mock_tp_group,
    ):
        ensure_kv_transfer_initialized(vllm_config, kv_cache_config)

    try:
        # Minimal scheduler output with empty metadata; mixin should still
        # bind/clear metadata even if no loads happen
        scheduler_output = _make_scheduler_output()

        # Invoke the no-forward path which uses the mixin context manager
        output = KVConnectorModelRunnerMixin.kv_connector_no_forward(
            scheduler_output, vllm_config
        )

        # Verify clear_connector_metadata was called on the connector
        connector = get_kv_transfer_group()
        assert connector._connector_metadata is None
        # Test connector wrapper records method calls
        assert connector.call_record.get("bind_connector_metadata", 0) == 1
        assert connector.call_record.get("clear_connector_metadata", 0) == 1
        assert output.kv_connector_output is not None
        assert {
            event.interface for event in output.kv_connector_output.request_trace_events
        } >= {
            "bind_connector_metadata",
            "start_load_kv",
            "get_finished",
            "clear_connector_metadata",
        }
        assert all(
            event.request_ids == ("request-1",)
            for event in output.kv_connector_output.request_trace_events
        )
        start_load_event = next(
            event
            for event in output.kv_connector_output.request_trace_events
            if event.interface == "start_load_kv"
        )
        assert start_load_event.retrieve_request_ids == ()
    finally:
        # Ensure we clean up the global connector between tests
        ensure_kv_transfer_shutdown()


def test_kv_connector_mixin_attributes_async_external_loads_to_start_load_kv():
    vllm_config = create_vllm_config(
        kv_connector="TestExampleConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"name": "unit"},
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]
    )
    mock_tp_group = MagicMock()
    mock_tp_group.broadcast_object.side_effect = lambda value, src=0: value

    with patch(
        "vllm.distributed.parallel_state.get_tp_group",
        return_value=mock_tp_group,
    ):
        ensure_kv_transfer_initialized(vllm_config, kv_cache_config)

    try:
        scheduler_output = _make_scheduler_output(
            external_kv_load_req_ids={"loading-request"}
        )
        output = KVConnectorModelRunnerMixin.kv_connector_no_forward(
            scheduler_output, vllm_config
        )

        assert output.kv_connector_output is not None
        start_load_event = next(
            event
            for event in output.kv_connector_output.request_trace_events
            if event.interface == "start_load_kv"
        )
        assert start_load_event.request_ids == ("request-1",)
        assert start_load_event.retrieve_request_ids == ("loading-request",)
    finally:
        ensure_kv_transfer_shutdown()


def test_kv_connector_mixin_collects_layerwise_calls():
    vllm_config = create_vllm_config(
        kv_connector="TestExampleConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"name": "unit"},
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]
    )
    mock_tp_group = MagicMock()
    mock_tp_group.broadcast_object.side_effect = lambda value, src=0: value

    with patch(
        "vllm.distributed.parallel_state.get_tp_group",
        return_value=mock_tp_group,
    ):
        ensure_kv_transfer_initialized(vllm_config, kv_cache_config)

    try:
        scheduler_output = _make_scheduler_output()
        with (
            set_forward_context(None, vllm_config),
            KVConnectorModelRunnerMixin._get_kv_connector_output(
                scheduler_output,
                wait_for_save=False,
            ) as output,
        ):
            with trace_layerwise_kv_connector_call(
                "wait_for_layer_load",
                "model.layers.7.self_attn.attn",
            ):
                pass

        layer_event = next(
            event
            for event in output.request_trace_events
            if event.interface == "wait_for_layer_load"
        )
        assert layer_event.layer_name == "model.layers.7.self_attn.attn"
        assert layer_event.layer_index == 7
    finally:
        ensure_kv_transfer_shutdown()


def test_active_kv_connector_attributes_async_load_to_start_load_kv():
    vllm_config = create_vllm_config(
        kv_connector="TestExampleConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"name": "unit"},
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]
    )
    mock_tp_group = MagicMock()
    mock_tp_group.broadcast_object.side_effect = lambda value, src=0: value

    with patch(
        "vllm.distributed.parallel_state.get_tp_group",
        return_value=mock_tp_group,
    ):
        ensure_kv_transfer_initialized(vllm_config, kv_cache_config)

    try:
        connector = ActiveKVConnector(vllm_config, {})
        scheduler_output = _make_scheduler_output(
            external_kv_load_req_ids={"loading-request"}
        )
        with patch(
            "vllm.v1.worker.gpu.kv_connector.is_forward_context_available",
            return_value=True,
        ), patch(
            "vllm.v1.worker.gpu.kv_connector.get_forward_context",
            return_value=SimpleNamespace(attn_metadata=None),
        ):
            connector.pre_forward(scheduler_output)
            with trace_layerwise_kv_connector_call(
                "save_kv_layer",
                "model.layers.9.self_attn.attn",
            ):
                pass
        output = connector.post_forward(set(), wait_for_save=False)

        assert output is not None
        start_load_event = next(
            event
            for event in output.request_trace_events
            if event.interface == "start_load_kv"
        )
        assert start_load_event.retrieve_request_ids == ("loading-request",)
        layer_event = next(
            event
            for event in output.request_trace_events
            if event.interface == "save_kv_layer"
        )
        assert layer_event.layer_name == "model.layers.9.self_attn.attn"
        assert layer_event.layer_index == 9
    finally:
        ensure_kv_transfer_shutdown()
