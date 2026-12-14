# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer import (
    get_kv_transfer_group,
    has_kv_transfer_group,
    kv_transfer_state,
)
from vllm.distributed.kv_transfer.kv_connector.utils import copy_kv_blocks
from vllm.forward_context import (
    get_forward_context,
    is_forward_context_available,
    set_forward_context,
)
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    KVConnectorOutput,
    ModelRunnerOutput,
)
from vllm.v1.request_timing import (
    KVConnectorTraceEvent,
    activate_kv_connector_trace_scope,
    deactivate_kv_connector_trace_scope,
    record_kv_connector_retrieve,
    record_kv_connector_retrieve_completed,
    trace_kv_connector_call,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput


class KVConnector:
    """KVConnector interface used by GPUModelRunner."""

    def pre_forward(self, scheduler_output: "SchedulerOutput") -> None:
        pass

    def post_forward(
        self, finished_req_ids: set[str], wait_for_save: bool = True
    ) -> KVConnectorOutput | None:
        return None

    def no_forward(self, scheduler_output: "SchedulerOutput") -> ModelRunnerOutput:
        return EMPTY_MODEL_RUNNER_OUTPUT

    def set_disabled(self, disabled: bool) -> None:
        pass


class ActiveKVConnector(KVConnector):
    def __init__(
        self, vllm_config: VllmConfig, kv_caches_dict: dict[str, torch.Tensor]
    ):
        self.vllm_config = vllm_config
        self.kv_connector = get_kv_transfer_group()
        # Register kv caches with KV Connector if applicable.
        # TODO: support cross_layers_kv_cache
        # (see https://github.com/vllm-project/vllm/pull/27743)
        self.kv_connector.register_kv_caches(kv_caches_dict)
        self.kv_connector.set_host_xfer_buffer_ops(copy_kv_blocks)

        self._disabled = False
        self._request_trace_events: list[KVConnectorTraceEvent] = []
        self._scheduled_request_ids: tuple[str, ...] = ()
        self._collect_request_timing = False
        self._trace_scope_token = None

    def pre_forward(self, scheduler_output: "SchedulerOutput") -> None:
        if self._disabled:
            return

        kv_connector_metadata = scheduler_output.kv_connector_metadata
        assert kv_connector_metadata is not None
        self._scheduled_request_ids = tuple(scheduler_output.num_scheduled_tokens)
        self._collect_request_timing = scheduler_output.collect_request_timing
        event_lists = (
            [self._request_trace_events] if self._collect_request_timing else []
        )
        self._deactivate_request_trace_scope()
        self._trace_scope_token = activate_kv_connector_trace_scope(
            event_lists,
            self._scheduled_request_ids,
        )
        with trace_kv_connector_call(
            event_lists,
            interface="handle_preemptions",
            scope="worker",
            request_ids=self._scheduled_request_ids,
        ):
            self.kv_connector.handle_preemptions(kv_connector_metadata)
        with trace_kv_connector_call(
            event_lists,
            interface="bind_connector_metadata",
            scope="worker",
            request_ids=self._scheduled_request_ids,
        ):
            self.kv_connector.bind_connector_metadata(kv_connector_metadata)

        # TODO: sort out KV Connectors' use of forward_context
        with trace_kv_connector_call(
            event_lists,
            interface="start_load_kv",
            scope="worker",
            request_ids=self._scheduled_request_ids,
        ):
            if is_forward_context_available():
                self.kv_connector.start_load_kv(get_forward_context())
            else:
                with set_forward_context(None, self.vllm_config):
                    self.kv_connector.start_load_kv(get_forward_context())
            record_kv_connector_retrieve(scheduler_output.external_kv_load_req_ids)

    def post_forward(
        self, finished_req_ids: set[str], wait_for_save: bool = True
    ) -> KVConnectorOutput | None:
        if self._disabled:
            return None

        self._deactivate_request_trace_scope()
        output = KVConnectorOutput(
            request_trace_events=list(self._request_trace_events)
        )
        event_lists = (
            [output.request_trace_events] if self._collect_request_timing else []
        )
        request_ids = tuple(
            dict.fromkeys((*self._scheduled_request_ids, *finished_req_ids))
        )
        if wait_for_save:
            with trace_kv_connector_call(
                event_lists,
                interface="wait_for_save",
                scope="worker",
                request_ids=request_ids,
            ):
                self.kv_connector.wait_for_save()
        with trace_kv_connector_call(
            event_lists,
            interface="get_finished",
            scope="worker",
            request_ids=request_ids,
        ):
            output.finished_sending, output.finished_recving = (
                self.kv_connector.get_finished(finished_req_ids)
            )
            record_kv_connector_retrieve_completed(output.finished_recving or ())
        with trace_kv_connector_call(
            event_lists,
            interface="get_block_ids_with_load_errors",
            scope="worker",
            request_ids=request_ids,
        ):
            output.invalid_block_ids = (
                self.kv_connector.get_block_ids_with_load_errors()
            )
        with trace_kv_connector_call(
            event_lists,
            interface="get_kv_connector_stats",
            scope="worker",
            request_ids=request_ids,
        ):
            output.kv_connector_stats = self.kv_connector.get_kv_connector_stats()
        with trace_kv_connector_call(
            event_lists,
            interface="get_kv_cache_events",
            scope="worker",
            request_ids=request_ids,
        ):
            output.kv_cache_events = (
                self.kv_connector.get_kv_connector_kv_cache_events()
            )
        with trace_kv_connector_call(
            event_lists,
            interface="build_connector_worker_meta",
            scope="worker",
            request_ids=request_ids,
        ):
            output.kv_connector_worker_meta = (
                self.kv_connector.build_connector_worker_meta()
            )
        with trace_kv_connector_call(
            event_lists,
            interface="clear_connector_metadata",
            scope="worker",
            request_ids=request_ids,
        ):
            self.kv_connector.clear_connector_metadata()
        self._request_trace_events = []
        self._scheduled_request_ids = ()
        self._collect_request_timing = False
        return output

    def no_forward(self, scheduler_output: "SchedulerOutput") -> ModelRunnerOutput:
        if self._disabled:
            return EMPTY_MODEL_RUNNER_OUTPUT

        self.pre_forward(scheduler_output)
        finished_req_ids = scheduler_output.finished_req_ids
        kv_connector_output = self.post_forward(finished_req_ids, wait_for_save=False)
        return ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)

    def set_disabled(self, disabled: bool) -> None:
        # Ensure that layer-wise connector hooks aren't called when disabled.
        self._deactivate_request_trace_scope()
        kv_transfer_state._KV_CONNECTOR_AGENT = None if disabled else self.kv_connector
        self._disabled = disabled

    def _deactivate_request_trace_scope(self) -> None:
        if self._trace_scope_token is not None:
            deactivate_kv_connector_trace_scope(self._trace_scope_token)
            self._trace_scope_token = None


NO_OP_KV_CONNECTOR = KVConnector()


def get_kv_connector(
    vllm_config: VllmConfig, kv_caches_dict: dict[str, torch.Tensor]
) -> KVConnector:
    if not has_kv_transfer_group():
        # No-op connector.
        return NO_OP_KV_CONNECTOR

    return ActiveKVConnector(vllm_config, kv_caches_dict)
