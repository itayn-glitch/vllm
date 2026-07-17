# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode import speculator as speculator_module
from vllm.v1.worker.gpu.spec_decode.autoregressive import cudagraph_utils
from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import (
    SpeculatorCudaGraphManager,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator


class _DraftSpeculatorForTest(DraftModelSpeculator):
    def init_cudagraph_manager(self, *args, **kwargs):
        raise NotImplementedError

    def capture(self, *args, **kwargs):
        raise NotImplementedError

    def load_draft_model(self, *args, **kwargs):
        raise NotImplementedError

    def propose(self, *args, **kwargs):
        raise NotImplementedError


def _manager(dp_size: int = 1) -> SpeculatorCudaGraphManager:
    # The lifecycle factory is CPU-only; bypass CUDA graph-manager construction.
    manager = object.__new__(SpeculatorCudaGraphManager)
    manager.max_num_reqs = 4
    manager.dp_size = dp_size
    return manager


def test_speculator_capture_rebuilds_metadata_for_warmup_and_capture(monkeypatch):
    target_input_buffers = object()
    target_attn_groups = [[object()]]
    prepared_states = []
    forward_calls = []

    def fake_prepare_inputs_to_capture(*args, **kwargs):
        assert args[3] is target_input_buffers
        assert args[5] is target_attn_groups
        state = {
            "metadata": {"generation": len(prepared_states)},
            "slot_mappings": {"generation": len(prepared_states)},
        }
        prepared_states.append(state)
        return state["metadata"], state["slot_mappings"]

    def fake_capture(manager, create_forward_fn, progress_bar_desc):
        del manager, progress_bar_desc
        desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 5, 5)
        create_forward_fn(desc, warmup=True)(CUDAGraphMode.NONE)
        create_forward_fn(desc, warmup=False)(CUDAGraphMode.NONE)

    monkeypatch.setattr(
        cudagraph_utils, "prepare_inputs_to_capture", fake_prepare_inputs_to_capture
    )
    monkeypatch.setattr(cudagraph_utils.CudaGraphManager, "capture", fake_capture)

    def forward_fn(*args):
        forward_calls.append(args)

    _manager().capture(
        forward_fn,
        SimpleNamespace(),
        target_input_buffers,
        SimpleNamespace(),
        target_attn_groups,
        SimpleNamespace(),
    )

    assert [state["metadata"]["generation"] for state in prepared_states] == [0, 1]
    assert forward_calls[0][2] is prepared_states[0]["metadata"]
    assert forward_calls[1][2] is prepared_states[1]["metadata"]
    assert forward_calls[0][2] is not forward_calls[1][2]
    assert forward_calls[0][3] is not forward_calls[1][3]


def test_speculator_capture_uses_target_buffers_for_piecewise_dp_shape(monkeypatch):
    target_input_buffers = object()
    target_attn_groups = [[object()]]
    prepare_args = []
    forward_calls = []

    def fake_prepare_inputs_to_capture(*args, **kwargs):
        prepare_args.append((args, kwargs))
        return None, {"pointer_shape": (args[0], args[1])}

    def fake_capture(manager, create_forward_fn, progress_bar_desc):
        del manager, progress_bar_desc
        desc = BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, 6, None)
        create_forward_fn(desc, warmup=True)(CUDAGraphMode.PIECEWISE)

    monkeypatch.setattr(
        cudagraph_utils, "prepare_inputs_to_capture", fake_prepare_inputs_to_capture
    )
    monkeypatch.setattr(cudagraph_utils.CudaGraphManager, "capture", fake_capture)

    def forward_fn(*args):
        forward_calls.append(args)

    _manager(dp_size=2).capture(
        forward_fn,
        SimpleNamespace(),
        target_input_buffers,
        SimpleNamespace(),
        target_attn_groups,
        SimpleNamespace(),
    )

    args, kwargs = prepare_args[0]
    assert args[0:2] == (4, 6)
    assert args[3] is target_input_buffers
    assert args[5] is target_attn_groups
    assert kwargs["skip_attn"] is True
    assert forward_calls[0][0:2] == (4, 6)
    assert forward_calls[0][3]["pointer_shape"] == (4, 6)
    torch.testing.assert_close(
        forward_calls[0][4], torch.tensor([6, 6], dtype=torch.int32)
    )


def test_draft_set_attn_retains_target_capture_inputs(monkeypatch):
    draft_attn_groups = [[object()]]
    target_input_buffers = object()
    target_attn_groups = [[object()]]
    draft = object.__new__(_DraftSpeculatorForTest)
    draft.vllm_config = object()
    draft.device = torch.device("cpu")
    draft.draft_attn_layer_names = {"draft.layer"}

    def fake_init_attn_backend(*args, **kwargs):
        assert kwargs["active_layer_names"] == {"draft.layer"}
        return draft_attn_groups, None, None

    monkeypatch.setattr(speculator_module, "init_attn_backend", fake_init_attn_backend)

    DraftModelSpeculator.set_attn(
        draft,
        SimpleNamespace(),
        SimpleNamespace(),
        SimpleNamespace(),
        target_input_buffers,
        target_attn_groups,
    )

    assert draft.attn_groups is draft_attn_groups
    assert draft.target_input_buffers is target_input_buffers
    assert draft.target_attn_groups is target_attn_groups
