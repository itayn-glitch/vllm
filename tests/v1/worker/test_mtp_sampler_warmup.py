from types import SimpleNamespace

from vllm.v1.worker.gpu.warmup import (
    _wonderful_mtp_warmup_params,
    run_mtp_decode_warmup,
)


def _model_runner():
    kv_cache_spec = SimpleNamespace(block_size=16)
    return SimpleNamespace(
        is_pooling_model=False,
        num_speculative_steps=4,
        decode_query_len=5,
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(kv_cache_spec=kv_cache_spec)],
            num_blocks=128,
        ),
    )


def test_production_sampler_warmup_params_are_exact():
    specs = _wonderful_mtp_warmup_params(decode_query_len=5)
    label, req_id_prefix, params = specs[1]

    assert label == "production sampler"
    assert req_id_prefix == "_wonderful_production_sampler"
    assert params.max_tokens == 7
    assert params.temperature == 1.0
    assert params.seed == 0
    assert params.top_k == 64
    assert params.top_p == 0.95
    assert params.min_p == 0.0
    assert params.presence_penalty == 0.0
    assert params.frequency_penalty == 0.0
    assert params.repetition_penalty == 1.0


def test_production_sampler_warmup_covers_k4_verify_and_q1():
    model_runner = _model_runner()
    _, req_id_prefix, params = _wonderful_mtp_warmup_params(decode_query_len=5)[1]
    outputs = []
    sampled = []

    assert run_mtp_decode_warmup(
        model_runner,
        outputs.append,
        sampled.append,
        [1],
        params,
        req_id_prefix,
        "production sampler",
    )

    prefill, verify, q1, cleanup = outputs
    req_id = "_wonderful_production_sampler_1_0_"
    assert prefill.scheduled_new_reqs[0].sampling_params == params
    assert verify.num_scheduled_tokens == {req_id: 5}
    assert verify.scheduled_spec_decode_tokens == {req_id: [0, 0, 0, 0]}
    assert q1.num_scheduled_tokens == {req_id: 1}
    assert cleanup.finished_req_ids == {req_id}
    assert sampled == [None, None, None]
