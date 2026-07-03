#include "../ops.h"

#include <torch/headeronly/core/ScalarType.h>

torch::stable::Tensor wonderful_two_pool_partition(
    torch::stable::Tensor const& generated_tokens,
    torch::stable::Tensor const& is_prefill, int64_t sprint_tokens) {
  STD_TORCH_CHECK(generated_tokens.device().is_cpu(),
                  "generated_tokens must be CPU");
  STD_TORCH_CHECK(is_prefill.device().is_cpu(), "is_prefill must be CPU");
  STD_TORCH_CHECK(generated_tokens.dim() == 1, "generated_tokens must be 1D");
  STD_TORCH_CHECK(is_prefill.dim() == 1, "is_prefill must be 1D");
  STD_TORCH_CHECK(generated_tokens.sizes()[0] == is_prefill.sizes()[0],
                  "input sizes must match");
  STD_TORCH_CHECK(
      generated_tokens.scalar_type() == torch::headeronly::ScalarType::Int,
      "generated_tokens must be int32");
  STD_TORCH_CHECK(is_prefill.scalar_type() == torch::headeronly::ScalarType::Bool,
                  "is_prefill must be bool");

  auto modes = torch::stable::empty_like(generated_tokens);
  auto n = generated_tokens.sizes()[0];
  auto const* generated = generated_tokens.const_data_ptr<int32_t>();
  auto const* prefill = is_prefill.const_data_ptr<bool>();
  auto* out = modes.mutable_data_ptr<int32_t>();

  for (int64_t i = 0; i < n; ++i) {
    if (prefill[i]) {
      out[i] = 0;
    } else if (generated[i] < sprint_tokens) {
      out[i] = 1;
    } else {
      out[i] = 2;
    }
  }
  return modes;
}
