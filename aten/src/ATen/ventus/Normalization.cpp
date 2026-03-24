#include <ATen/Operators.h>
#include <ATen/Tensor.h>
#include <ATen/native/CPUFallback.h>
#include <ATen/ops/_softmax.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/native_layer_norm.h>
#include <ATen/ventus/VentusAlignmentHelper.h>
#include <ATen/ventus/VentusRuntime.h>
#include <torch/library.h>

namespace at::native::ventus {
namespace {

Tensor& softmax_out(const Tensor& self, int64_t dim, bool half_to_float, Tensor& out) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus _softmax.out expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      out.device().type() == kVentus,
      "Ventus _softmax.out expected out on Ventus but got ",
      out.device());
  const auto s = ensure_contiguous_offset0(self);
  TORCH_CHECK(
      at::ventus::runtime::canUseSoftmaxKernel(s, dim, half_to_float),
      "Ventus _softmax.out kernel requirements are not satisfied (only last-dim float/float16/bfloat16 softmax is supported)");
  if (!out.sizes().equals(s.sizes()) || !out.is_contiguous() ||
      out.scalar_type() != s.scalar_type() || out.storage_offset() != 0) {
    out = at::empty(s.sizes(), s.options());
  }
  at::ventus::runtime::launchSoftmax(s, dim, half_to_float, out);
  return out;
}

void ventus_cpu_fallback(
    const c10::OperatorHandle& op,
    torch::jit::Stack* stack) {
  at::native::cpu_fallback(op, stack);
}

std::tuple<Tensor, Tensor, Tensor> native_batch_norm_tensor(
    const Tensor& input,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& running_mean,
    const std::optional<Tensor>& running_var,
    bool training,
    double momentum,
    double eps) {
  TORCH_CHECK(
      input.device().type() == kVentus,
      "Ventus native_batch_norm expected input on Ventus but got ",
      input.device());
  auto result = at::native::
      call_fallback_fn<&ventus_cpu_fallback, ATEN_OP(native_batch_norm)>::call(
          input,
          weight,
          bias,
          running_mean,
          running_var,
          training,
          momentum,
          eps);
  return result;
}

std::tuple<Tensor, Tensor, Tensor> native_layer_norm_tensor(
    const Tensor& input,
    c10::IntArrayRef normalized_shape,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    double eps) {
  TORCH_CHECK(
      input.device().type() == kVentus,
      "Ventus native_layer_norm expected input on Ventus but got ",
      input.device());
  const auto inp = ensure_contiguous_offset0(input);
  if (at::ventus::runtime::canUseLayerNormKernel(
          inp, normalized_shape, weight, bias)) {
    int64_t norm_size = 1;
    for (auto s : normalized_shape) norm_size *= s;
    int64_t num_rows = inp.numel() / norm_size;
    auto output = at::empty(inp.sizes(), inp.options());
    auto mean_out = at::empty({num_rows}, inp.options().dtype(kFloat));
    auto rstd_out = at::empty({num_rows}, inp.options().dtype(kFloat));
    at::ventus::runtime::launchLayerNorm(
        inp, normalized_shape, weight, bias, eps, output, mean_out, rstd_out);
    return std::make_tuple(output, mean_out, rstd_out);
  }
  return at::native::
      call_fallback_fn<&ventus_cpu_fallback, ATEN_OP(native_layer_norm)>::call(
          input, normalized_shape, weight, bias, eps);
}

} // namespace

TORCH_LIBRARY_IMPL(aten, Ventus, m) {
  m.impl(
      TORCH_SELECTIVE_NAME("aten::_softmax.out"),
      TORCH_FN(softmax_out));
  m.impl(
      TORCH_SELECTIVE_NAME("aten::native_batch_norm"),
      TORCH_FN(native_batch_norm_tensor));
  m.impl(
      TORCH_SELECTIVE_NAME("aten::native_layer_norm"),
      TORCH_FN(native_layer_norm_tensor));
}

} // namespace at::native::ventus
