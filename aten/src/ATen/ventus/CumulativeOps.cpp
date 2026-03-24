#include <ATen/Tensor.h>
#include <ATen/ops/cumsum.h>
#include <ATen/ops/empty.h>
#include <ATen/ventus/VentusRuntime.h>
#include <torch/library.h>

namespace at::native::ventus {
namespace {

Tensor cumsum_tensor(
    const Tensor& self,
    int64_t dim,
    std::optional<ScalarType> dtype) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus cumsum expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      at::ventus::runtime::canUseCumsumKernel(self, dim, dtype),
      "Ventus cumsum kernel requirements are not satisfied");
  auto result = at::empty(self.sizes(), self.options().dtype(dtype.value_or(self.scalar_type())));
  at::ventus::runtime::launchCumsum(self, dim, dtype, result);
  return result;
}

Tensor& cumsum_out_tensor(
    const Tensor& self,
    int64_t dim,
    std::optional<ScalarType> dtype,
    Tensor& out) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus cumsum.out expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      out.device().type() == kVentus,
      "Ventus cumsum.out expected out on Ventus but got ",
      out.device());
  TORCH_CHECK(
      at::ventus::runtime::canUseCumsumKernel(self, dim, dtype),
      "Ventus cumsum.out kernel requirements are not satisfied");
  if (!out.sizes().equals(self.sizes()) || !out.is_contiguous() ||
      out.scalar_type() != dtype.value_or(self.scalar_type()) ||
      out.storage_offset() != 0) {
    out = at::empty(self.sizes(), out.options().dtype(dtype.value_or(self.scalar_type())));
  }
  at::ventus::runtime::launchCumsum(self, dim, dtype, out);
  return out;
}

} // namespace

TORCH_LIBRARY_IMPL(aten, Ventus, m) {
  m.impl(TORCH_SELECTIVE_NAME("aten::cumsum"), TORCH_FN(cumsum_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::cumsum.out"), TORCH_FN(cumsum_out_tensor));
}

} // namespace at::native::ventus
