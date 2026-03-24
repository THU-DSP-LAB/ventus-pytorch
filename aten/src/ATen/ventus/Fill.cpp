#include <ATen/Tensor.h>
#include <ATen/ops/empty_strided.h>
#include <torch/library.h>

namespace at::native::ventus {
namespace {

void check_ventus_tensor(const Tensor& self, const char* op_name) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      op_name,
      " expected a Ventus tensor but got ",
      self.device());
}

Tensor& fill_scalar(Tensor& self, const Scalar& value) {
  check_ventus_tensor(self, "Ventus fill_");
  auto cpu_stage = at::empty_strided(
      self.sizes(),
      self.strides(),
      self.options().device(kCPU));
  cpu_stage.fill_(value);
  self.copy_(cpu_stage);
  return self;
}

Tensor& fill_tensor(Tensor& self, const Tensor& value) {
  TORCH_CHECK(
      value.dim() == 0,
      "fill_ only supports 0-dimension value tensor but got tensor with ",
      value.dim(),
      " dimensions.");
  return fill_scalar(self, value.item());
}

Tensor& zero(Tensor& self) {
  return fill_scalar(self, 0);
}

} // namespace

TORCH_LIBRARY_IMPL(aten, Ventus, m) {
  m.impl(TORCH_SELECTIVE_NAME("aten::fill_.Scalar"), TORCH_FN(fill_scalar));
  m.impl(TORCH_SELECTIVE_NAME("aten::fill_.Tensor"), TORCH_FN(fill_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::zero_"), TORCH_FN(zero));
}

} // namespace at::native::ventus
