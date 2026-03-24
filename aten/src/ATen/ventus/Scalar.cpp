#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/Dispatch_v2.h>
#include <ATen/Tensor.h>
#include <ATen/ops/empty_strided.h>
#include <ATen/ventus/VentusRuntime.h>
#include <torch/library.h>

namespace at::native::ventus {
namespace {

#define AT_SD_BASE_TYPES AT_EXPAND(AT_ALL_TYPES), AT_EXPAND(AT_COMPLEX_TYPES), kComplexHalf, kHalf, kBool, kBFloat16, AT_EXPAND(AT_BAREBONES_UNSIGNED_TYPES)
#if !defined(C10_MOBILE)
#define AT_SD_TYPES AT_EXPAND(AT_SD_BASE_TYPES), AT_EXPAND(AT_FLOAT8_TYPES)
#else
#define AT_SD_TYPES AT_EXPAND(AT_SD_BASE_TYPES)
#endif

Scalar _local_scalar_dense(const Tensor& self) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus _local_scalar_dense expected a Ventus tensor");
  TORCH_CHECK(
      self.numel() > 0,
      "_local_scalar_dense: Empty tensor not supported");

  auto cpu_stage = at::empty_strided(
      self.sizes(),
      self.strides(),
      self.options().device(kCPU));
  at::ventus::runtime::copyD2H(
      cpu_stage.storage().mutable_data(),
      at::ventus::runtime::bufferFromTensor(self),
      cpu_stage.storage().nbytes());

  if (cpu_stage.scalar_type() == kBool) {
    return Scalar(
        static_cast<bool>(*reinterpret_cast<const uint8_t*>(cpu_stage.const_data_ptr<bool>())));
  }
  Scalar result;
  AT_DISPATCH_V2(
      cpu_stage.scalar_type(),
      "_local_scalar_dense_ventus",
      AT_WRAP([&] {
        scalar_t value = *cpu_stage.const_data_ptr<scalar_t>();
        result = Scalar(value);
      }),
      AT_EXPAND(AT_SD_TYPES));
  return result;
}

#undef AT_SD_TYPES
#undef AT_SD_BASE_TYPES

} // namespace

TORCH_LIBRARY_IMPL(aten, Ventus, m) {
  m.impl(
      TORCH_SELECTIVE_NAME("aten::_local_scalar_dense"),
      TORCH_FN(_local_scalar_dense));
}

} // namespace at::native::ventus
