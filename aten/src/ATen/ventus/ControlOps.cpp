#include <ATen/ExpandUtils.h>
#include <ATen/Tensor.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/ops/all.h>
#include <ATen/ops/any.h>
#include <ATen/ops/argmax.h>
#include <ATen/ops/bitwise_and.h>
#include <ATen/ops/bitwise_not.h>
#include <ATen/ops/bitwise_or.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_strided.h>
#include <ATen/ops/eq.h>
#include <ATen/ops/isin.h>
#include <ATen/ops/isneginf.h>
#include <ATen/ops/lt.h>
#include <ATen/ops/masked_fill.h>
#include <ATen/ops/max.h>
#include <ATen/ops/ne.h>
#include <ATen/ops/rsub.h>
#include <ATen/ops/sub.h>
#include <ATen/ops/where.h>
#include <ATen/ventus/VentusAlignmentHelper.h>
#include <ATen/ventus/VentusRuntime.h>
#include <torch/library.h>

#include <vector>

namespace at::native::ventus {
namespace {

void check_ventus_tensor(const Tensor& tensor, const char* op_name, const char* role) {
  TORCH_CHECK(
      tensor.device().type() == kVentus,
      "Ventus ",
      op_name,
      " expected ",
      role,
      " on Ventus but got ",
      tensor.device());
}

Tensor empty_scalar_output(const Tensor& reference, ScalarType dtype) {
  return at::empty({}, reference.options().dtype(dtype));
}

Tensor empty_bool_like(const Tensor& reference) {
  return at::empty_strided(
      reference.sizes(),
      reference.strides(),
      reference.options().dtype(kBool));
}

Tensor empty_long_like(const Tensor& reference) {
  return at::empty_strided(
      reference.sizes(),
      reference.strides(),
      reference.options().dtype(kLong));
}

Tensor make_ventus_float_scalar(const Tensor& reference, const Scalar& value) {
  auto result = at::empty({}, reference.options().dtype(kFloat));
  const float host_value = value.toFloat();
  at::ventus::runtime::copyH2D(
      at::ventus::runtime::bufferFromTensor(result),
      &host_value,
      sizeof(host_value));
  return result;
}

std::vector<int64_t> broadcast_bool_shape(const Tensor& self, const Tensor& other) {
  const int64_t ndim = std::max(self.dim(), other.dim());
  std::vector<int64_t> sizes;
  sizes.reserve(static_cast<size_t>(ndim));
  for (int64_t index = 0; index < ndim; ++index) {
    const int64_t self_dim = self.dim() - ndim + index;
    const int64_t other_dim = other.dim() - ndim + index;
    const int64_t self_size = self_dim >= 0 ? self.size(self_dim) : 1;
    const int64_t other_size = other_dim >= 0 ? other.size(other_dim) : 1;
    TORCH_CHECK(
        self_size == other_size || self_size == 1 || other_size == 1,
        "Ventus bool broadcast shape mismatch");
    sizes.push_back(std::max(self_size, other_size));
  }
  return sizes;
}

Tensor empty_bool_bitwise_result(const Tensor& self, const Tensor& other) {
  return at::empty(broadcast_bool_shape(self, other), self.options().dtype(kBool));
}

int64_t read_single_long_from_ventus(const Tensor& tensor) {
  TORCH_CHECK(
      tensor.device().type() == kVentus &&
          tensor.scalar_type() == kLong &&
          tensor.numel() == 1 &&
          tensor.is_contiguous() &&
          tensor.storage_offset() == 0,
      "Ventus expected a contiguous int64 scalar tensor on device");
  int64_t value = 0;
  at::ventus::runtime::copyD2H(
      &value,
      at::ventus::runtime::bufferFromTensor(tensor),
      sizeof(value));
  return value;
}

std::vector<int64_t> argmax_output_sizes(
    const Tensor& self,
    std::optional<int64_t> dim,
    bool keepdim) {
  if (!dim.has_value()) {
    return keepdim ? std::vector<int64_t>(self.dim(), 1) : std::vector<int64_t>{};
  }
  const int64_t wrapped_dim = maybe_wrap_dim(*dim, self.dim());
  std::vector<int64_t> sizes;
  sizes.reserve(static_cast<size_t>(self.dim()));
  for (int64_t index = 0; index < self.dim(); ++index) {
    if (index == wrapped_dim) {
      if (keepdim) {
        sizes.push_back(1);
      }
      continue;
    }
    sizes.push_back(self.size(index));
  }
  return sizes;
}

Tensor lt_scalar(const Tensor& self, const Scalar& other) {
  check_ventus_tensor(self, "lt.Scalar", "self");
  const auto s = ensure_contiguous_offset0(self);
  if (at::ventus::runtime::canUseLtScalarKernel(s, other)) {
    auto result = empty_bool_like(s);
    at::ventus::runtime::launchLtScalar(s, other, result);
    return result.reshape(self.sizes());
  }

  if ((s.scalar_type() == kHalf || s.scalar_type() == kBFloat16) &&
      at::ventus::runtime::canUseConvertKernel(s, kFloat)) {
    auto s_float = at::empty(s.sizes(), s.options().dtype(kFloat));
    at::ventus::runtime::launchConvert(s, s_float);
    TORCH_CHECK(
        at::ventus::runtime::canUseLtScalarKernel(s_float, other),
        "Ventus lt.Scalar kernel requirements are not satisfied");
    auto result = empty_bool_like(s_float);
    at::ventus::runtime::launchLtScalar(s_float, other, result);
    return result.reshape(self.sizes());
  }

  TORCH_CHECK(
      false,
      "Ventus lt.Scalar kernel requirements are not satisfied");
}

Tensor& lt_scalar_out(const Tensor& self, const Scalar& other, Tensor& out) {
  check_ventus_tensor(self, "lt.Scalar_out", "self");
  check_ventus_tensor(out, "lt.Scalar_out", "out");
  const auto s = ensure_contiguous_offset0(self);
  if (!out.sizes().equals(self.sizes()) || !out.is_contiguous() ||
      out.scalar_type() != kBool || out.storage_offset() != 0) {
    out = at::empty(self.sizes(), out.options().dtype(kBool));
  }
  if (at::ventus::runtime::canUseLtScalarKernel(s, other)) {
    auto tmp = empty_bool_like(s);
    at::ventus::runtime::launchLtScalar(s, other, tmp);
    out.copy_(tmp.reshape(self.sizes()));
    return out;
  }

  if ((s.scalar_type() == kHalf || s.scalar_type() == kBFloat16) &&
      at::ventus::runtime::canUseConvertKernel(s, kFloat)) {
    auto s_float = at::empty(s.sizes(), s.options().dtype(kFloat));
    at::ventus::runtime::launchConvert(s, s_float);
    TORCH_CHECK(
        at::ventus::runtime::canUseLtScalarKernel(s_float, other),
        "Ventus lt.Scalar_out kernel requirements are not satisfied");
    auto tmp = empty_bool_like(s_float);
    at::ventus::runtime::launchLtScalar(s_float, other, tmp);
    out.copy_(tmp.reshape(self.sizes()));
    return out;
  }

  TORCH_CHECK(
      false,
      "Ventus lt.Scalar_out kernel requirements are not satisfied");
}

Tensor rsub_scalar(const Tensor& self, const Scalar& other, const Scalar& alpha) {
  check_ventus_tensor(self, "rsub.Scalar", "self");
  const auto s = ensure_contiguous_offset0(self);
  TORCH_CHECK(
      at::ventus::runtime::canUseRsubScalarKernel(s, other, alpha),
      "Ventus rsub.Scalar kernel requirements are not satisfied");
  auto result = empty_long_like(s);
  at::ventus::runtime::launchRsubScalar(s, other, alpha, result);
  return result.reshape(self.sizes());
}

Tensor& rsub_scalar_out(const Tensor& self, const Scalar& other, const Scalar& alpha, Tensor& out) {
  check_ventus_tensor(self, "rsub.Scalar_out", "self");
  check_ventus_tensor(out, "rsub.Scalar_out", "out");
  const auto s = ensure_contiguous_offset0(self);
  if (!out.sizes().equals(self.sizes()) || !out.is_contiguous() ||
      out.scalar_type() != kLong || out.storage_offset() != 0) {
    out = at::empty(self.sizes(), out.options().dtype(kLong));
  }
  auto tmp = empty_long_like(s);
  TORCH_CHECK(
      at::ventus::runtime::canUseRsubScalarKernel(s, other, alpha),
      "Ventus rsub.Scalar_out kernel requirements are not satisfied");
  at::ventus::runtime::launchRsubScalar(s, other, alpha, tmp);
  out.copy_(tmp.reshape(self.sizes()));
  return out;
}

Tensor ne_tensor(const Tensor& self, const Tensor& other) {
  check_ventus_tensor(self, "ne.Tensor", "self");
  check_ventus_tensor(other, "ne.Tensor", "other");
  const auto s = ensure_contiguous_offset0(self);
  auto result = empty_bool_like(s);
  if (other.numel() == 1) {
    at::ventus::runtime::launchNeScalar(s, read_single_long_from_ventus(ensure_contiguous_offset0(other)), result);
    return result.reshape(self.sizes());
  }
  const auto o = ensure_contiguous_offset0(other);
  TORCH_CHECK(
      at::ventus::runtime::canUseNeTensorKernel(s, o),
      "Ventus ne.Tensor kernel requirements are not satisfied");
  at::ventus::runtime::launchNeTensor(s, o, result);
  return result.reshape(self.sizes());
}

Tensor& ne_tensor_out(const Tensor& self, const Tensor& other, Tensor& out) {
  check_ventus_tensor(self, "ne.Tensor_out", "self");
  check_ventus_tensor(other, "ne.Tensor_out", "other");
  check_ventus_tensor(out, "ne.Tensor_out", "out");
  if (!out.sizes().equals(self.sizes()) || !out.is_contiguous() ||
      out.scalar_type() != kBool || out.storage_offset() != 0) {
    out = at::empty(self.sizes(), out.options().dtype(kBool));
  }
  const auto s = ensure_contiguous_offset0(self);
  auto tmp = empty_bool_like(s);
  if (other.numel() == 1) {
    at::ventus::runtime::launchNeScalar(s, read_single_long_from_ventus(ensure_contiguous_offset0(other)), tmp);
    out.copy_(tmp.reshape(self.sizes()));
    return out;
  }
  const auto o = ensure_contiguous_offset0(other);
  TORCH_CHECK(
      at::ventus::runtime::canUseNeTensorKernel(s, o),
      "Ventus ne.Tensor_out kernel requirements are not satisfied");
  at::ventus::runtime::launchNeTensor(s, o, tmp);
  out.copy_(tmp.reshape(self.sizes()));
  return out;
}

Tensor bitwise_or_tensor(const Tensor& self, const Tensor& other) {
  check_ventus_tensor(self, "bitwise_or.Tensor", "self");
  check_ventus_tensor(other, "bitwise_or.Tensor", "other");
  const auto s = ensure_contiguous_offset0(self);
  const auto o = ensure_contiguous_offset0(other);
  TORCH_CHECK(
      at::ventus::runtime::canUseBitwiseOrBoolKernel(s, o),
      "Ventus bitwise_or.Tensor kernel requirements are not satisfied");
  auto result = empty_bool_like(s);
  at::ventus::runtime::launchBitwiseOrBool(s, o, result);
  return result.reshape(self.sizes());
}

Tensor& bitwise_or_tensor_out(const Tensor& self, const Tensor& other, Tensor& out) {
  check_ventus_tensor(self, "bitwise_or.Tensor_out", "self");
  check_ventus_tensor(other, "bitwise_or.Tensor_out", "other");
  check_ventus_tensor(out, "bitwise_or.Tensor_out", "out");
  if (!out.sizes().equals(self.sizes()) || !out.is_contiguous() ||
      out.scalar_type() != kBool || out.storage_offset() != 0) {
    out = at::empty(self.sizes(), out.options().dtype(kBool));
  }
  const auto s = ensure_contiguous_offset0(self);
  const auto o = ensure_contiguous_offset0(other);
  TORCH_CHECK(
      at::ventus::runtime::canUseBitwiseOrBoolKernel(s, o),
      "Ventus bitwise_or.Tensor_out kernel requirements are not satisfied");
  auto tmp = empty_bool_like(s);
  at::ventus::runtime::launchBitwiseOrBool(s, o, tmp);
  out.copy_(tmp.reshape(self.sizes()));
  return out;
}

Tensor bitwise_and_tensor(const Tensor& self, const Tensor& other) {
  check_ventus_tensor(self, "bitwise_and.Tensor", "self");
  check_ventus_tensor(other, "bitwise_and.Tensor", "other");
  const auto s = ensure_contiguous_offset0(self);
  const auto o = ensure_contiguous_offset0(other);
  if (at::ventus::runtime::canUseBitwiseAndBoolKernel(s, o)) {
    auto result = empty_bool_bitwise_result(s, o);
    at::ventus::runtime::launchBitwiseAndBool(s, o, result);
    return result;
  }
  if (at::ventus::runtime::canUseBitwiseAndI64BoolKernel(s, o)) {
    auto result = empty_long_like(s);
    at::ventus::runtime::launchBitwiseAndI64Bool(s, o, result);
    return result;
  }
  if (at::ventus::runtime::canUseBitwiseAndI64BoolKernel(o, s)) {
    auto result = empty_long_like(o);
    at::ventus::runtime::launchBitwiseAndI64Bool(o, s, result);
    return result;
  }
  TORCH_CHECK(false, "Ventus bitwise_and.Tensor kernel requirements are not satisfied");
}

Tensor& bitwise_and_tensor_out(const Tensor& self, const Tensor& other, Tensor& out) {
  check_ventus_tensor(self, "bitwise_and.Tensor_out", "self");
  check_ventus_tensor(other, "bitwise_and.Tensor_out", "other");
  check_ventus_tensor(out, "bitwise_and.Tensor_out", "out");
  auto result = bitwise_and_tensor(self, other);
  out.resize_(result.sizes());
  out.copy_(result);
  return out;
}

Tensor masked_fill_scalar(const Tensor& self, const Tensor& mask, const Scalar& value) {
  check_ventus_tensor(self, "masked_fill.Scalar", "self");
  check_ventus_tensor(mask, "masked_fill.Scalar", "mask");
  const auto s = ensure_contiguous_offset0(self);
  const auto m = ensure_contiguous_offset0(mask);
  TORCH_CHECK(
      at::ventus::runtime::canUseMaskedFillI64BoolScalarKernel(s, m, value),
      "Ventus masked_fill.Scalar kernel requirements are not satisfied");
  auto result = empty_long_like(s);
  at::ventus::runtime::launchMaskedFillI64BoolScalar(s, m, value, result);
  return result.reshape(self.sizes());
}

Tensor& masked_fill_scalar_out(const Tensor& self, const Tensor& mask, const Scalar& value, Tensor& out) {
  check_ventus_tensor(self, "masked_fill.Scalar_out", "self");
  check_ventus_tensor(mask, "masked_fill.Scalar_out", "mask");
  check_ventus_tensor(out, "masked_fill.Scalar_out", "out");
  if (!out.sizes().equals(self.sizes()) || !out.is_contiguous() ||
      out.scalar_type() != kLong || out.storage_offset() != 0) {
    out = at::empty(self.sizes(), out.options().dtype(kLong));
  }
  const auto s = ensure_contiguous_offset0(self);
  const auto m = ensure_contiguous_offset0(mask);
  TORCH_CHECK(
      at::ventus::runtime::canUseMaskedFillI64BoolScalarKernel(s, m, value),
      "Ventus masked_fill.Scalar_out kernel requirements are not satisfied");
  auto tmp = empty_long_like(s);
  at::ventus::runtime::launchMaskedFillI64BoolScalar(s, m, value, tmp);
  out.copy_(tmp.reshape(self.sizes()));
  return out;
}

Tensor any_default(const Tensor& self) {
  check_ventus_tensor(self, "any", "self");
  const auto s = ensure_contiguous_offset0(self);
  TORCH_CHECK(
      at::ventus::runtime::canUseAnyBoolKernel(s),
      "Ventus any kernel requirements are not satisfied");
  auto result = empty_scalar_output(s, kBool);
  at::ventus::runtime::launchAnyBool(s, result);
  return result;
}

Tensor& any_all_out(const Tensor& self, Tensor& out) {
  check_ventus_tensor(self, "any.all_out", "self");
  check_ventus_tensor(out, "any.all_out", "out");
  if (out.dim() != 0 || !out.is_contiguous() || out.scalar_type() != kBool ||
      out.storage_offset() != 0) {
    out = at::empty({}, out.options().dtype(kBool));
  }
  const auto s = ensure_contiguous_offset0(self);
  TORCH_CHECK(
      at::ventus::runtime::canUseAnyBoolKernel(s),
      "Ventus any.all_out kernel requirements are not satisfied");
  at::ventus::runtime::launchAnyBool(s, out);
  return out;
}

Tensor all_default(const Tensor& self) {
  check_ventus_tensor(self, "all", "self");
  const auto s = ensure_contiguous_offset0(self);
  TORCH_CHECK(
      at::ventus::runtime::canUseAnyBoolKernel(s),
      "Ventus all kernel requirements are not satisfied");
  auto negated = empty_bool_like(s);
  at::ventus::runtime::launchBitwiseNotBool(s, negated);
  auto any_result = empty_scalar_output(s, kBool);
  at::ventus::runtime::launchAnyBool(negated, any_result);
  auto result = empty_scalar_output(s, kBool);
  at::ventus::runtime::launchBitwiseNotBool(any_result, result);
  return result;
}

Tensor& all_all_out(const Tensor& self, Tensor& out) {
  check_ventus_tensor(self, "all.all_out", "self");
  check_ventus_tensor(out, "all.all_out", "out");
  if (out.dim() != 0 || !out.is_contiguous() || out.scalar_type() != kBool ||
      out.storage_offset() != 0) {
    out = at::empty({}, out.options().dtype(kBool));
  }
  out.copy_(all_default(self));
  return out;
}

Tensor max_unary(const Tensor& self) {
  check_ventus_tensor(self, "max", "self");
  const auto s = ensure_contiguous_offset0(self);
  TORCH_CHECK(
      at::ventus::runtime::canUseMaxI64Kernel(s),
      "Ventus max kernel requirements are not satisfied");
  auto result = empty_scalar_output(s, kLong);
  at::ventus::runtime::launchMaxI64(s, result);
  return result;
}

Tensor& max_unary_out(const Tensor& self, Tensor& out) {
  check_ventus_tensor(self, "max.unary_out", "self");
  check_ventus_tensor(out, "max.unary_out", "out");
  if (out.dim() != 0 || !out.is_contiguous() || out.scalar_type() != kLong ||
      out.storage_offset() != 0) {
    out = at::empty({}, out.options().dtype(kLong));
  }
  const auto s = ensure_contiguous_offset0(self);
  TORCH_CHECK(
      at::ventus::runtime::canUseMaxI64Kernel(s),
      "Ventus max.unary_out kernel requirements are not satisfied");
  at::ventus::runtime::launchMaxI64(s, out);
  return out;
}

Tensor argmax_default(const Tensor& self, std::optional<int64_t> dim, bool keepdim) {
  check_ventus_tensor(self, "argmax", "self");
  const auto s = ensure_contiguous_offset0(self);
  TORCH_CHECK(
      at::ventus::runtime::canUseArgmaxF32Kernel(s, dim, keepdim),
      "Ventus argmax kernel requirements are not satisfied");
  auto result = at::empty(argmax_output_sizes(s, dim, keepdim), s.options().dtype(kLong));
  at::ventus::runtime::launchArgmaxF32(s, dim, keepdim, result);
  return result;
}

Tensor& argmax_out(const Tensor& self, std::optional<int64_t> dim, bool keepdim, Tensor& out) {
  check_ventus_tensor(self, "argmax.out", "self");
  check_ventus_tensor(out, "argmax.out", "out");
  const auto s = ensure_contiguous_offset0(self);
  const auto expected_sizes = argmax_output_sizes(s, dim, keepdim);
  if (!out.sizes().equals(expected_sizes) || !out.is_contiguous() ||
      out.scalar_type() != kLong || out.storage_offset() != 0) {
    out = at::empty(expected_sizes, out.options().dtype(kLong));
  }
  TORCH_CHECK(
      at::ventus::runtime::canUseArgmaxF32Kernel(s, dim, keepdim),
      "Ventus argmax.out kernel requirements are not satisfied");
  at::ventus::runtime::launchArgmaxF32(s, dim, keepdim, out);
  return out;
}

Tensor isin_tensor_tensor(const Tensor& elements, const Tensor& test_elements, bool assume_unique, bool invert) {
  check_ventus_tensor(elements, "isin.Tensor_Tensor", "elements");
  check_ventus_tensor(test_elements, "isin.Tensor_Tensor", "test_elements");
  const auto e = ensure_contiguous_offset0(elements);
  // Flatten test_elements if multidimensional; the kernel only needs a 1-D lookup table.
  const auto t = ensure_contiguous_offset0(test_elements).flatten();
  TORCH_CHECK(
      at::ventus::runtime::canUseIsinI64Kernel(e, t, assume_unique, invert),
      "Ventus isin.Tensor_Tensor kernel requirements are not satisfied");
  auto result = at::empty(e.sizes(), e.options().dtype(kBool));
  at::ventus::runtime::launchIsinI64(e, t, assume_unique, invert, result);
  return result.reshape(elements.sizes());
}

Tensor& isin_tensor_tensor_out(
    const Tensor& elements,
    const Tensor& test_elements,
    bool assume_unique,
    bool invert,
    Tensor& out) {
  check_ventus_tensor(elements, "isin.Tensor_Tensor_out", "elements");
  check_ventus_tensor(test_elements, "isin.Tensor_Tensor_out", "test_elements");
  check_ventus_tensor(out, "isin.Tensor_Tensor_out", "out");
  if (!out.sizes().equals(elements.sizes()) || !out.is_contiguous() ||
      out.scalar_type() != kBool || out.storage_offset() != 0) {
    out = at::empty(elements.sizes(), out.options().dtype(kBool));
  }
  const auto e = ensure_contiguous_offset0(elements);
  const auto t = ensure_contiguous_offset0(test_elements).flatten();
  TORCH_CHECK(
      at::ventus::runtime::canUseIsinI64Kernel(e, t, assume_unique, invert),
      "Ventus isin.Tensor_Tensor_out kernel requirements are not satisfied");
  auto tmp = at::empty(e.sizes(), e.options().dtype(kBool));
  at::ventus::runtime::launchIsinI64(e, t, assume_unique, invert, tmp);
  out.copy_(tmp.reshape(elements.sizes()));
  return out;
}

Tensor& isneginf_out(const Tensor& self, Tensor& out) {
  check_ventus_tensor(self, "isneginf.out", "self");
  check_ventus_tensor(out, "isneginf.out", "out");
  const auto s = ensure_contiguous_offset0(self);
  TORCH_CHECK(
      at::ventus::runtime::canUseIsNegInfKernel(s),
      "Ventus isneginf kernel requirements are not satisfied");
  if (!out.sizes().equals(s.sizes()) || !out.is_contiguous() ||
      out.scalar_type() != kBool || out.storage_offset() != 0) {
    out = at::empty(s.sizes(), s.options().dtype(kBool));
  }
  at::ventus::runtime::launchIsNegInf(s, out);
  return out;
}

Tensor& all_dim_out(const Tensor& self, int64_t dim, bool keepdim, Tensor& out) {
  check_ventus_tensor(self, "all.out", "self");
  check_ventus_tensor(out, "all.out", "out");
  const auto s = ensure_contiguous_offset0(self);
  TORCH_CHECK(
      at::ventus::runtime::canUseAllDimKernel(s, dim, keepdim),
      "Ventus all.out kernel requirements are not satisfied");
  const int64_t normalized_dim = at::maybe_wrap_dim(dim, s.dim());
  std::vector<int64_t> out_sizes;
  for (int64_t d = 0; d < s.dim(); ++d) {
    if (d == normalized_dim) {
      if (keepdim) out_sizes.push_back(1);
    } else {
      out_sizes.push_back(s.size(d));
    }
  }
  if (!out.sizes().equals(out_sizes) || !out.is_contiguous() ||
      out.scalar_type() != kBool || out.storage_offset() != 0) {
    out = at::empty(out_sizes, s.options().dtype(kBool));
  }
  at::ventus::runtime::launchAllDim(s, normalized_dim, keepdim, out);
  return out;
}

Tensor where_self(const Tensor& condition, const Tensor& self, const Tensor& other) {
  check_ventus_tensor(condition, "where.self", "condition");
  check_ventus_tensor(self, "where.self", "self");
  check_ventus_tensor(other, "where.self", "other");
  auto target = at::infer_size(condition.sizes(), at::infer_size(self.sizes(), other.sizes()));
  const auto cond = ensure_contiguous_offset0(
      condition.sizes().equals(target) ? condition : condition.expand(target).contiguous());
  const auto s = ensure_contiguous_offset0(
      self.sizes().equals(target) ? self : self.expand(target).contiguous());
  const auto o = ensure_contiguous_offset0(
      other.sizes().equals(target) ? other : other.expand(target).contiguous());
  TORCH_CHECK(
      at::ventus::runtime::canUseWhereKernel(cond, s, o),
      "Ventus where kernel requirements are not satisfied");
  auto result = at::empty(target, s.options());
  at::ventus::runtime::launchWhere(cond, s, o, result);
  return result;
}

Tensor& where_self_out(const Tensor& condition, const Tensor& self, const Tensor& other, Tensor& out) {
  check_ventus_tensor(condition, "where.self_out", "condition");
  check_ventus_tensor(self, "where.self_out", "self");
  check_ventus_tensor(other, "where.self_out", "other");
  check_ventus_tensor(out, "where.self_out", "out");
  auto target = at::infer_size(condition.sizes(), at::infer_size(self.sizes(), other.sizes()));
  const auto cond = ensure_contiguous_offset0(
      condition.sizes().equals(target) ? condition : condition.expand(target).contiguous());
  const auto s = ensure_contiguous_offset0(
      self.sizes().equals(target) ? self : self.expand(target).contiguous());
  const auto o = ensure_contiguous_offset0(
      other.sizes().equals(target) ? other : other.expand(target).contiguous());
  TORCH_CHECK(
      at::ventus::runtime::canUseWhereKernel(cond, s, o),
      "Ventus where kernel requirements are not satisfied");
  if (!out.sizes().equals(target) || !out.is_contiguous() ||
      out.scalar_type() != kFloat || out.storage_offset() != 0) {
    out = at::empty(target, s.options());
  }
  at::ventus::runtime::launchWhere(cond, s, o, out);
  return out;
}

Tensor where_scalar_self(const Tensor& condition, const Scalar& self, const Tensor& other) {
  check_ventus_tensor(condition, "where.ScalarSelf", "condition");
  check_ventus_tensor(other, "where.ScalarSelf", "other");
  return where_self(condition, make_ventus_float_scalar(other, self), other);
}

Tensor where_scalar_other(const Tensor& condition, const Tensor& self, const Scalar& other) {
  check_ventus_tensor(condition, "where.ScalarOther", "condition");
  check_ventus_tensor(self, "where.ScalarOther", "self");
  return where_self(condition, self, make_ventus_float_scalar(self, other));
}

Tensor where_scalar(const Tensor& condition, const Scalar& self, const Scalar& other) {
  check_ventus_tensor(condition, "where.Scalar", "condition");
  auto self_tensor = make_ventus_float_scalar(condition, self);
  auto other_tensor = make_ventus_float_scalar(condition, other);
  return where_self(condition, self_tensor, other_tensor);
}

Tensor eq_scalar(const Tensor& self, const Scalar& other) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus eq.Scalar expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      at::ventus::runtime::canUseEqScalarKernel(self, other),
      "Ventus eq.Scalar kernel requirements are not satisfied");
  auto result = at::empty_strided(
      self.sizes(),
      self.strides(),
      self.options().dtype(kBool));
  at::ventus::runtime::launchEqScalar(self, other, result);
  return result;
}

Tensor& eq_scalar_out(const Tensor& self, const Scalar& other, Tensor& out) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus eq.Scalar_out expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      out.device().type() == kVentus,
      "Ventus eq.Scalar_out expected out on Ventus but got ",
      out.device());
  if (!out.sizes().equals(self.sizes()) || !out.is_contiguous() ||
      out.scalar_type() != kBool || out.storage_offset() != 0) {
    out = at::empty(self.sizes(), out.options().dtype(kBool));
  }
  TORCH_CHECK(
      at::ventus::runtime::canUseEqScalarKernel(self, other),
      "Ventus eq.Scalar_out kernel requirements are not satisfied");
  at::ventus::runtime::launchEqScalar(self, other, out);
  return out;
}

Tensor ne_scalar(const Tensor& self, const Scalar& other) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus ne.Scalar expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      at::ventus::runtime::canUseNeScalarKernel(self, other),
      "Ventus ne.Scalar kernel requirements are not satisfied");
  auto result = at::empty_strided(
      self.sizes(),
      self.strides(),
      self.options().dtype(kBool));
  at::ventus::runtime::launchNeScalar(self, other, result);
  return result;
}

Tensor& ne_scalar_out(const Tensor& self, const Scalar& other, Tensor& out) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus ne.Scalar_out expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      out.device().type() == kVentus,
      "Ventus ne.Scalar_out expected out on Ventus but got ",
      out.device());
  if (!out.sizes().equals(self.sizes()) || !out.is_contiguous() ||
      out.scalar_type() != kBool || out.storage_offset() != 0) {
    out = at::empty(self.sizes(), out.options().dtype(kBool));
  }
  TORCH_CHECK(
      at::ventus::runtime::canUseNeScalarKernel(self, other),
      "Ventus ne.Scalar_out kernel requirements are not satisfied");
  at::ventus::runtime::launchNeScalar(self, other, out);
  return out;
}

Tensor bitwise_not_tensor(const Tensor& self) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus bitwise_not expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      at::ventus::runtime::canUseBitwiseNotBoolKernel(self),
      "Ventus bitwise_not(bool) kernel requirements are not satisfied");
  auto result = at::empty_strided(
      self.sizes(),
      self.strides(),
      self.options().dtype(kBool));
  at::ventus::runtime::launchBitwiseNotBool(self, result);
  return result;
}

Tensor& bitwise_not_out_tensor(const Tensor& self, Tensor& out) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus bitwise_not.out expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      out.device().type() == kVentus,
      "Ventus bitwise_not.out expected out on Ventus but got ",
      out.device());
  if (!out.sizes().equals(self.sizes()) || !out.is_contiguous() ||
      out.scalar_type() != kBool || out.storage_offset() != 0) {
    out = at::empty(self.sizes(), out.options().dtype(kBool));
  }
  TORCH_CHECK(
      at::ventus::runtime::canUseBitwiseNotBoolKernel(self),
      "Ventus bitwise_not.out(bool) kernel requirements are not satisfied");
  at::ventus::runtime::launchBitwiseNotBool(self, out);
  return out;
}

// ---------------------------------------------------------------------------
// Comparison tensor ops via decomposition (no new device kernels needed).
// For integers: a <= b ≡ (a - b) < 1, a >= b ≡ (b - a) < 1, etc.
// ---------------------------------------------------------------------------

Tensor le_tensor(const Tensor& self, const Tensor& other) {
  check_ventus_tensor(self, "le.Tensor", "self");
  check_ventus_tensor(other, "le.Tensor", "other");
  return at::lt(at::sub(self, other), Scalar(1));
}

Tensor& le_tensor_out(const Tensor& self, const Tensor& other, Tensor& out) {
  auto result = le_tensor(self, other);
  out.resize_(result.sizes());
  out.copy_(result);
  return out;
}

Tensor le_scalar(const Tensor& self, const Scalar& other) {
  check_ventus_tensor(self, "le.Scalar", "self");
  return at::lt(self, Scalar(other.toLong() + 1));
}

Tensor& le_scalar_out(const Tensor& self, const Scalar& other, Tensor& out) {
  auto result = le_scalar(self, other);
  out.resize_(result.sizes());
  out.copy_(result);
  return out;
}

Tensor ge_tensor(const Tensor& self, const Tensor& other) {
  check_ventus_tensor(self, "ge.Tensor", "self");
  check_ventus_tensor(other, "ge.Tensor", "other");
  return at::lt(at::sub(other, self), Scalar(1));
}

Tensor& ge_tensor_out(const Tensor& self, const Tensor& other, Tensor& out) {
  auto result = ge_tensor(self, other);
  out.resize_(result.sizes());
  out.copy_(result);
  return out;
}

Tensor ge_scalar(const Tensor& self, const Scalar& other) {
  check_ventus_tensor(self, "ge.Scalar", "self");
  return at::bitwise_not(at::lt(self, other));
}

Tensor& ge_scalar_out(const Tensor& self, const Scalar& other, Tensor& out) {
  auto result = ge_scalar(self, other);
  out.resize_(result.sizes());
  out.copy_(result);
  return out;
}

Tensor gt_tensor(const Tensor& self, const Tensor& other) {
  check_ventus_tensor(self, "gt.Tensor", "self");
  check_ventus_tensor(other, "gt.Tensor", "other");
  return at::bitwise_not(at::lt(at::sub(self, other), Scalar(1)));
}

Tensor& gt_tensor_out(const Tensor& self, const Tensor& other, Tensor& out) {
  auto result = gt_tensor(self, other);
  out.resize_(result.sizes());
  out.copy_(result);
  return out;
}

Tensor gt_scalar(const Tensor& self, const Scalar& other) {
  check_ventus_tensor(self, "gt.Scalar", "self");
  return at::bitwise_not(at::lt(self, Scalar(other.toLong() + 1)));
}

Tensor& gt_scalar_out(const Tensor& self, const Scalar& other, Tensor& out) {
  auto result = gt_scalar(self, other);
  out.resize_(result.sizes());
  out.copy_(result);
  return out;
}

Tensor lt_tensor(const Tensor& self, const Tensor& other) {
  check_ventus_tensor(self, "lt.Tensor", "self");
  check_ventus_tensor(other, "lt.Tensor", "other");
  return at::bitwise_not(at::lt(at::sub(other, self), Scalar(1)));
}

Tensor& lt_tensor_out(const Tensor& self, const Tensor& other, Tensor& out) {
  auto result = lt_tensor(self, other);
  out.resize_(result.sizes());
  out.copy_(result);
  return out;
}

Tensor eq_tensor(const Tensor& self, const Tensor& other) {
  check_ventus_tensor(self, "eq.Tensor", "self");
  check_ventus_tensor(other, "eq.Tensor", "other");
  return at::bitwise_not(at::ne(self, other));
}

Tensor& eq_tensor_out(const Tensor& self, const Tensor& other, Tensor& out) {
  auto result = eq_tensor(self, other);
  out.resize_(result.sizes());
  out.copy_(result);
  return out;
}

} // namespace

TORCH_LIBRARY_IMPL(aten, Ventus, m) {
  m.impl(TORCH_SELECTIVE_NAME("aten::eq.Scalar"), TORCH_FN(eq_scalar));
  m.impl(TORCH_SELECTIVE_NAME("aten::eq.Scalar_out"), TORCH_FN(eq_scalar_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::ne.Scalar"), TORCH_FN(ne_scalar));
  m.impl(TORCH_SELECTIVE_NAME("aten::ne.Scalar_out"), TORCH_FN(ne_scalar_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::bitwise_not"), TORCH_FN(bitwise_not_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::bitwise_not.out"), TORCH_FN(bitwise_not_out_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::lt.Scalar"), TORCH_FN(lt_scalar));
  m.impl(TORCH_SELECTIVE_NAME("aten::lt.Scalar_out"), TORCH_FN(lt_scalar_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::rsub.Scalar"), TORCH_FN(rsub_scalar));
  m.impl(TORCH_SELECTIVE_NAME("aten::rsub.Scalar_out"), TORCH_FN(rsub_scalar_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::ne.Tensor"), TORCH_FN(ne_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::ne.Tensor_out"), TORCH_FN(ne_tensor_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::bitwise_or.Tensor"), TORCH_FN(bitwise_or_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::bitwise_or.Tensor_out"), TORCH_FN(bitwise_or_tensor_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::bitwise_and.Tensor"), TORCH_FN(bitwise_and_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::bitwise_and.Tensor_out"), TORCH_FN(bitwise_and_tensor_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::masked_fill.Scalar"), TORCH_FN(masked_fill_scalar));
  m.impl(TORCH_SELECTIVE_NAME("aten::masked_fill.Scalar_out"), TORCH_FN(masked_fill_scalar_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::all"), TORCH_FN(all_default));
  m.impl(TORCH_SELECTIVE_NAME("aten::all.all_out"), TORCH_FN(all_all_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::any"), TORCH_FN(any_default));
  m.impl(TORCH_SELECTIVE_NAME("aten::any.all_out"), TORCH_FN(any_all_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::max"), TORCH_FN(max_unary));
  m.impl(TORCH_SELECTIVE_NAME("aten::max.unary_out"), TORCH_FN(max_unary_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::argmax"), TORCH_FN(argmax_default));
  m.impl(TORCH_SELECTIVE_NAME("aten::argmax.out"), TORCH_FN(argmax_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::isin.Tensor_Tensor"), TORCH_FN(isin_tensor_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::isin.Tensor_Tensor_out"), TORCH_FN(isin_tensor_tensor_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::isneginf.out"), TORCH_FN(isneginf_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::all.out"), TORCH_FN(all_dim_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::where.self"), TORCH_FN(where_self));
  m.impl(TORCH_SELECTIVE_NAME("aten::where.self_out"), TORCH_FN(where_self_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::where.ScalarSelf"), TORCH_FN(where_scalar_self));
  m.impl(TORCH_SELECTIVE_NAME("aten::where.ScalarOther"), TORCH_FN(where_scalar_other));
  m.impl(TORCH_SELECTIVE_NAME("aten::where.Scalar"), TORCH_FN(where_scalar));
  m.impl(TORCH_SELECTIVE_NAME("aten::le.Tensor"), TORCH_FN(le_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::le.Tensor_out"), TORCH_FN(le_tensor_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::le.Scalar"), TORCH_FN(le_scalar));
  m.impl(TORCH_SELECTIVE_NAME("aten::le.Scalar_out"), TORCH_FN(le_scalar_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::ge.Tensor"), TORCH_FN(ge_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::ge.Tensor_out"), TORCH_FN(ge_tensor_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::ge.Scalar"), TORCH_FN(ge_scalar));
  m.impl(TORCH_SELECTIVE_NAME("aten::ge.Scalar_out"), TORCH_FN(ge_scalar_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::gt.Tensor"), TORCH_FN(gt_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::gt.Tensor_out"), TORCH_FN(gt_tensor_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::gt.Scalar"), TORCH_FN(gt_scalar));
  m.impl(TORCH_SELECTIVE_NAME("aten::gt.Scalar_out"), TORCH_FN(gt_scalar_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::lt.Tensor"), TORCH_FN(lt_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::lt.Tensor_out"), TORCH_FN(lt_tensor_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::eq.Tensor"), TORCH_FN(eq_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::eq.Tensor_out"), TORCH_FN(eq_tensor_out));
}

} // namespace at::native::ventus
