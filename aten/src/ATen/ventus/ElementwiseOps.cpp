#include <ATen/ExpandUtils.h>
#include <ATen/Tensor.h>
#include <ATen/ops/add.h>
#include <ATen/ops/mul.h>
#include <ATen/ops/sub.h>
#include <ATen/ops/div.h>
#include <ATen/ops/pow.h>
#include <ATen/ops/relu.h>
#include <ATen/ops/tanh.h>
#include <ATen/ops/neg.h>
#include <ATen/ops/mean.h>
#include <ATen/ops/sum.h>
#include <ATen/ops/addcmul.h>
#include <ATen/ops/bitwise_and.h>
#include <ATen/ops/bitwise_not.h>
#include <ATen/ops/masked_fill.h>
#include <ATen/ops/gelu.h>
#include <ATen/ops/silu.h>
#include <ATen/ops/rsqrt.h>
#include <ATen/ops/empty_strided.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/full.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/ventus/VentusAlignmentHelper.h>
#include <ATen/ventus/VentusRuntime.h>
#include <ATen/ventus/ventus_runtime_internal.h>
#include <torch/library.h>
#include <optional>
#include <set>
#include <string_view>

namespace at::native::ventus {
namespace {

// Broadcast two tensors to the same shape, returning contiguous offset-0 views.
std::pair<Tensor, Tensor> broadcast_contiguous(const Tensor& a, const Tensor& b) {
  if (a.sizes().equals(b.sizes())) {
    return {ensure_contiguous_offset0(a), ensure_contiguous_offset0(b)};
  }
  auto out_shape = at::infer_size(a.sizes(), b.sizes());
  auto ea = a.expand(out_shape).contiguous();
  auto eb = b.expand(out_shape).contiguous();
  return {ensure_contiguous_offset0(ea), ensure_contiguous_offset0(eb)};
}

Scalar scaled_scalar_for_tensor(
    const Tensor& self,
    const Scalar& other,
    const Scalar& alpha,
    const char* op_name) {
  const auto dtype = self.scalar_type();
  if (dtype == kFloat || dtype == kHalf || dtype == kBFloat16) {
    return Scalar(other.toDouble() * alpha.toDouble());
  }
  if (dtype == kLong) {
    TORCH_CHECK(
        alpha.toLong() == 1,
        op_name,
        " only supports alpha == 1 for int64 tensors");
    return Scalar(other.toLong());
  }
  TORCH_CHECK(
      false,
      op_name,
      " does not support scalar promotion for dtype ",
      dtype);
}

Tensor ventus_scalar_tensor_like(
    const Tensor& self,
    const Scalar& other,
    const Scalar& alpha,
    const char* op_name) {
  return at::full(
      {},
      scaled_scalar_for_tensor(self, other, alpha, op_name),
      self.options().dtype(self.scalar_type()));
}

Tensor normalize_scalar_tensor_operand(
    const Tensor& self,
    const Tensor& other,
    const Scalar& alpha,
    const char* op_name) {
  if (other.numel() == 1 &&
      (other.device().type() == kCPU || other.scalar_type() != self.scalar_type())) {
    return ventus_scalar_tensor_like(self, other.item(), alpha, op_name);
  }
  return other;
}

Tensor add_tensor(const Tensor& self, const Tensor& other, const Scalar& alpha) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus add.Tensor expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      other.device().type() == kVentus || other.device().type() == kCPU,
      "Ventus add.Tensor expected other on Ventus or CPU but got ",
      other.device());
  auto normalized_other =
      normalize_scalar_tensor_operand(self, other, alpha, "Ventus add.Tensor");
  auto other_v =
      normalized_other.device().type() == kCPU ? normalized_other.to(kVentus)
                                               : normalized_other;

  // Promote Double → Float (e.g. Python float 1.0 + float32 tensor)
  if (self.scalar_type() == kDouble && other_v.scalar_type() == kFloat) {
    return add_tensor(self.to(kFloat), other_v, alpha);
  }
  if (self.scalar_type() == kFloat && other_v.scalar_type() == kDouble) {
    return add_tensor(self, other_v.to(kFloat), alpha);
  }

  // int64 path (handles broadcasting, e.g. tensor + scalar)
  if (self.scalar_type() == kLong && other_v.scalar_type() == kLong) {
    TORCH_CHECK(alpha.toLong() == 1, "Ventus add.Tensor(int64) with alpha != 1 is not supported");
    auto [s, o] = broadcast_contiguous(self, other_v);
    TORCH_CHECK(
        at::ventus::runtime::canUseAddI64Kernel(s, o),
        "Ventus add.Tensor(int64) kernel requirements are not satisfied");
    auto result = at::empty(s.sizes(), s.options());
    at::ventus::runtime::launchAddI64(s, o, result);
    return result;
  }

  // float32 fast path
  if (at::ventus::runtime::canUseAddKernel(self, other_v, alpha)) {
    auto result = at::empty_strided(self.sizes(), self.strides(), self.options());
    at::ventus::runtime::launchAdd(self, other_v, result, alpha);
    return result;
  }

  // FP16/BF16 native path
  auto add_orig_dtype = self.scalar_type();
  if ((add_orig_dtype == kHalf || add_orig_dtype == kBFloat16) &&
      other_v.scalar_type() == add_orig_dtype) {
    TORCH_CHECK(alpha.to<float>() == 1.0f,
        "Ventus add.Tensor with alpha != 1 is not yet supported for FP16/BF16");
    auto [self_bc, other_bc] = broadcast_contiguous(self, other_v);
    if (at::ventus::runtime::canUseAddKernel(self_bc, other_bc, alpha)) {
      auto result = at::empty(self_bc.sizes(), self_bc.options());
      at::ventus::runtime::launchAdd(self_bc, other_bc, result, alpha);
      return result;
    }
    // Unaligned: upcast to float32 and fall through
    auto self_f = self_bc.to(kFloat);
    auto other_f = other_bc.to(kFloat);
    const int64_t n = self_f.numel();
    const auto align = at::ventus::runtime::elementwiseAlignmentElems(kFloat);
    const auto s = ensure_float_aligned(self_f.flatten(), align);
    const auto o = ensure_float_aligned(other_f.flatten(), align);
    auto result_flat = at::empty({s.numel()}, s.options());
    const Scalar one(1.0f);
    TORCH_CHECK(at::ventus::runtime::canUseAddKernel(s, o, one),
        "Ventus add.Tensor kernel requirements are not satisfied after alignment");
    at::ventus::runtime::launchAdd(s, o, result_flat, one);
    return result_flat.narrow(0, 0, n).reshape(self_bc.sizes()).to(add_orig_dtype);
  }

  // float32 with broadcast + alignment
  TORCH_CHECK(
      self.scalar_type() == kFloat && other_v.scalar_type() == kFloat,
      "Ventus add.Tensor requires float32, float16, bfloat16, or int64 inputs, got ",
      self.scalar_type(), " and ", other_v.scalar_type());
  TORCH_CHECK(
      alpha.to<float>() == 1.0f,
      "Ventus add.Tensor with alpha != 1 is not yet supported natively");
  auto [self_bc, other_bc] = broadcast_contiguous(self, other_v);
  const int64_t n = self_bc.numel();
  const auto align = at::ventus::runtime::elementwiseAlignmentElems(kFloat);
  const auto s = ensure_float_aligned(self_bc.flatten(), align);
  const auto o = ensure_float_aligned(other_bc.flatten(), align);
  auto result_flat = at::empty({s.numel()}, s.options());
  const Scalar one(1.0f);
  TORCH_CHECK(
      at::ventus::runtime::canUseAddKernel(s, o, one),
      "Ventus add.Tensor kernel requirements are not satisfied after alignment"
      " (s: numel=", s.numel(), " dtype=", s.scalar_type(),
      " contig=", s.is_contiguous(), " offset=", s.storage_offset(),
      ", o: numel=", o.numel(), " dtype=", o.scalar_type(),
      " contig=", o.is_contiguous(), " offset=", o.storage_offset(), ")");
  at::ventus::runtime::launchAdd(s, o, result_flat, one);
  return result_flat.narrow(0, 0, n).reshape(self_bc.sizes());
}

Tensor& add_out_tensor(
    const Tensor& self,
    const Tensor& other,
    const Scalar& alpha,
    Tensor& out) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus add.out expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      other.device().type() == kVentus || other.device().type() == kCPU,
      "Ventus add.out expected other on Ventus or CPU but got ",
      other.device());
  TORCH_CHECK(
      out.device().type() == kVentus,
      "Ventus add.out expected out on Ventus but got ",
      out.device());
  out.copy_(add_tensor(self, other, alpha));
  return out;
}

Tensor add_scalar(const Tensor& self, const Scalar& other, const Scalar& alpha) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus add.Scalar expected self on Ventus but got ",
      self.device());
  return add_tensor(self, ventus_scalar_tensor_like(self, other, alpha, "Ventus add.Scalar"), 1);
}

Tensor& add_scalar_out(
    const Tensor& self,
    const Scalar& other,
    const Scalar& alpha,
    Tensor& out) {
  out.copy_(add_scalar(self, other, alpha));
  return out;
}

Tensor mul_tensor(const Tensor& self, const Tensor& other) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus mul.Tensor expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      other.device().type() == kVentus || other.device().type() == kCPU,
      "Ventus mul.Tensor expected other on Ventus or CPU but got ",
      other.device());
  const auto normalized_other =
      normalize_scalar_tensor_operand(self, other, 1, "Ventus mul.Tensor");
  const auto other_v = normalized_other.device().type() == kCPU
      ? normalized_other.to(kVentus)
      : normalized_other;
  // bool * bool → logical AND
  if (self.scalar_type() == kBool && other_v.scalar_type() == kBool) {
    return at::bitwise_and(self, other_v);
  }
  // bool * T or T * bool → zero-mask via masked_fill
  // Expand bool to vals' shape first to satisfy kernel shape requirements.
  if (self.scalar_type() == kBool || other_v.scalar_type() == kBool) {
    const auto& mask = self.scalar_type() == kBool ? self : other_v;
    const auto& vals = self.scalar_type() == kBool ? other_v : self;
    auto not_mask = at::bitwise_not(mask).expand(vals.sizes()).contiguous();
    return at::masked_fill(vals, not_mask, 0);
  }
  // int64 path (handles broadcasting)
  if (self.scalar_type() == kLong && other_v.scalar_type() == kLong) {
    auto [s, o] = broadcast_contiguous(self, other_v);
    TORCH_CHECK(
        at::ventus::runtime::canUseMulI64Kernel(s, o),
        "Ventus mul.Tensor(int64) kernel requirements are not satisfied");
    auto result = at::empty(s.sizes(), s.options());
    at::ventus::runtime::launchMulI64(s, o, result);
    return result;
  }
  // Promote Double → Float so kernels can handle it
  auto self_f = self.scalar_type() == kDouble ? self.to(kFloat) : self;
  auto other_f = other_v.scalar_type() == kDouble ? other_v.to(kFloat) : other_v;
  // Mixed Half/BFloat16 + Float: cast Float to match the smaller type
  if (self_f.scalar_type() != other_f.scalar_type()) {
    if ((self_f.scalar_type() == kHalf || self_f.scalar_type() == kBFloat16) &&
        other_f.scalar_type() == kFloat) {
      other_f = other_f.to(self_f.scalar_type());
    } else if ((other_f.scalar_type() == kHalf || other_f.scalar_type() == kBFloat16) &&
               self_f.scalar_type() == kFloat) {
      self_f = self_f.to(other_f.scalar_type());
    }
  }
  // Broadcast to matching shapes (e.g. 4D tensor * 0-dim scalar)
  auto [self_bc, other_bc] = broadcast_contiguous(self_f, other_f);
  // float32 fast path
  if (at::ventus::runtime::canUseMulKernel(self_bc, other_bc)) {
    auto result = at::empty_strided(self_bc.sizes(), self_bc.strides(), self_bc.options());
    at::ventus::runtime::launchMul(self_bc, other_bc, result);
    return result;
  }
  // FP16/BF16 path (already broadcast)
  auto orig_dtype = self_bc.scalar_type();
  if ((orig_dtype == kHalf || orig_dtype == kBFloat16) &&
      other_bc.scalar_type() == orig_dtype) {
    if (at::ventus::runtime::canUseMulKernel(self_bc, other_bc)) {
      auto result = at::empty(self_bc.sizes(), self_bc.options());
      at::ventus::runtime::launchMul(self_bc, other_bc, result);
      return result;
    }
    // Unaligned: upcast to float32 and fall through to the aligned path
    self_bc = self_bc.to(kFloat);
    other_bc = other_bc.to(kFloat);
  }

  // float32 with alignment
  TORCH_CHECK(
      self_bc.scalar_type() == kFloat && other_bc.scalar_type() == kFloat,
      "Ventus mul.Tensor requires float32, float16, bfloat16, or int64 inputs, got ",
      self_bc.scalar_type(), " and ", other_bc.scalar_type());
  const int64_t n = self_bc.numel();
  // Flatten before alignment so the result is always 1D with matching shapes.
  const auto align = at::ventus::runtime::elementwiseAlignmentElems(kFloat);
  const auto s = ensure_float_aligned(self_bc.flatten(), align);
  const auto o = ensure_float_aligned(other_bc.flatten(), align);
  auto result_flat = at::empty({s.numel()}, s.options());
  TORCH_CHECK(
      at::ventus::runtime::canUseMulKernel(s, o),
      "Ventus mul.Tensor kernel requirements are not satisfied after alignment"
      " (s: numel=", s.numel(), " dtype=", s.scalar_type(),
      " contig=", s.is_contiguous(), " offset=", s.storage_offset(),
      ", o: numel=", o.numel(), " dtype=", o.scalar_type(),
      " contig=", o.is_contiguous(), " offset=", o.storage_offset(), ")");
  at::ventus::runtime::launchMul(s, o, result_flat);
  auto result = result_flat.narrow(0, 0, n).reshape(self_bc.sizes());
  if (orig_dtype == kHalf || orig_dtype == kBFloat16) {
    return result.to(orig_dtype);
  }
  return result;
}

Tensor mul_scalar(const Tensor& self, const Scalar& other) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus mul.Scalar expected self on Ventus but got ",
      self.device());
  return mul_tensor(self, ventus_scalar_tensor_like(self, other, 1, "Ventus mul.Scalar"));
}

Tensor& mul_scalar_out(const Tensor& self, const Scalar& other, Tensor& out) {
  out.copy_(mul_scalar(self, other));
  return out;
}

Tensor pow_tensor_scalar(const Tensor& self, const Scalar& exponent) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus pow.Tensor_Scalar expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      at::ventus::runtime::canUsePowScalarKernel(self, exponent),
      "Ventus pow.Tensor_Scalar kernel requirements are not satisfied");
  const int64_t n = self.numel();
  const auto s =
      ensure_float_aligned(self, at::ventus::runtime::elementwiseAlignmentElems(kFloat));
  auto result_flat = at::empty({s.numel()}, s.options());
  at::ventus::runtime::launchPowScalar(s, exponent, result_flat);
  return result_flat.narrow(0, 0, n).reshape(self.sizes());
}

Tensor& pow_tensor_scalar_out(
    const Tensor& self,
    const Scalar& exponent,
    Tensor& out) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus pow.Tensor_Scalar_out expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      out.device().type() == kVentus,
      "Ventus pow.Tensor_Scalar_out expected out on Ventus but got ",
      out.device());
  out.copy_(pow_tensor_scalar(self, exponent));
  return out;
}

Tensor sub_tensor(const Tensor& self, const Tensor& other, const Scalar& alpha) {
  TORCH_CHECK(self.device().type() == kVentus, "Ventus sub.Tensor expected self on Ventus but got ", self.device());
  TORCH_CHECK(other.device().type() == kVentus || other.device().type() == kCPU, "Ventus sub.Tensor expected other on Ventus or CPU but got ", other.device());
  const auto normalized_other =
      normalize_scalar_tensor_operand(self, other, alpha, "Ventus sub.Tensor");
  const auto other_v =
      normalized_other.device().type() == kCPU ? normalized_other.to(kVentus)
                                               : normalized_other;

  // int64 path (handles broadcasting, e.g. tensor - scalar)
  if (self.scalar_type() == kLong && other_v.scalar_type() == kLong) {
    TORCH_CHECK(alpha.toLong() == 1, "Ventus sub.Tensor(int64) with alpha != 1 is not supported");
    auto [s, o] = broadcast_contiguous(self, other_v);
    TORCH_CHECK(
        at::ventus::runtime::canUseSubI64Kernel(s, o),
        "Ventus sub.Tensor(int64) kernel requirements are not satisfied");
    auto result = at::empty(s.sizes(), s.options());
    at::ventus::runtime::launchSubI64(s, o, result);
    return result;
  }

  // float32 fast path
  if (at::ventus::runtime::canUseSubKernel(self, other_v, alpha)) {
    auto result = at::empty_strided(self.sizes(), self.strides(), self.options());
    at::ventus::runtime::launchSub(self, other_v, result, alpha);
    return result;
  }

  // FP16/BF16 native path
  auto sub_orig_dtype = self.scalar_type();
  if ((sub_orig_dtype == kHalf || sub_orig_dtype == kBFloat16) &&
      other_v.scalar_type() == sub_orig_dtype) {
    TORCH_CHECK(alpha.to<float>() == 1.0f,
        "Ventus sub.Tensor with alpha != 1 is not yet supported for FP16/BF16");
    auto [self_bc, other_bc] = broadcast_contiguous(self, other_v);
    if (at::ventus::runtime::canUseSubKernel(self_bc, other_bc, alpha)) {
      auto result = at::empty(self_bc.sizes(), self_bc.options());
      at::ventus::runtime::launchSub(self_bc, other_bc, result, alpha);
      return result;
    }
    // Unaligned: upcast to float32 and fall through
    auto self_f = self_bc.to(kFloat);
    auto other_f = other_bc.to(kFloat);
    const int64_t n = self_f.numel();
    const auto align = at::ventus::runtime::elementwiseAlignmentElems(kFloat);
    const auto s = ensure_float_aligned(self_f.flatten(), align);
    const auto o = ensure_float_aligned(other_f.flatten(), align);
    auto result_flat = at::empty({s.numel()}, s.options());
    const Scalar one(1.0f);
    TORCH_CHECK(at::ventus::runtime::canUseSubKernel(s, o, one),
        "Ventus sub.Tensor kernel requirements are not satisfied after alignment");
    at::ventus::runtime::launchSub(s, o, result_flat, one);
    return result_flat.narrow(0, 0, n).reshape(self_bc.sizes()).to(sub_orig_dtype);
  }

  // float32 with alignment
  TORCH_CHECK(self.scalar_type() == kFloat && other_v.scalar_type() == kFloat,
      "Ventus sub.Tensor requires float32, float16, bfloat16, or int64 inputs, got ",
      self.scalar_type(), " and ", other_v.scalar_type());
  TORCH_CHECK(alpha.to<float>() == 1.0f,
      "Ventus sub.Tensor with alpha != 1 is not yet supported natively");
  auto [self_bc, other_bc] = broadcast_contiguous(self, other_v);
  const int64_t n = self_bc.numel();
  const auto align = at::ventus::runtime::elementwiseAlignmentElems(kFloat);
  const auto s = ensure_float_aligned(self_bc.flatten(), align);
  const auto o = ensure_float_aligned(other_bc.flatten(), align);
  auto result_flat = at::empty({s.numel()}, s.options());
  const Scalar one(1.0f);
  TORCH_CHECK(at::ventus::runtime::canUseSubKernel(s, o, one),
      "Ventus sub.Tensor kernel requirements are not satisfied after alignment");
  at::ventus::runtime::launchSub(s, o, result_flat, one);
  return result_flat.narrow(0, 0, n).reshape(self_bc.sizes());
}

Tensor sub_scalar(const Tensor& self, const Scalar& other, const Scalar& alpha) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus sub.Scalar expected self on Ventus but got ",
      self.device());
  return sub_tensor(self, ventus_scalar_tensor_like(self, other, alpha, "Ventus sub.Scalar"), 1);
}

Tensor& sub_scalar_out(
    const Tensor& self,
    const Scalar& other,
    const Scalar& alpha,
    Tensor& out) {
  out.copy_(sub_scalar(self, other, alpha));
  return out;
}

Tensor div_tensor(const Tensor& self, const Tensor& other) {
  TORCH_CHECK(self.device().type() == kVentus, "Ventus div.Tensor expected self on Ventus but got ", self.device());
  TORCH_CHECK(other.device().type() == kVentus || other.device().type() == kCPU, "Ventus div.Tensor expected other on Ventus or CPU but got ", other.device());
  const auto normalized_other =
      normalize_scalar_tensor_operand(self, other, 1, "Ventus div.Tensor");
  const auto other_v =
      normalized_other.device().type() == kCPU ? normalized_other.to(kVentus)
                                               : normalized_other;
  auto self_f = self.scalar_type() == kDouble ? self.to(kFloat) : self;
  auto other_f = other_v.scalar_type() == kDouble ? other_v.to(kFloat) : other_v;
  if (self_f.scalar_type() != other_f.scalar_type()) {
    if ((self_f.scalar_type() == kHalf || self_f.scalar_type() == kBFloat16) &&
        other_f.scalar_type() == kFloat) {
      other_f = other_f.to(self_f.scalar_type());
    } else if ((other_f.scalar_type() == kHalf || other_f.scalar_type() == kBFloat16) &&
               self_f.scalar_type() == kFloat) {
      self_f = self_f.to(other_f.scalar_type());
    }
  }
  if (at::ventus::runtime::canUseDivKernel(self, other_v)) {
    auto result = at::empty_strided(self.sizes(), self.strides(), self.options());
    at::ventus::runtime::launchDiv(self, other_v, result);
    return result;
  }
  auto orig_dtype = self_f.scalar_type();
  if ((orig_dtype == kHalf || orig_dtype == kBFloat16) &&
      other_f.scalar_type() == orig_dtype) {
    auto [self_bc, other_bc] = broadcast_contiguous(self_f, other_f);
    if (at::ventus::runtime::canUseDivKernel(self_bc, other_bc)) {
      auto result = at::empty(self_bc.sizes(), self_bc.options());
      at::ventus::runtime::launchDiv(self_bc, other_bc, result);
      return result;
    }
    if (at::ventus::runtime::canUseConvertKernel(self_bc, kFloat) &&
        at::ventus::runtime::canUseConvertKernel(other_bc, kFloat)) {
      auto self_fp32 = at::empty(self_bc.sizes(), self_bc.options().dtype(kFloat));
      auto other_fp32 = at::empty(other_bc.sizes(), other_bc.options().dtype(kFloat));
      at::ventus::runtime::launchConvert(self_bc, self_fp32);
      at::ventus::runtime::launchConvert(other_bc, other_fp32);
      self_f = self_fp32;
      other_f = other_fp32;
    } else {
      TORCH_CHECK(false, "Ventus div.Tensor kernel requirements are not satisfied for ", orig_dtype);
    }
  }
  TORCH_CHECK(self_f.scalar_type() == kFloat && other_f.scalar_type() == kFloat,
      "Ventus div.Tensor requires float32, float16, or bfloat16 inputs");
  auto [self_bc, other_bc] = broadcast_contiguous(self_f, other_f);
  const int64_t n = self_bc.numel();
  const auto align = at::ventus::runtime::elementwiseAlignmentElems(kFloat);
  const auto s = ensure_float_aligned(self_bc.flatten(), align);
  const auto o = ensure_float_aligned(other_bc.flatten(), align);
  auto result_flat = at::empty({s.numel()}, s.options());
  TORCH_CHECK(at::ventus::runtime::canUseDivKernel(s, o),
      "Ventus div.Tensor kernel requirements are not satisfied after alignment");
  at::ventus::runtime::launchDiv(s, o, result_flat);
  auto result = result_flat.narrow(0, 0, n).reshape(self_bc.sizes());
  if (orig_dtype == kHalf || orig_dtype == kBFloat16) {
    return result.to(orig_dtype);
  }
  return result;
}

Tensor div_scalar(const Tensor& self, const Scalar& other) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus div.Scalar expected self on Ventus but got ",
      self.device());
  return div_tensor(self, ventus_scalar_tensor_like(self, other, 1, "Ventus div.Scalar"));
}

Tensor& div_scalar_out(const Tensor& self, const Scalar& other, Tensor& out) {
  out.copy_(div_scalar(self, other));
  return out;
}

Tensor div_scalar_mode(
    const Tensor& self,
    const Scalar& other,
    std::optional<std::string_view> rounding_mode) {
  TORCH_CHECK(
      !rounding_mode.has_value(),
      "Ventus div.Scalar_mode only supports rounding_mode=None");
  return div_scalar(self, other);
}

Tensor& div_scalar_mode_out(
    const Tensor& self,
    const Scalar& other,
    std::optional<std::string_view> rounding_mode,
    Tensor& out) {
  TORCH_CHECK(
      !rounding_mode.has_value(),
      "Ventus div.Scalar_mode_out only supports rounding_mode=None");
  out.copy_(div_scalar(self, other));
  return out;
}

std::vector<int64_t> normalize_reduce_dims(const Tensor& self, const OptionalIntArrayRef opt_dim) {
  std::set<int64_t> dims_set;
  if (!opt_dim.has_value()) {
    std::vector<int64_t> dims(self.dim());
    for (int64_t d = 0; d < self.dim(); ++d) {
      dims[d] = d;
    }
    return dims;
  }
  for (const auto& d : opt_dim.value()) {
    TORCH_CHECK(
        d >= -self.dim() && d < self.dim(),
        "Ventus reduction dimension out of range expected to be in range of [",
        -self.dim(),
        ",",
        self.dim() - 1,
        "], but got ",
        d);
    int64_t normalized = maybe_wrap_dim(d, self.dim());
    TORCH_CHECK(dims_set.find(normalized) == dims_set.end(), "dim ", normalized, " appears multiple times in the list of dims");
    dims_set.insert(normalized);
  }
  return std::vector<int64_t>(dims_set.begin(), dims_set.end());
}

Tensor reduce_sum_single_dim(const Tensor& self, int64_t dim, bool keepdim, const std::optional<ScalarType> dtype) {
  auto sizes = self.sizes().vec();
  int64_t outer = 1;
  for (int64_t i = 0; i < dim; ++i) outer *= sizes[i];
  int64_t reduce = sizes[dim];
  int64_t inner = 1;
  for (int64_t i = dim + 1; i < self.dim(); ++i) inner *= sizes[i];

  std::vector<int64_t> out_sizes;
  out_sizes.reserve(keepdim ? self.dim() : self.dim() - 1);
  for (int64_t i = 0; i < self.dim(); ++i) {
    if (i == dim) {
      if (keepdim) out_sizes.push_back(1);
    } else {
      out_sizes.push_back(sizes[i]);
    }
  }
  auto result = at::empty(out_sizes, self.options().dtype(dtype.value_or(self.scalar_type())));
  at::ventus::runtime::launchSum(self, result, outer, reduce, inner);
  return result;
}

Tensor reduce_mean_single_dim(const Tensor& self, int64_t dim, bool keepdim, const std::optional<ScalarType> dtype) {
  auto sizes = self.sizes().vec();
  int64_t outer = 1;
  for (int64_t i = 0; i < dim; ++i) outer *= sizes[i];
  int64_t reduce = sizes[dim];
  int64_t inner = 1;
  for (int64_t i = dim + 1; i < self.dim(); ++i) inner *= sizes[i];

  std::vector<int64_t> out_sizes;
  out_sizes.reserve(keepdim ? self.dim() : self.dim() - 1);
  for (int64_t i = 0; i < self.dim(); ++i) {
    if (i == dim) {
      if (keepdim) out_sizes.push_back(1);
    } else {
      out_sizes.push_back(sizes[i]);
    }
  }
  auto result = at::empty(out_sizes, self.options().dtype(dtype.value_or(self.scalar_type())));
  at::ventus::runtime::launchMean(self, result, outer, reduce, inner);
  return result;
}

Tensor sum_dim_intlist(const Tensor& self, const OptionalIntArrayRef opt_dim, bool keepdim, const std::optional<ScalarType> dtype) {
  TORCH_CHECK(self.device().type() == kVentus, "Ventus sum.dim_IntList expected self on Ventus but got ", self.device());
  const auto s = ensure_contiguous_offset0(self);
  TORCH_CHECK(at::ventus::runtime::canUseSumKernel(s, dtype),
      "Ventus sum.dim_IntList kernel requirements are not satisfied");
  TORCH_CHECK(s.dim() > 0 && opt_dim.has_value(),
      "Ventus sum.dim_IntList requires non-scalar tensor and explicit dim");
  auto dims = normalize_reduce_dims(s, opt_dim);
  Tensor result = s;
  for (auto it = dims.rbegin(); it != dims.rend(); ++it) {
    result = reduce_sum_single_dim(result, *it, keepdim, dtype);
  }
  return result;
}

Tensor sum_tensor(const Tensor& self, const std::optional<ScalarType> dtype) {
  TORCH_CHECK(self.device().type() == kVentus, "Ventus sum expected self on Ventus but got ", self.device());
  const auto s = ensure_contiguous_offset0(self);
  TORCH_CHECK(at::ventus::runtime::canUseSumKernel(s, dtype) && s.dim() > 0,
      "Ventus sum kernel requirements are not satisfied");
  std::vector<int64_t> dims(s.dim());
  for (int64_t d = 0; d < s.dim(); ++d) dims[d] = d;
  return sum_dim_intlist(s, dims, false, dtype);
}

Tensor mean_dim_intlist(const Tensor& self, const OptionalIntArrayRef opt_dim, bool keepdim, const std::optional<ScalarType> dtype) {
  TORCH_CHECK(self.device().type() == kVentus, "Ventus mean.dim expected self on Ventus but got ", self.device());
  const auto s = ensure_contiguous_offset0(self);
  TORCH_CHECK(at::ventus::runtime::canUseMeanKernel(s, dtype),
      "Ventus mean.dim kernel requirements are not satisfied");
  TORCH_CHECK(s.dim() > 0 && opt_dim.has_value(),
      "Ventus mean.dim requires non-scalar tensor and explicit dim");
  auto dims = normalize_reduce_dims(s, opt_dim);
  Tensor result = s;
  for (auto it = dims.rbegin(); it != dims.rend(); ++it) {
    result = reduce_mean_single_dim(result, *it, keepdim, dtype);
  }
  return result;
}

Tensor mean_tensor(const Tensor& self, const std::optional<ScalarType> dtype) {
  TORCH_CHECK(self.device().type() == kVentus, "Ventus mean expected self on Ventus but got ", self.device());
  const auto s = ensure_contiguous_offset0(self);
  TORCH_CHECK(at::ventus::runtime::canUseMeanKernel(s, dtype) && s.dim() > 0,
      "Ventus mean kernel requirements are not satisfied");
  std::vector<int64_t> dims(s.dim());
  for (int64_t d = 0; d < s.dim(); ++d) dims[d] = d;
  return mean_dim_intlist(s, dims, false, dtype);
}

Tensor relu_tensor(const Tensor& self) {
  TORCH_CHECK(self.device().type() == kVentus, "Ventus relu expected self on Ventus but got ", self.device());
  if (at::ventus::runtime::canUseReluKernel(self)) {
    auto result = at::empty_strided(self.sizes(), self.strides(), self.options());
    at::ventus::runtime::launchRelu(self, result);
    return result;
  }
  TORCH_CHECK(self.scalar_type() == kFloat, "Ventus relu requires float32 input");
  const int64_t n = self.numel();
  const auto s = ensure_float_aligned(
      self.flatten(), at::ventus::runtime::elementwiseAlignmentElems(kFloat));
  auto result_flat = at::empty({s.numel()}, s.options());
  TORCH_CHECK(at::ventus::runtime::canUseReluKernel(s),
      "Ventus relu kernel requirements are not satisfied after alignment");
  at::ventus::runtime::launchRelu(s, result_flat);
  return result_flat.narrow(0, 0, n).reshape(self.sizes());
}

Tensor tanh_tensor(const Tensor& self) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus tanh expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      at::ventus::runtime::canUseTanhKernel(self),
      "Ventus tanh kernel requirements are not satisfied");
  auto result = at::empty_strided(self.sizes(), self.strides(), self.options());
  at::ventus::runtime::launchTanh(self, result);
  return result;
}

Tensor& tanh_out_tensor(const Tensor& self, Tensor& out) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus tanh.out expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      out.device().type() == kVentus,
      "Ventus tanh.out expected out on Ventus but got ",
      out.device());
  auto result = tanh_tensor(self);
  out.copy_(result);
  return out;
}

Tensor& neg_out(const Tensor& self, Tensor& out) {
  TORCH_CHECK(self.device().type() == kVentus, "Ventus neg.out expected self on Ventus but got ", self.device());
  TORCH_CHECK(out.device().type() == kVentus, "Ventus neg.out expected out on Ventus but got ", out.device());
  if (at::ventus::runtime::canUseNegKernel(self)) {
    at::ventus::runtime::launchNeg(self, out);
    return out;
  }
  TORCH_CHECK(self.scalar_type() == kFloat || self.scalar_type() == kHalf || self.scalar_type() == kBFloat16,
      "Ventus neg.out requires float32, float16, or bfloat16 input");
  const int64_t n = self.numel();
  const int64_t align =
      at::ventus::runtime::elementwiseAlignmentElems(self.scalar_type());
  const auto s = ensure_float_aligned(self.flatten(), align);
  auto tmp_flat = at::empty({s.numel()}, s.options());
  TORCH_CHECK(at::ventus::runtime::canUseNegKernel(s),
      "Ventus neg.out kernel requirements are not satisfied after alignment");
  at::ventus::runtime::launchNeg(s, tmp_flat);
  out.copy_(tmp_flat.narrow(0, 0, n).reshape(self.sizes()));
  return out;
}

Tensor& addcmul_out_tensor(
    const Tensor& self,
    const Tensor& tensor1,
    const Tensor& tensor2,
    const Scalar& value,
    Tensor& out) {
  TORCH_CHECK(self.device().type() == kVentus,
      "Ventus addcmul.out expected self on Ventus but got ", self.device());
  TORCH_CHECK(tensor1.device().type() == kVentus,
      "Ventus addcmul.out expected tensor1 on Ventus but got ", tensor1.device());
  TORCH_CHECK(tensor2.device().type() == kVentus,
      "Ventus addcmul.out expected tensor2 on Ventus but got ", tensor2.device());
  TORCH_CHECK(out.device().type() == kVentus,
      "Ventus addcmul.out expected out on Ventus but got ", out.device());
  TORCH_CHECK(
      at::ventus::runtime::canUseAddcmulKernel(self, tensor1, tensor2, value),
      "Ventus addcmul.out kernel requirements are not satisfied");
  if (!out.sizes().equals(self.sizes()) || !out.is_contiguous() ||
      out.scalar_type() != self.scalar_type() || out.storage_offset() != 0) {
    out = at::empty(self.sizes(), out.options().dtype(self.scalar_type()));
  }
  at::ventus::runtime::launchAddcmul(self, tensor1, tensor2, value, out);
  return out;
}

Tensor& gelu_out_tensor(const Tensor& self, c10::string_view approximate, Tensor& out) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus gelu.out expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      out.device().type() == kVentus,
      "Ventus gelu.out expected out on Ventus but got ",
      out.device());
  const auto s = ensure_contiguous_offset0(self);
  TORCH_CHECK(
      at::ventus::runtime::canUseGeluKernel(s, approximate),
      "Ventus gelu.out kernel requirements are not satisfied");
  if (!out.sizes().equals(s.sizes()) || !out.is_contiguous() ||
      out.scalar_type() != s.scalar_type() || out.storage_offset() != 0) {
    out = at::empty(s.sizes(), s.options());
  }
  at::ventus::runtime::launchGelu(s, out);
  return out;
}

Tensor gelu_tensor(const Tensor& self, c10::string_view approximate) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus gelu expected self on Ventus but got ",
      self.device());
  const auto s = ensure_contiguous_offset0(self);
  TORCH_CHECK(
      at::ventus::runtime::canUseGeluKernel(s, approximate),
      "Ventus gelu kernel requirements are not satisfied");
  auto result = at::empty(s.sizes(), s.options());
  at::ventus::runtime::launchGelu(s, result);
  return result;
}

Tensor silu_tensor(const Tensor& self) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus silu expected self on Ventus but got ",
      self.device());
  const auto s = ensure_contiguous_offset0(self);
  TORCH_CHECK(
      at::ventus::runtime::canUseSiluKernel(s),
      "Ventus silu kernel requirements are not satisfied");
  auto result = at::empty(s.sizes(), s.options());
  at::ventus::runtime::launchSilu(s, result);
  return result;
}

Tensor& silu_out_tensor(const Tensor& self, Tensor& out) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus silu.out expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      out.device().type() == kVentus,
      "Ventus silu.out expected out on Ventus but got ",
      out.device());
  const auto s = ensure_contiguous_offset0(self);
  TORCH_CHECK(
      at::ventus::runtime::canUseSiluKernel(s),
      "Ventus silu.out kernel requirements are not satisfied");
  if (!out.sizes().equals(s.sizes()) || !out.is_contiguous() ||
      out.scalar_type() != s.scalar_type() || out.storage_offset() != 0) {
    out = at::empty(s.sizes(), s.options());
  }
  at::ventus::runtime::launchSilu(s, out);
  return out;
}

Tensor rsqrt_tensor(const Tensor& self) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus rsqrt expected self on Ventus but got ",
      self.device());
  const auto s = ensure_contiguous_offset0(self);
  TORCH_CHECK(
      at::ventus::runtime::canUseRsqrtKernel(s),
      "Ventus rsqrt kernel requirements are not satisfied");
  auto result = at::empty(s.sizes(), s.options());
  at::ventus::runtime::launchRsqrt(s, result);
  return result;
}

Tensor& rsqrt_out_tensor(const Tensor& self, Tensor& out) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus rsqrt.out expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      out.device().type() == kVentus,
      "Ventus rsqrt.out expected out on Ventus but got ",
      out.device());
  const auto s = ensure_contiguous_offset0(self);
  TORCH_CHECK(
      at::ventus::runtime::canUseRsqrtKernel(s),
      "Ventus rsqrt.out kernel requirements are not satisfied");
  if (!out.sizes().equals(s.sizes()) || !out.is_contiguous() ||
      out.scalar_type() != kFloat || out.storage_offset() != 0) {
    out = at::empty(s.sizes(), s.options());
  }
  at::ventus::runtime::launchRsqrt(s, out);
  return out;
}

} // namespace

TORCH_LIBRARY_IMPL(aten, Ventus, m) {
  m.impl(TORCH_SELECTIVE_NAME("aten::add.Tensor"), TORCH_FN(add_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::add.Scalar"), TORCH_FN(add_scalar));
  m.impl(TORCH_SELECTIVE_NAME("aten::add.out"), TORCH_FN(add_out_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::add.Scalar_out"), TORCH_FN(add_scalar_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::addcmul.out"), TORCH_FN(addcmul_out_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::mul.Tensor"), TORCH_FN(mul_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::mul.Scalar"), TORCH_FN(mul_scalar));
  m.impl(TORCH_SELECTIVE_NAME("aten::mul.Scalar_out"), TORCH_FN(mul_scalar_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::pow.Tensor_Scalar"), TORCH_FN(pow_tensor_scalar));
  m.impl(TORCH_SELECTIVE_NAME("aten::pow.Tensor_Scalar_out"), TORCH_FN(pow_tensor_scalar_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::sub.Tensor"), TORCH_FN(sub_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::sub.Scalar"), TORCH_FN(sub_scalar));
  m.impl(TORCH_SELECTIVE_NAME("aten::sub.Scalar_out"), TORCH_FN(sub_scalar_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::div.Tensor"), TORCH_FN(div_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::div.Scalar"), TORCH_FN(div_scalar));
  m.impl(TORCH_SELECTIVE_NAME("aten::div.Scalar_out"), TORCH_FN(div_scalar_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::div.Scalar_mode"), TORCH_FN(div_scalar_mode));
  m.impl(TORCH_SELECTIVE_NAME("aten::div.Scalar_mode_out"), TORCH_FN(div_scalar_mode_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::relu"), TORCH_FN(relu_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::tanh"), TORCH_FN(tanh_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::tanh.out"), TORCH_FN(tanh_out_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::neg.out"), TORCH_FN(neg_out));
  m.impl(TORCH_SELECTIVE_NAME("aten::sum"), TORCH_FN(sum_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::sum.dim_IntList"), TORCH_FN(sum_dim_intlist));
  m.impl(TORCH_SELECTIVE_NAME("aten::mean"), TORCH_FN(mean_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::mean.dim"), TORCH_FN(mean_dim_intlist));
  m.impl(TORCH_SELECTIVE_NAME("aten::gelu"), TORCH_FN(gelu_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::gelu.out"), TORCH_FN(gelu_out_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::silu"), TORCH_FN(silu_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::silu.out"), TORCH_FN(silu_out_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::rsqrt"), TORCH_FN(rsqrt_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::rsqrt.out"), TORCH_FN(rsqrt_out_tensor));
}

} // namespace at::native::ventus
