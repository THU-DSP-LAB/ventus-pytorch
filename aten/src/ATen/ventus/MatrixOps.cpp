#include <ATen/Tensor.h>
#include <ATen/ops/addmm.h>
#include <ATen/ops/bmm.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/mm.h>
#include <ATen/ventus/VentusAlignmentHelper.h>
#include <ATen/ventus/VentusRuntime.h>
#include <torch/library.h>
#include <cstdlib>
#include <sstream>
#include <string>

namespace at::native::ventus {
namespace {

bool require_addmm_mma() {
  if (const char* env = std::getenv("VENTUS_ADDMM_REQUIRE_MMA")) {
    return std::string(env) == "1";
  }
  return false;
}

std::string tensor_layout_string(const Tensor& tensor) {
  std::ostringstream oss;
  oss << "sizes=" << tensor.sizes()
      << ", strides=" << tensor.strides()
      << ", contiguous=" << tensor.is_contiguous()
      << ", storage_offset=" << tensor.storage_offset()
      << ", dtype=" << tensor.scalar_type()
      << ", device=" << tensor.device()
      << ", storage_bytes=" << tensor.storage().nbytes();
  return oss.str();
}

Tensor& addmm_out_tensor(
    const Tensor& self,
    const Tensor& mat1,
    const Tensor& mat2,
    const Scalar& beta,
    const Scalar& alpha,
    Tensor& out) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus addmm.out expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      mat1.device().type() == kVentus,
      "Ventus addmm.out expected mat1 on Ventus but got ",
      mat1.device());
  TORCH_CHECK(
      mat2.device().type() == kVentus,
      "Ventus addmm.out expected mat2 on Ventus but got ",
      mat2.device());
  TORCH_CHECK(
      out.device().type() == kVentus,
      "Ventus addmm.out expected out on Ventus but got ",
      out.device());
  TORCH_CHECK(
      self.dim() == 1 && mat1.dim() == 2 && mat2.dim() == 2,
      "Ventus addmm.out expects bias to be 1D and matrices to be 2D");

  // F.linear does addmm(bias, input, weight.t()) — may be non-contiguous or have offset
  auto mat1_c = ensure_contiguous_offset0(mat1);
  auto mat2_c = ensure_contiguous_offset0(mat2);

  const auto output_sizes = std::vector<int64_t>{mat1_c.size(0), mat2_c.size(1)};
  if (!out.sizes().equals(output_sizes) || !out.is_contiguous() ||
      out.scalar_type() != self.scalar_type() || out.storage_offset() != 0) {
    out = at::empty(output_sizes, out.options());
  }

  if (at::ventus::runtime::canUseAddmmMmaTf32Kernel(self, mat1_c, mat2_c, beta, alpha)) {
    at::ventus::runtime::launchAddmmMmaTf32(self, mat1_c, mat2_c, out, beta, alpha);
    return out;
  }

  if (at::ventus::runtime::canUseAddmmMmaBf16Kernel(self, mat1_c, mat2_c, beta, alpha)) {
    at::ventus::runtime::launchAddmmMmaBf16(self, mat1_c, mat2_c, out, beta, alpha);
    return out;
  }

  if (at::ventus::runtime::canUseAddmmMmaKernel(self, mat1_c, mat2_c, beta, alpha)) {
    at::ventus::runtime::launchAddmmMma(self, mat1_c, mat2_c, out, beta, alpha);
    return out;
  }

  TORCH_CHECK(
      !require_addmm_mma(),
      "VENTUS_ADDMM_REQUIRE_MMA=1 but addmm MMA fast path did not match this input");

  if (at::ventus::runtime::canUseAddmmKernel(self, mat1_c, mat2_c, out, beta, alpha)) {
    at::ventus::runtime::launchAddmm(self, mat1_c, mat2_c, out, beta, alpha);
    return out;
  }

  TORCH_CHECK(
      false,
      "Ventus addmm.out kernel requirements are not satisfied for the current input. "
      "self: dtype=", self.scalar_type(), " dim=", self.dim(),
      " contig=", self.is_contiguous(), " offset=", self.storage_offset(),
      " numel=", self.numel(),
      "; mat1: dtype=", mat1_c.scalar_type(), " sizes=", mat1_c.sizes(),
      " contig=", mat1_c.is_contiguous(), " offset=", mat1_c.storage_offset(),
      "; mat2: dtype=", mat2_c.scalar_type(), " sizes=", mat2_c.sizes(),
      " contig=", mat2_c.is_contiguous(), " offset=", mat2_c.storage_offset(),
      "; beta=", beta.to<float>(), " alpha=", alpha.to<float>());
}

Tensor& mm_out_tensor(
    const Tensor& self,
    const Tensor& mat2,
    Tensor& out) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus mm.out expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      mat2.device().type() == kVentus,
      "Ventus mm.out expected mat2 on Ventus but got ",
      mat2.device());
  TORCH_CHECK(
      out.device().type() == kVentus,
      "Ventus mm.out expected out on Ventus but got ",
      out.device());
  TORCH_CHECK(
      self.dim() == 2 && mat2.dim() == 2,
      "Ventus mm.out expects both inputs to be 2D");

  auto self_c = ensure_contiguous_offset0(self);
  auto mat2_c = ensure_contiguous_offset0(mat2);

  const auto output_sizes = std::vector<int64_t>{self_c.size(0), mat2_c.size(1)};
  if (!out.sizes().equals(output_sizes) || !out.is_contiguous() ||
      out.scalar_type() != self_c.scalar_type() || out.storage_offset() != 0) {
    out = at::empty(output_sizes, out.options().dtype(self_c.scalar_type()));
  }

  if (at::ventus::runtime::canUseMmMmaTf32Kernel(self_c, mat2_c)) {
    at::ventus::runtime::launchMmMmaTf32(self_c, mat2_c, out);
    return out;
  }

  if (at::ventus::runtime::canUseMmMmaBf16Kernel(self_c, mat2_c)) {
    at::ventus::runtime::launchMmMmaBf16(self_c, mat2_c, out);
    return out;
  }

  if (at::ventus::runtime::canUseMmMmaKernel(self_c, mat2_c)) {
    at::ventus::runtime::launchMmMma(self_c, mat2_c, out);
    return out;
  }

  TORCH_CHECK(
      at::ventus::runtime::canUseMmKernel(self_c, mat2_c, out),
      "Ventus mm.out kernel requirements are not satisfied for the current input");
  at::ventus::runtime::launchMm(self_c, mat2_c, out);
  return out;
}

Tensor& bmm_out_tensor(
    const Tensor& self,
    const Tensor& mat2,
    Tensor& out) {
  TORCH_CHECK(
      self.device().type() == kVentus,
      "Ventus bmm.out expected self on Ventus but got ",
      self.device());
  TORCH_CHECK(
      mat2.device().type() == kVentus,
      "Ventus bmm.out expected mat2 on Ventus but got ",
      mat2.device());
  TORCH_CHECK(
      out.device().type() == kVentus,
      "Ventus bmm.out expected out on Ventus but got ",
      out.device());
  TORCH_CHECK(
      self.dim() == 3 && mat2.dim() == 3,
      "Ventus bmm.out expects both inputs to be 3D");

  const auto s = ensure_contiguous_offset0(self);
  const auto m = ensure_contiguous_offset0(mat2);

  const auto output_sizes =
      std::vector<int64_t>{s.size(0), s.size(1), m.size(2)};
  if (!out.sizes().equals(output_sizes) || !out.is_contiguous() ||
      out.scalar_type() != s.scalar_type() || out.storage_offset() != 0) {
    out = at::empty(output_sizes, out.options().dtype(s.scalar_type()));
  }

  if (at::ventus::runtime::canUseBmmKernel(s, m, out)) {
    at::ventus::runtime::launchBmm(s, m, out);
    return out;
  }

  // Fallback: decompose bmm into a loop of mm over the batch dimension.
  const int64_t batch = s.size(0);
  for (int64_t b = 0; b < batch; ++b) {
    auto slice_s = ensure_contiguous_offset0(s[b]);
    auto slice_m = ensure_contiguous_offset0(m[b]);
    auto slice_out = at::empty({s.size(1), m.size(2)}, s.options());
    if (at::ventus::runtime::canUseMmMmaTf32Kernel(slice_s, slice_m)) {
      at::ventus::runtime::launchMmMmaTf32(slice_s, slice_m, slice_out);
    } else if (at::ventus::runtime::canUseMmMmaBf16Kernel(slice_s, slice_m)) {
      at::ventus::runtime::launchMmMmaBf16(slice_s, slice_m, slice_out);
    } else if (at::ventus::runtime::canUseMmMmaKernel(slice_s, slice_m)) {
      at::ventus::runtime::launchMmMma(slice_s, slice_m, slice_out);
    } else {
      TORCH_CHECK(
          at::ventus::runtime::canUseMmKernel(slice_s, slice_m, slice_out),
          "Ventus bmm.out mm-fallback failed for batch ", b,
          ". slice_s(", tensor_layout_string(slice_s),
          "), slice_m(", tensor_layout_string(slice_m),
          "), slice_out(", tensor_layout_string(slice_out), ")");
      at::ventus::runtime::launchMm(slice_s, slice_m, slice_out);
    }
    out[b].copy_(slice_out);
  }
  return out;
}

} // namespace

TORCH_LIBRARY_IMPL(aten, Ventus, m) {
  m.impl(TORCH_SELECTIVE_NAME("aten::addmm.out"), TORCH_FN(addmm_out_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::mm.out"), TORCH_FN(mm_out_tensor));
  m.impl(TORCH_SELECTIVE_NAME("aten::bmm.out"), TORCH_FN(bmm_out_tensor));
}

} // namespace at::native::ventus
