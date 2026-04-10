#include <ATen/Tensor.h>
#include <ATen/ops/addmm.h>
#include <ATen/ops/bmm.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/mm.h>
#include <ATen/ventus/VentusRuntime.h>
#include <torch/library.h>
#include <cstdlib>
#include <sstream>
#include <string>

namespace at::native::ventus {
namespace {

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

bool has_positive_strides(const Tensor& tensor) {
  for (int64_t dim = 0; dim < tensor.dim(); ++dim) {
    if (tensor.stride(dim) <= 0) {
      return false;
    }
  }
  return true;
}

bool is_supported_dense_output(const Tensor& tensor, int64_t expected_dim) {
  return tensor.dim() == expected_dim &&
      tensor.is_non_overlapping_and_dense() &&
      has_positive_strides(tensor);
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

  const auto output_sizes = std::vector<int64_t>{mat1.size(0), mat2.size(1)};
  if (!out.sizes().equals(output_sizes) ||
      out.scalar_type() != self.scalar_type() ||
      !is_supported_dense_output(out, 2)) {
    out = at::empty(output_sizes, out.options().dtype(self.scalar_type()));
  }

  if (at::ventus::runtime::canUseAddmmMmaTf32Kernel(self, mat1, mat2, beta, alpha)) {
    at::ventus::runtime::launchAddmmMmaTf32(self, mat1, mat2, out, beta, alpha);
    return out;
  }

  if (at::ventus::runtime::canUseAddmmMmaBf16Kernel(self, mat1, mat2, beta, alpha)) {
    at::ventus::runtime::launchAddmmMmaBf16(self, mat1, mat2, out, beta, alpha);
    return out;
  }

  if (at::ventus::runtime::canUseAddmmMmaKernel(self, mat1, mat2, beta, alpha)) {
    at::ventus::runtime::launchAddmmMma(self, mat1, mat2, out, beta, alpha);
    return out;
  }

  TORCH_CHECK(
      false,
      "Ventus addmm.out requires a dtype-specific MMA/TF32 path; plain FP32 GEMM has been removed. "
      "Current input: "
      "self: dtype=", self.scalar_type(), " dim=", self.dim(),
      " contig=", self.is_contiguous(), " offset=", self.storage_offset(),
      " numel=", self.numel(),
      "; mat1(", tensor_layout_string(mat1), ")",
      "; mat2(", tensor_layout_string(mat2), ")",
      "; out(", tensor_layout_string(out), ")",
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

  const auto output_sizes = std::vector<int64_t>{self.size(0), mat2.size(1)};
  if (!out.sizes().equals(output_sizes) ||
      out.scalar_type() != self.scalar_type() ||
      !is_supported_dense_output(out, 2)) {
    out = at::empty(output_sizes, out.options().dtype(self.scalar_type()));
  }

  if (at::ventus::runtime::canUseMmMmaTf32Kernel(self, mat2)) {
    at::ventus::runtime::launchMmMmaTf32(self, mat2, out);
    return out;
  }

  if (at::ventus::runtime::canUseMmMmaBf16Kernel(self, mat2)) {
    at::ventus::runtime::launchMmMmaBf16(self, mat2, out);
    return out;
  }

  if (at::ventus::runtime::canUseMmMmaKernel(self, mat2)) {
    at::ventus::runtime::launchMmMma(self, mat2, out);
    return out;
  }

  TORCH_CHECK(
      false,
      "Ventus mm.out requires a dtype-specific MMA/TF32 path; plain FP32 GEMM has been removed. "
      "self(", tensor_layout_string(self), "), mat2(", tensor_layout_string(mat2),
      "), out(", tensor_layout_string(out), ")");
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
  const auto output_sizes =
      std::vector<int64_t>{self.size(0), self.size(1), mat2.size(2)};
  if (!out.sizes().equals(output_sizes) ||
      out.scalar_type() != self.scalar_type() ||
      !is_supported_dense_output(out, 3)) {
    out = at::empty(output_sizes, out.options().dtype(self.scalar_type()));
  }

  // Decompose bmm into a loop of per-batch MMA/TF32 mm launches.
  const int64_t batch = self.size(0);
  for (int64_t b = 0; b < batch; ++b) {
    auto slice_s = self[b];
    auto slice_m = mat2[b];
    auto slice_out = out[b];
    if (at::ventus::runtime::canUseMmMmaTf32Kernel(slice_s, slice_m)) {
      at::ventus::runtime::launchMmMmaTf32(slice_s, slice_m, slice_out);
    } else if (at::ventus::runtime::canUseMmMmaBf16Kernel(slice_s, slice_m)) {
      at::ventus::runtime::launchMmMmaBf16(slice_s, slice_m, slice_out);
    } else if (at::ventus::runtime::canUseMmMmaKernel(slice_s, slice_m)) {
      at::ventus::runtime::launchMmMma(slice_s, slice_m, slice_out);
    } else {
      TORCH_CHECK(
          false,
          "Ventus bmm.out requires a dtype-specific MMA/TF32 path; plain FP32 GEMM has been removed. "
          "Failed for batch ", b,
          ". slice_s(", tensor_layout_string(slice_s),
          "), slice_m(", tensor_layout_string(slice_m),
          "), slice_out(", tensor_layout_string(slice_out), ")");
    }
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
