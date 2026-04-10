#include <ATen/Tensor.h>
#include <ATen/ventus/VentusRuntime.h>
#include <ATen/ventus/ventus_runtime_internal.h>

#include <c10/util/Exception.h>

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

namespace at::ventus::runtime {
namespace {

constexpr int64_t kWarpThreads = 32;
constexpr int64_t kMmaTileM = 16;
constexpr int64_t kMmaTileN = 16;

bool envFlagEnabled(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr) {
    return false;
  }
  return std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 &&
      std::strcmp(value, "False") != 0;
}

bool hasPositiveStrides(const at::Tensor& tensor) {
  for (int64_t dim = 0; dim < tensor.dim(); ++dim) {
    if (tensor.stride(dim) <= 0) {
      return false;
    }
  }
  return true;
}

bool isSupportedStridedTensor(
    const at::Tensor& tensor,
    int64_t expected_dim,
    c10::ScalarType expected_dtype) {
  return tensor.device().type() == c10::DeviceType::Ventus &&
      tensor.scalar_type() == expected_dtype &&
      tensor.dim() == expected_dim &&
      tensor.numel() > 0 &&
      hasPositiveStrides(tensor);
}

uint32_t checkedU32(int64_t value, const char* label) {
  TORCH_CHECK(
      value >= 0 &&
          value <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
      "Ventus MMA kernel argument '",
      label,
      "' exceeds uint32 range: ",
      value);
  return static_cast<uint32_t>(value);
}

uint32_t checkedDeviceAddress(const at::Tensor& tensor, const char* label) {
  const uint64_t address = bufferFromTensor(tensor).device_address;
  TORCH_CHECK(
      address <= std::numeric_limits<uint32_t>::max(),
      "Ventus MMA kernel tensor address for '",
      label,
      "' exceeds uint32 range: ",
      address);
  return static_cast<uint32_t>(address);
}

int64_t ceilDiv(int64_t value, int64_t divisor) {
  return (value + divisor - 1) / divisor;
}

uint64_t tensorByteAddressForIndex(
    const at::Tensor& tensor,
    int64_t linear_index) {
  return bufferFromTensor(tensor).device_address +
      static_cast<uint64_t>(linear_index) *
          static_cast<uint64_t>(tensor.element_size());
}

void appendRangeSpec(
    std::string& spec,
    const char* label,
    uint64_t begin,
    uint64_t end) {
  char buffer[128];
  std::snprintf(
      buffer,
      sizeof(buffer),
      "%s%s:0x%llx-0x%llx",
      spec.empty() ? "" : ",",
      label,
      static_cast<unsigned long long>(begin),
      static_cast<unsigned long long>(end));
  spec += buffer;
}

void printTensor2DRange(
    const char* label,
    const at::Tensor& tensor,
    int64_t row_begin,
    int64_t row_end,
    int64_t col_begin,
    int64_t col_end) {
  const int64_t begin_index = tensor.storage_offset() +
      row_begin * tensor.stride(0) + col_begin * tensor.stride(1);
  const int64_t end_index = tensor.storage_offset() +
      row_end * tensor.stride(0) + col_end * tensor.stride(1);
  std::fprintf(
      stderr,
      " %s=[0x%08llx,0x%08llx]",
      label,
      static_cast<unsigned long long>(
          tensorByteAddressForIndex(tensor, begin_index)),
      static_cast<unsigned long long>(
          tensorByteAddressForIndex(tensor, end_index)));
}

void maybeTraceTf32Launch(
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const at::Tensor* bias,
    const at::Tensor& out,
    const char* kernel_name,
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t m_tiles,
    int64_t n_tiles) {
  if (std::strcmp(kernel_name, "gemm_tf32") != 0 ||
      !envFlagEnabled("VENTUS_RTL_TRACE_GEMM_ADDR")) {
    return;
  }

  std::fprintf(
      stderr,
      "[ventus-gemm-trace] kernel=%s m=%lld n=%lld k=%lld tiles=%lldx%lld "
      "mat1=0x%08llx stride=(%lld,%lld) off=%lld "
      "mat2=0x%08llx stride=(%lld,%lld) off=%lld "
      "out=0x%08llx stride=(%lld,%lld) off=%lld",
      kernel_name,
      static_cast<long long>(m),
      static_cast<long long>(n),
      static_cast<long long>(k),
      static_cast<long long>(m_tiles),
      static_cast<long long>(n_tiles),
      static_cast<unsigned long long>(bufferFromTensor(mat1).device_address),
      static_cast<long long>(mat1.stride(0)),
      static_cast<long long>(mat1.stride(1)),
      static_cast<long long>(mat1.storage_offset()),
      static_cast<unsigned long long>(bufferFromTensor(mat2).device_address),
      static_cast<long long>(mat2.stride(0)),
      static_cast<long long>(mat2.stride(1)),
      static_cast<long long>(mat2.storage_offset()),
      static_cast<unsigned long long>(bufferFromTensor(out).device_address),
      static_cast<long long>(out.stride(0)),
      static_cast<long long>(out.stride(1)),
      static_cast<long long>(out.storage_offset()));
  if (bias != nullptr) {
    std::fprintf(
        stderr,
        " bias=0x%08llx stride=(%lld) off=%lld",
        static_cast<unsigned long long>(bufferFromTensor(*bias).device_address),
        static_cast<long long>(bias->stride(0)),
        static_cast<long long>(bias->storage_offset()));
  }
  std::fprintf(stderr, "\n");

  printTensor2DRange("A", mat1, 0, m - 1, 0, k - 1);
  printTensor2DRange("B", mat2, 0, k - 1, 0, n - 1);
  printTensor2DRange("C", out, 0, m - 1, 0, n - 1);
  std::fprintf(stderr, "\n");

  std::string read_ranges;
  std::string write_ranges;
  appendRangeSpec(
      read_ranges,
      "A",
      tensorByteAddressForIndex(mat1, mat1.storage_offset()),
      tensorByteAddressForIndex(
          mat1,
          mat1.storage_offset() + (m - 1) * mat1.stride(0) +
              (k - 1) * mat1.stride(1)));
  appendRangeSpec(
      read_ranges,
      "B",
      tensorByteAddressForIndex(mat2, mat2.storage_offset()),
      tensorByteAddressForIndex(
          mat2,
          mat2.storage_offset() + (k - 1) * mat2.stride(0) +
              (n - 1) * mat2.stride(1)));
  appendRangeSpec(
      write_ranges,
      "C",
      tensorByteAddressForIndex(out, out.storage_offset()),
      tensorByteAddressForIndex(
          out,
          out.storage_offset() + (m - 1) * out.stride(0) +
              (n - 1) * out.stride(1)));

  if (bias != nullptr) {
    appendRangeSpec(
        read_ranges,
        "bias",
        tensorByteAddressForIndex(*bias, bias->storage_offset()),
        tensorByteAddressForIndex(
            *bias,
            bias->storage_offset() + (bias->numel() - 1) * bias->stride(0)));
  }

  if (n % 3 == 0) {
    const int64_t chunk = n / 3;
    printTensor2DRange("Bq", mat2, 0, k - 1, 0, chunk - 1);
    printTensor2DRange("Bk", mat2, 0, k - 1, chunk, 2 * chunk - 1);
    printTensor2DRange("Bv", mat2, 0, k - 1, 2 * chunk, n - 1);
    printTensor2DRange("Cq", out, 0, m - 1, 0, chunk - 1);
    printTensor2DRange("Ck", out, 0, m - 1, chunk, 2 * chunk - 1);
    printTensor2DRange("Cv", out, 0, m - 1, 2 * chunk, n - 1);
    std::fprintf(stderr, "\n");

    appendRangeSpec(
        read_ranges,
        "Bq",
        tensorByteAddressForIndex(mat2, mat2.storage_offset()),
        tensorByteAddressForIndex(
            mat2,
            mat2.storage_offset() + (k - 1) * mat2.stride(0) +
                (chunk - 1) * mat2.stride(1)));
    appendRangeSpec(
        read_ranges,
        "Bk",
        tensorByteAddressForIndex(
            mat2,
            mat2.storage_offset() + chunk * mat2.stride(1)),
        tensorByteAddressForIndex(
            mat2,
            mat2.storage_offset() + (k - 1) * mat2.stride(0) +
                (2 * chunk - 1) * mat2.stride(1)));
    appendRangeSpec(
        read_ranges,
        "Bv",
        tensorByteAddressForIndex(
            mat2,
            mat2.storage_offset() + 2 * chunk * mat2.stride(1)),
        tensorByteAddressForIndex(
            mat2,
            mat2.storage_offset() + (k - 1) * mat2.stride(0) +
                (n - 1) * mat2.stride(1)));
    appendRangeSpec(
        write_ranges,
        "Cq",
        tensorByteAddressForIndex(out, out.storage_offset()),
        tensorByteAddressForIndex(
            out,
            out.storage_offset() + (m - 1) * out.stride(0) +
                (chunk - 1) * out.stride(1)));
    appendRangeSpec(
        write_ranges,
        "Ck",
        tensorByteAddressForIndex(
            out,
            out.storage_offset() + chunk * out.stride(1)),
        tensorByteAddressForIndex(
            out,
            out.storage_offset() + (m - 1) * out.stride(0) +
                (2 * chunk - 1) * out.stride(1)));
    appendRangeSpec(
        write_ranges,
        "Cv",
        tensorByteAddressForIndex(
            out,
            out.storage_offset() + 2 * chunk * out.stride(1)),
        tensorByteAddressForIndex(
            out,
            out.storage_offset() + (m - 1) * out.stride(0) +
                (n - 1) * out.stride(1)));
  }

  ::setenv("VENTUS_RTL_TRACE_GEMM_READ_RANGES", read_ranges.c_str(), 1);
  ::setenv("VENTUS_RTL_TRACE_GEMM_WRITE_RANGES", write_ranges.c_str(), 1);
}

uint64_t mmaGlobalThreads(int64_t tile_count, const char* kernel_name) {
  TORCH_CHECK(
      tile_count > 0,
      "Ventus ",
      kernel_name,
      " requires at least one tile");
  const uint64_t tiles = static_cast<uint64_t>(tile_count);
  const uint64_t global_threads = tiles * static_cast<uint64_t>(kWarpThreads);
  TORCH_CHECK(
      global_threads / static_cast<uint64_t>(kWarpThreads) == tiles,
      "Ventus ",
      kernel_name,
      " global thread count overflow for tile_count=",
      tile_count);
  return global_threads;
}

std::string metadataErrorMessage(const char* kernel_name) {
  return std::string("Ventus ") + kernel_name +
      " metadata buffer payload was not found in .data file";
}

void launchStridedMmaKernelCommon(
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const at::Tensor* bias,
    at::Tensor& out,
    const char* op_name,
    const char* kernel_name) {
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus,
      "Ventus ",
      kernel_name,
      " expected output on Ventus but got ",
      out.device());
  TORCH_CHECK(
      out.dim() == 2,
      "Ventus ",
      kernel_name,
      " expected 2D output but got dim=",
      out.dim());
  TORCH_CHECK(
      out.numel() > 0 &&
          out.is_non_overlapping_and_dense() &&
          hasPositiveStrides(out),
      "Ventus ",
      kernel_name,
      " requires a non-overlapping dense output tensor with positive strides");

  const int64_t m = mat1.size(0);
  const int64_t k = mat1.size(1);
  const int64_t n = mat2.size(1);

  TORCH_CHECK(
      mat2.size(0) == k,
      "Ventus ",
      kernel_name,
      " dimension mismatch: mat1.size(1)=",
      k,
      " but mat2.size(0)=",
      mat2.size(0));
  TORCH_CHECK(
      out.size(0) == m && out.size(1) == n,
      "Ventus ",
      kernel_name,
      " output shape mismatch: expected [",
      m,
      ", ",
      n,
      "] but got ",
      out.sizes());

  if (bias != nullptr) {
    TORCH_CHECK(
        bias->numel() == n,
        "Ventus ",
        kernel_name,
        " bias length mismatch: expected ",
        n,
        " elements but got ",
        bias->numel());
  }

  const int64_t m_tiles = ceilDiv(m, kMmaTileM);
  const int64_t n_tiles = ceilDiv(n, kMmaTileN);
  const int64_t tile_count = m_tiles * n_tiles;

  maybeTraceTf32Launch(mat1, mat2, bias, out, kernel_name, m, n, k, m_tiles, n_tiles);

  std::vector<uint32_t> arg_words = {
      checkedDeviceAddress(mat1, "mat1"),
      checkedDeviceAddress(mat2, "mat2"),
      bias != nullptr ? checkedDeviceAddress(*bias, "bias") : 0u,
      checkedDeviceAddress(out, "out"),
      checkedU32(m, "m"),
      checkedU32(n, "n"),
      checkedU32(k, "k"),
      checkedU32(mat1.stride(0), "mat1_stride0"),
      checkedU32(mat1.stride(1), "mat1_stride1"),
      checkedU32(mat1.storage_offset(), "mat1_offset"),
      checkedU32(mat2.stride(0), "mat2_stride0"),
      checkedU32(mat2.stride(1), "mat2_stride1"),
      checkedU32(mat2.storage_offset(), "mat2_offset"),
      checkedU32(out.stride(0), "out_stride0"),
      checkedU32(out.stride(1), "out_stride1"),
      checkedU32(out.storage_offset(), "out_offset"),
      bias != nullptr ? checkedU32(bias->stride(0), "bias_stride0") : 0u,
      bias != nullptr ? checkedU32(bias->storage_offset(), "bias_offset") : 0u,
      static_cast<uint32_t>(bias != nullptr ? 1 : 0),
  };

  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot(op_name).mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked(op_name);
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  const auto error_message = metadataErrorMessage(kernel_name);
  launchFlatKernelCommon(
      resolved_artifacts,
      artifact,
      artifact_words,
      arg_words,
      mmaGlobalThreads(tile_count, kernel_name),
      error_message.c_str(),
      kernel_name);
}

bool canUseFp16GemmInputs(
    const at::Tensor& mat1,
    const at::Tensor& mat2) {
  if (!isSupportedStridedTensor(mat1, 2, c10::ScalarType::Half) ||
      !isSupportedStridedTensor(mat2, 2, c10::ScalarType::Half)) {
    return false;
  }
  if (mat1.size(1) != mat2.size(0)) {
    return false;
  }
  return mat1.size(0) > 0 && mat2.size(1) > 0;
}

bool canUseBf16GemmInputs(
    const at::Tensor& mat1,
    const at::Tensor& mat2) {
  if (!isSupportedStridedTensor(mat1, 2, c10::ScalarType::BFloat16) ||
      !isSupportedStridedTensor(mat2, 2, c10::ScalarType::BFloat16)) {
    return false;
  }
  if (mat1.size(1) != mat2.size(0)) {
    return false;
  }
  return mat1.size(0) > 0 && mat2.size(1) > 0;
}

bool canUseTf32GemmInputs(
    const at::Tensor& mat1,
    const at::Tensor& mat2) {
  if (!isSupportedStridedTensor(mat1, 2, c10::ScalarType::Float) ||
      !isSupportedStridedTensor(mat2, 2, c10::ScalarType::Float)) {
    return false;
  }
  if (mat1.size(1) != mat2.size(0)) {
    return false;
  }
  return mat1.size(0) > 0 && mat2.size(1) > 0;
}

} // namespace

bool canUseAddmmMmaKernel(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const c10::Scalar& beta,
    const c10::Scalar& alpha) {
  return isSupportedStridedTensor(self, 1, c10::ScalarType::Half) &&
      canUseFp16GemmInputs(mat1, mat2) &&
      self.numel() == mat2.size(1) &&
      beta.to<float>() == 1.0f &&
      alpha.to<float>() == 1.0f;
}

void launchAddmmMma(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    at::Tensor& out,
    const c10::Scalar& beta,
    const c10::Scalar& alpha) {
  TORCH_CHECK(
      canUseAddmmMmaKernel(self, mat1, mat2, beta, alpha),
      "Ventus runtime addmm MMA FP16 kernel requirements are not satisfied");
  TORCH_CHECK(
      out.scalar_type() == c10::ScalarType::Half,
      "Ventus addmm MMA FP16 expects half output but got ",
      out.scalar_type());
  launchStridedMmaKernelCommon(
      mat1,
      mat2,
      &self,
      out,
      "addmm_mma_f16",
      "addmm_mma_f16");
}

bool canUseMmMmaKernel(
    const at::Tensor& mat1,
    const at::Tensor& mat2) {
  return canUseFp16GemmInputs(mat1, mat2);
}

void launchMmMma(
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    at::Tensor& out) {
  TORCH_CHECK(
      canUseMmMmaKernel(mat1, mat2),
      "Ventus runtime mm MMA FP16 kernel requirements are not satisfied");
  TORCH_CHECK(
      out.scalar_type() == c10::ScalarType::Half,
      "Ventus mm MMA FP16 expects half output but got ",
      out.scalar_type());
  launchStridedMmaKernelCommon(
      mat1,
      mat2,
      nullptr,
      out,
      "addmm_mma_f16",
      "addmm_mma_f16");
}

bool canUseAddmmMmaBf16Kernel(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const c10::Scalar& beta,
    const c10::Scalar& alpha) {
  return isSupportedStridedTensor(self, 1, c10::ScalarType::BFloat16) &&
      canUseBf16GemmInputs(mat1, mat2) &&
      self.numel() == mat2.size(1) &&
      beta.to<float>() == 1.0f &&
      alpha.to<float>() == 1.0f;
}

void launchAddmmMmaBf16(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    at::Tensor& out,
    const c10::Scalar& beta,
    const c10::Scalar& alpha) {
  TORCH_CHECK(
      canUseAddmmMmaBf16Kernel(self, mat1, mat2, beta, alpha),
      "Ventus runtime addmm MMA BF16 kernel requirements are not satisfied");
  TORCH_CHECK(
      out.scalar_type() == c10::ScalarType::BFloat16,
      "Ventus addmm MMA BF16 expects bfloat16 output but got ",
      out.scalar_type());
  launchStridedMmaKernelCommon(
      mat1,
      mat2,
      &self,
      out,
      "addmm_mma_bf16",
      "addmm_mma_bf16");
}

bool canUseMmMmaBf16Kernel(
    const at::Tensor& mat1,
    const at::Tensor& mat2) {
  return canUseBf16GemmInputs(mat1, mat2);
}

void launchMmMmaBf16(
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    at::Tensor& out) {
  TORCH_CHECK(
      canUseMmMmaBf16Kernel(mat1, mat2),
      "Ventus runtime mm MMA BF16 kernel requirements are not satisfied");
  TORCH_CHECK(
      out.scalar_type() == c10::ScalarType::BFloat16,
      "Ventus mm MMA BF16 expects bfloat16 output but got ",
      out.scalar_type());
  launchStridedMmaKernelCommon(
      mat1,
      mat2,
      nullptr,
      out,
      "addmm_mma_bf16",
      "addmm_mma_bf16");
}

bool canUseMmMmaTf32Kernel(
    const at::Tensor& mat1,
    const at::Tensor& mat2) {
  return canUseTf32GemmInputs(mat1, mat2);
}

bool canUseAddmmMmaTf32Kernel(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const c10::Scalar& beta,
    const c10::Scalar& alpha) {
  return isSupportedStridedTensor(self, 1, c10::ScalarType::Float) &&
      canUseTf32GemmInputs(mat1, mat2) &&
      self.numel() == mat2.size(1) &&
      beta.to<float>() == 1.0f &&
      alpha.to<float>() == 1.0f;
}

void launchMmMmaTf32(
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    at::Tensor& out) {
  TORCH_CHECK(
      canUseMmMmaTf32Kernel(mat1, mat2),
      "Ventus runtime mm TF32 MMA kernel requirements are not satisfied");
  TORCH_CHECK(
      out.scalar_type() == c10::ScalarType::Float,
      "Ventus mm TF32 expects float output but got ",
      out.scalar_type());
  launchStridedMmaKernelCommon(
      mat1,
      mat2,
      nullptr,
      out,
      "gemm_tf32",
      "gemm_tf32");
}

void launchAddmmMmaTf32(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    at::Tensor& out,
    const c10::Scalar& beta,
    const c10::Scalar& alpha) {
  TORCH_CHECK(
      canUseAddmmMmaTf32Kernel(self, mat1, mat2, beta, alpha),
      "Ventus runtime addmm TF32 MMA kernel requirements are not satisfied");
  TORCH_CHECK(
      out.scalar_type() == c10::ScalarType::Float,
      "Ventus addmm TF32 expects float output but got ",
      out.scalar_type());
  launchStridedMmaKernelCommon(
      mat1,
      mat2,
      &self,
      out,
      "gemm_tf32",
      "gemm_tf32");
}

} // namespace at::ventus::runtime
