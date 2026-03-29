#include <ATen/ventus/ventus_runtime_internal.h>
#include <ATen/ventus/VentusRuntime.h>
#include <ATen/Tensor.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>

#include <c10/util/Exception.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace at::ventus::runtime {
namespace {

enum class GemmKind {
  Mm,
  Addmm,
  Bmm,
};

struct GemmRequest {
  GemmKind kind;
  const at::Tensor* mat1;
  const at::Tensor* mat2;
  const at::Tensor* out;
  const at::Tensor* bias;
  int64_t batch_count;
  int64_t m;
  int64_t n;
  int64_t k;
  float beta;
  float alpha;
};

enum class PlainGemmOperandLayout {
  Unsupported,
  Contiguous,
  DenseStrided2D,
  DenseStrided3D,
};

struct NormalizedPlainGemmOperand {
  PlainGemmOperandLayout layout = PlainGemmOperandLayout::Unsupported;
  uint64_t base_address = 0;
  uint64_t batch_stride_bytes = 0;
  c10::DataPtr staging;
};

uint32_t floatToWord(float value) {
  uint32_t word = 0;
  std::memcpy(&word, &value, sizeof(word));
  return word;
}

size_t batchByteOffset(const at::Tensor& tensor, int64_t batch_index) {
  return static_cast<size_t>(batch_index * tensor.stride(0) * tensor.element_size());
}

uint16_t floatToHalfBits(float value) {
  uint32_t bits = floatToWord(value);
  uint32_t sign = (bits >> 16) & 0x8000u;
  uint32_t exp = (bits >> 23) & 0xffu;
  uint32_t mant = bits & 0x7fffffu;

  if (exp == 0xffu) {
    if (mant == 0) {
      return static_cast<uint16_t>(sign | 0x7c00u);
    }
    uint32_t payload = mant >> 13;
    return static_cast<uint16_t>(sign | 0x7c00u | (payload ? payload : 1u));
  }

  int32_t half_exp = static_cast<int32_t>(exp) - 127 + 15;
  if (half_exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7c00u);
  }

  if (half_exp <= 0) {
    if (half_exp < -10) {
      return static_cast<uint16_t>(sign);
    }
    mant |= 0x800000u;
    uint32_t shift = static_cast<uint32_t>(14 - half_exp);
    uint32_t rounded = mant >> shift;
    uint32_t rem = mant & ((1u << shift) - 1u);
    uint32_t halfway = 1u << (shift - 1u);
    if (rem > halfway || (rem == halfway && (rounded & 1u))) {
      ++rounded;
    }
    return static_cast<uint16_t>(sign | rounded);
  }

  uint32_t rounded = (static_cast<uint32_t>(half_exp) << 10) | (mant >> 13);
  uint32_t rem = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (rounded & 1u))) {
    ++rounded;
  }
  return static_cast<uint16_t>(sign | rounded);
}

uint32_t packF16x2(float lo, float hi) {
  return static_cast<uint32_t>(floatToHalfBits(lo)) |
      (static_cast<uint32_t>(floatToHalfBits(hi)) << 16);
}

constexpr int kWarpThreads = 32;
constexpr int kMmaTileM = 16;
constexpr int kMmaTileN = 16;
constexpr int kMmaTileK = 16;
constexpr int kMmaTf32TileK = 8;
constexpr int kARegsPerThread = 4;
constexpr int kBRegsPerThread = 4;
constexpr int kCDRegsPerThread = 8;

struct MmaTileLaunchGeometry {
  uint64_t global_threads = 0;
  uint64_t local_threads = 0;
  uint64_t workgroup_count = 0;
};

size_t alignUp(size_t value, size_t alignment) {
  return ((value + alignment - 1) / alignment) * alignment;
}

size_t aTileWords() { return kWarpThreads * kARegsPerThread; }
size_t bTileWords() { return kWarpThreads * kBRegsPerThread; }
size_t cdTileScalars() { return kWarpThreads * kCDRegsPerThread; }

MmaTileLaunchGeometry mmaTileLaunchGeometry(
    size_t tile_count,
    uint64_t wf_size,
    uint64_t wg_size) {
  const uint64_t local_threads = wf_size * wg_size;
  TORCH_CHECK(
      wf_size == static_cast<uint64_t>(kWarpThreads),
      "Ventus MMA GEMM kernels expect wf_size=",
      kWarpThreads,
      " but got ",
      wf_size);
  TORCH_CHECK(
      local_threads >= static_cast<uint64_t>(kWarpThreads) &&
          (local_threads % static_cast<uint64_t>(kWarpThreads)) == 0,
      "Ventus MMA GEMM kernels require local_threads to be a multiple of ",
      kWarpThreads,
      ", got ",
      local_threads);
  const uint64_t global_threads =
      static_cast<uint64_t>(tile_count) * static_cast<uint64_t>(kWarpThreads);
  return {
      global_threads,
      local_threads,
      (global_threads + local_threads - 1) / local_threads,
  };
}

void patchMmaTileLaunchMetadata(
    std::vector<uint32_t>& metadata_words,
    uint64_t arg_buffer_address,
    const MmaTileLaunchGeometry& geometry) {
  metadata_words[1] = static_cast<uint32_t>(arg_buffer_address);
  if (metadata_words.size() > 3) {
    metadata_words[3] = static_cast<uint32_t>(geometry.global_threads);
  }
  if (metadata_words.size() > 6) {
    metadata_words[6] = static_cast<uint32_t>(geometry.local_threads);
  }
  if (metadata_words.size() > 12) metadata_words[12] = 0;
  if (metadata_words.size() > 13) metadata_words[13] = 0;
}

std::vector<uint32_t> packATileRowMajorFp16(
    const float* mat,
    int rows,
    int cols,
    int row_base,
    int col_base) {
  std::vector<uint32_t> out(aTileWords());
  for (int reg = 0; reg < kARegsPerThread; ++reg) {
    for (int lane = 0; lane < kWarpThreads; ++lane) {
      int idx0 = reg * 64 + lane * 2;
      int idx1 = idx0 + 1;
      int m0 = idx0 / 16;
      int k0 = idx0 % 16;
      int m1 = idx1 / 16;
      int k1 = idx1 % 16;
      float lo = mat[(row_base + m0) * cols + (col_base + k0)];
      float hi = mat[(row_base + m1) * cols + (col_base + k1)];
      out[lane * kARegsPerThread + reg] = packF16x2(lo, hi);
    }
  }
  return out;
}

std::vector<uint32_t> packBTileColMajorFp16(
    const float* mat,
    int rows,
    int cols,
    int row_base,
    int col_base) {
  std::vector<uint32_t> out(bTileWords());
  for (int reg = 0; reg < kBRegsPerThread; ++reg) {
    for (int lane = 0; lane < kWarpThreads; ++lane) {
      int idx0 = reg * 64 + lane * 2;
      int idx1 = idx0 + 1;
      int k0 = idx0 / 16;
      int n0 = idx0 % 16;
      int k1 = idx1 / 16;
      int n1 = idx1 % 16;
      float lo = mat[(row_base + k0) * cols + (col_base + n0)];
      float hi = mat[(row_base + k1) * cols + (col_base + n1)];
      out[lane * kBRegsPerThread + reg] = packF16x2(lo, hi);
    }
  }
  return out;
}

void unpackCTileFp32(
    const float* tile,
    float* mat,
    int cols,
    int row_base,
    int col_base,
    int valid_rows,
    int valid_cols) {
  for (int reg = 0; reg < kCDRegsPerThread; ++reg) {
    for (int lane = 0; lane < kWarpThreads; ++lane) {
      int idx = reg * kWarpThreads + lane;
      int m = idx / 16;
      int n = idx % 16;
      if (m < valid_rows && n < valid_cols) {
        mat[(row_base + m) * cols + (col_base + n)] =
            tile[lane * kCDRegsPerThread + reg];
      }
    }
  }
}

// TF32 tile packing: one fp32 value per register (no fp16 pair packing).
// Follows the same register layout as the benchmark: idx = reg*32 + lane.
// Hardware internally truncates fp32 to TF32 precision.

std::vector<uint32_t> packATileRowMajorTf32(
    const float* mat,
    int /*rows*/,
    int cols,
    int row_base,
    int col_base) {
  std::vector<uint32_t> out(aTileWords(), 0);
  for (int reg = 0; reg < kARegsPerThread; ++reg) {
    for (int lane = 0; lane < kWarpThreads; ++lane) {
      int idx = reg * kWarpThreads + lane;
      int m = idx / kMmaTf32TileK;
      int k = idx % kMmaTf32TileK;
      float val = mat[(row_base + m) * cols + (col_base + k)];
      out[lane * kARegsPerThread + reg] = floatToWord(val);
    }
  }
  return out;
}

std::vector<uint32_t> packBTileColMajorTf32(
    const float* mat,
    int /*rows*/,
    int cols,
    int row_base,
    int col_base) {
  std::vector<uint32_t> out(bTileWords(), 0);
  for (int reg = 0; reg < kBRegsPerThread; ++reg) {
    for (int lane = 0; lane < kWarpThreads; ++lane) {
      int idx = reg * kWarpThreads + lane;
      int k = idx / kMmaTileN;
      int n = idx % kMmaTileN;
      float val = mat[(row_base + k) * cols + (col_base + n)];
      out[lane * kBRegsPerThread + reg] = floatToWord(val);
    }
  }
  return out;
}

PlainGemmOperandLayout classifyPlainGemmOperandLayout(
    const at::Tensor* tensor,
    GemmKind kind) {
  if (!tensor || !isMaterializableStridedVentusFloatTensor(*tensor)) {
    return PlainGemmOperandLayout::Unsupported;
  }
  if (tensor->is_contiguous() && tensor->storage_offset() == 0) {
    return PlainGemmOperandLayout::Contiguous;
  }
  if ((kind == GemmKind::Mm || kind == GemmKind::Addmm) && tensor->dim() == 2) {
    return PlainGemmOperandLayout::DenseStrided2D;
  }
  if (kind == GemmKind::Bmm && tensor->dim() == 3) {
    return PlainGemmOperandLayout::DenseStrided3D;
  }
  return PlainGemmOperandLayout::Unsupported;
}

bool canUsePlainGemmRequest(const GemmRequest& request) {
  if (!request.mat1 || !request.mat2 || !request.out) {
    return false;
  }
  const auto mat1_layout = classifyPlainGemmOperandLayout(request.mat1, request.kind);
  const auto mat2_layout = classifyPlainGemmOperandLayout(request.mat2, request.kind);
  if (mat1_layout == PlainGemmOperandLayout::Unsupported ||
      mat2_layout == PlainGemmOperandLayout::Unsupported ||
      !isDenseContiguousVentusFloatTensor(*request.out)) {
    return false;
  }
  if (request.bias != nullptr) {
    if (!isDenseContiguousVentusFloatTensor(*request.bias) ||
        request.bias->dim() != 1 ||
        request.bias->numel() != request.n) {
      return false;
    }
  }
  if (request.batch_count <= 0 || request.m <= 0 || request.n <= 0 || request.k <= 0) {
    return false;
  }
  return true;
}

NormalizedPlainGemmOperand normalizePlainGemmOperand(
    const at::Tensor& tensor,
    GemmKind kind,
    int64_t batch_count,
    int64_t rows,
    int64_t cols) {
  const auto layout = classifyPlainGemmOperandLayout(&tensor, kind);
  TORCH_CHECK(
      layout != PlainGemmOperandLayout::Unsupported,
      "Ventus runtime GEMM operand layout is not supported");

  NormalizedPlainGemmOperand normalized;
  normalized.layout = layout;
  switch (layout) {
    case PlainGemmOperandLayout::Contiguous: {
      normalized.base_address = bufferFromTensor(tensor).device_address;
      normalized.batch_stride_bytes =
          batch_count > 1 ? batchByteOffset(tensor, 1) : 0;
      break;
    }
    case PlainGemmOperandLayout::DenseStrided2D: {
      TORCH_CHECK(
          batch_count == 1,
          "Ventus runtime 2D GEMM operand normalization expects batch_count=1");
      TORCH_CHECK(
          tensor.size(0) == rows && tensor.size(1) == cols,
          "Ventus runtime 2D GEMM operand shape mismatch during normalization");
      normalized.staging = materializeDense2DTensorToContiguousVentus(tensor);
      normalized.base_address = bufferFromDataPtr(normalized.staging).device_address;
      normalized.batch_stride_bytes = 0;
      break;
    }
    case PlainGemmOperandLayout::DenseStrided3D: {
      TORCH_CHECK(
          tensor.size(0) == batch_count && tensor.size(1) == rows &&
              tensor.size(2) == cols,
          "Ventus runtime 3D GEMM operand shape mismatch during normalization");
      normalized.staging = materializeDense3DTensorToContiguousVentus(tensor);
      normalized.base_address = bufferFromDataPtr(normalized.staging).device_address;
      normalized.batch_stride_bytes = static_cast<uint64_t>(
          rows * cols * static_cast<int64_t>(sizeof(float)));
      break;
    }
    case PlainGemmOperandLayout::Unsupported:
      break;
  }
  return normalized;
}

void launchPlainGemmKernelWithArtifact(
    const ResolvedKernelArtifacts& resolved_artifacts,
    const ArtifactLaunchInfo& artifact,
    const std::vector<uint32_t>& artifact_words,
    uint64_t bias_address,
    uint64_t mat1_address,
    uint64_t mat2_address,
    uint64_t out_address,
    int64_t m,
    int64_t k,
    int64_t n,
    float beta,
    float alpha) {
  const auto [wf_size, wg_size] = effectiveVecAddConfig(artifact);
  validateAddProfileConsistency(resolved_artifacts, artifact, wf_size, wg_size);
  const uint64_t local_threads = wf_size * wg_size;
  const uint64_t total_output = static_cast<uint64_t>(m * n);

  auto arg_data_ptr = allocateDataPtr(9 * sizeof(uint32_t), 0);
  auto metadata_data_ptr = allocateDataPtr(
      bufferSizeForBase(artifact, artifact.metadata_base_address), 0);
  auto pds_data_ptr = allocateDataPtr(
      bufferAllocSizeForBase(artifact, artifact.pds_base_address), 0);

  uint32_t arg_words[9] = {
      static_cast<uint32_t>(bias_address),
      static_cast<uint32_t>(mat1_address),
      static_cast<uint32_t>(mat2_address),
      static_cast<uint32_t>(out_address),
      static_cast<uint32_t>(m),
      static_cast<uint32_t>(k),
      static_cast<uint32_t>(n),
      floatToWord(beta),
      floatToWord(alpha),
  };
  copyH2D(bufferFromDataPtr(arg_data_ptr), arg_words, sizeof(arg_words));

  std::vector<uint32_t> metadata_words;
  {
    size_t cursor = 0;
    for (size_t i = 0; i < artifact.num_buffer; ++i) {
      const size_t words = static_cast<size_t>(artifact.buffer_sizes[i] / 4);
      if (artifact.buffer_bases[i] == artifact.metadata_base_address) {
        metadata_words.assign(
            artifact_words.begin() + cursor,
            artifact_words.begin() + cursor + words);
        break;
      }
      cursor += words;
    }
  }
  TORCH_CHECK(
      !metadata_words.empty(),
      "Ventus GEMM metadata buffer payload was not found in .data file");
  metadata_words[1] =
      static_cast<uint32_t>(bufferFromDataPtr(arg_data_ptr).device_address);
  if (metadata_words.size() > 3) {
    metadata_words[3] = static_cast<uint32_t>(total_output);
  }
  if (metadata_words.size() > 6) {
    metadata_words[6] = static_cast<uint32_t>(local_threads);
  }
  if (metadata_words.size() > 12) metadata_words[12] = 0;
  if (metadata_words.size() > 13) metadata_words[13] = 0;
  copyH2D(
      bufferFromDataPtr(metadata_data_ptr),
      metadata_words.data(),
      metadata_words.size() * sizeof(uint32_t));

  VentusLaunchDesc desc{};
  desc.kernel_id = artifact.kernel_id;
  desc.kernel_size = {
      (total_output + local_threads - 1) / local_threads,
      1,
      1,
  };
  desc.wf_size = wf_size;
  desc.wg_size = wg_size;
  desc.metadata_base_address =
      bufferFromDataPtr(metadata_data_ptr).device_address;
  desc.lds_size = artifact.lds_size;
  desc.pds_size = artifact.pds_size;
  desc.sgpr_usage = artifact.sgpr_usage;
  desc.vgpr_usage = artifact.vgpr_usage;
  desc.pds_base_address = bufferFromDataPtr(pds_data_ptr).device_address;
  desc.kernel_name = "gemm";
  launchKernel(desc);
  wait();
}

void launchPlainGemmRequest(const GemmRequest& request) {
  TORCH_CHECK(
      canUsePlainGemmRequest(request),
      "Ventus runtime GEMM kernel requirements are not satisfied");
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("addmm").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("addmm");
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);

  c10::DataPtr zero_bias_data_ptr;
  const VentusBuffer* zero_bias_buffer = nullptr;
  if (request.bias == nullptr) {
    zero_bias_data_ptr =
        allocateDataPtr(static_cast<size_t>(request.n) * sizeof(float), 0);
    std::vector<float> zeros(static_cast<size_t>(request.n), 0.0f);
    copyH2D(
        bufferFromDataPtr(zero_bias_data_ptr),
        zeros.data(),
        zeros.size() * sizeof(float));
    zero_bias_buffer = &bufferFromDataPtr(zero_bias_data_ptr);
  }

  const auto out_buffer = bufferFromTensor(*request.out);
  const uint64_t bias_base_address =
      request.bias ? bufferFromTensor(*request.bias).device_address
                   : zero_bias_buffer->device_address;
  const auto normalized_mat1 = normalizePlainGemmOperand(
      *request.mat1, request.kind, request.batch_count, request.m, request.k);
  const auto normalized_mat2 = normalizePlainGemmOperand(
      *request.mat2, request.kind, request.batch_count, request.k, request.n);

  for (int64_t batch_index = 0; batch_index < request.batch_count; ++batch_index) {
    const uint64_t mat1_address =
        normalized_mat1.base_address +
        normalized_mat1.batch_stride_bytes * static_cast<uint64_t>(batch_index);
    const uint64_t mat2_address =
        normalized_mat2.base_address +
        normalized_mat2.batch_stride_bytes * static_cast<uint64_t>(batch_index);
    const uint64_t out_address =
        out_buffer.device_address + batchByteOffset(*request.out, batch_index);
    launchPlainGemmKernelWithArtifact(
        resolved_artifacts,
        artifact,
        artifact_words,
        bias_base_address,
        mat1_address,
        mat2_address,
        out_address,
        request.m,
        request.k,
        request.n,
        request.beta,
        request.alpha);
  }
}

} // namespace

bool isDenseContiguousVentusFloatTensor(const at::Tensor& tensor) {
  return tensor.device().type() == c10::DeviceType::Ventus &&
      tensor.scalar_type() == c10::ScalarType::Float &&
      tensor.is_contiguous() &&
      tensor.storage_offset() == 0;
}

bool isMaterializableStridedVentusFloatTensor(const at::Tensor& tensor) {
  if (tensor.device().type() != c10::DeviceType::Ventus ||
      tensor.scalar_type() != c10::ScalarType::Float ||
      tensor.dim() == 0) {
    return false;
  }
  for (int64_t dim = 0; dim < tensor.dim(); ++dim) {
    if (tensor.size(dim) <= 0 || tensor.stride(dim) < 0) {
      return false;
    }
  }

  std::vector<int64_t> dims(tensor.dim());
  for (int64_t dim = 0; dim < tensor.dim(); ++dim) {
    dims[dim] = dim;
  }
  std::sort(
      dims.begin(),
      dims.end(),
      [&tensor](int64_t lhs, int64_t rhs) {
        return tensor.stride(lhs) < tensor.stride(rhs);
      });

  int64_t required_stride = 1;
  for (const auto dim : dims) {
    const auto size = tensor.size(dim);
    const auto stride = tensor.stride(dim);
    if (stride < required_stride) {
      return false;
    }
    required_stride *= size;
  }

  const int64_t storage_numel =
      static_cast<int64_t>(tensor.storage().nbytes() / sizeof(float));
  int64_t max_index = tensor.storage_offset();
  for (int64_t dim = 0; dim < tensor.dim(); ++dim) {
    max_index += (tensor.size(dim) - 1) * tensor.stride(dim);
  }
  return tensor.storage_offset() >= 0 && max_index < storage_numel;
}

c10::DataPtr materializeDense2DTensorToContiguousVentus(const at::Tensor& tensor) {
  TORCH_CHECK(
      isMaterializableStridedVentusFloatTensor(tensor) && tensor.dim() == 2,
      "Ventus runtime expected a materializable 2D tensor");
  const int64_t rows = tensor.size(0);
  const int64_t cols = tensor.size(1);
  const auto source_buffer = bufferFromTensor(tensor);
  const size_t storage_numel = tensor.storage().nbytes() / sizeof(float);
  std::vector<float> raw(storage_numel);
  copyD2H(raw.data(), source_buffer, storage_numel * sizeof(float));

  const size_t numel = static_cast<size_t>(rows * cols);
  std::vector<float> contiguous(numel);
  const auto strides = tensor.strides();
  const auto storage_offset = tensor.storage_offset();
  for (int64_t row = 0; row < rows; ++row) {
    for (int64_t col = 0; col < cols; ++col) {
      contiguous[static_cast<size_t>(row * cols + col)] =
          raw[static_cast<size_t>(
              storage_offset + row * strides[0] + col * strides[1])];
    }
  }

  auto data_ptr = allocateDataPtr(numel * sizeof(float), 0);
  copyH2D(
      bufferFromDataPtr(data_ptr),
      contiguous.data(),
      contiguous.size() * sizeof(float));
  return data_ptr;
}

c10::DataPtr materializeDense3DTensorToContiguousVentus(const at::Tensor& tensor) {
  TORCH_CHECK(
      isMaterializableStridedVentusFloatTensor(tensor) && tensor.dim() == 3,
      "Ventus runtime expected a materializable 3D tensor");
  const int64_t batch = tensor.size(0);
  const int64_t rows = tensor.size(1);
  const int64_t cols = tensor.size(2);
  const auto source_buffer = bufferFromTensor(tensor);
  const size_t storage_numel = tensor.storage().nbytes() / sizeof(float);
  std::vector<float> raw(storage_numel);
  copyD2H(raw.data(), source_buffer, storage_numel * sizeof(float));

  const size_t numel = static_cast<size_t>(batch * rows * cols);
  std::vector<float> contiguous(numel);
  const auto strides = tensor.strides();
  const auto storage_offset = tensor.storage_offset();
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t row = 0; row < rows; ++row) {
      for (int64_t col = 0; col < cols; ++col) {
        contiguous[static_cast<size_t>((b * rows + row) * cols + col)] =
            raw[static_cast<size_t>(
                storage_offset + b * strides[0] + row * strides[1] + col * strides[2])];
      }
    }
  }

  auto data_ptr = allocateDataPtr(numel * sizeof(float), 0);
  copyH2D(
      bufferFromDataPtr(data_ptr),
      contiguous.data(),
      contiguous.size() * sizeof(float));
  return data_ptr;
}

bool canUseMmKernel(
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const at::Tensor& out) {
  if (mat1.dim() != 2 || mat2.dim() != 2 || out.dim() != 2) {
    return false;
  }
  if (mat1.size(1) != mat2.size(0)) {
    return false;
  }
  if (out.size(0) != mat1.size(0) || out.size(1) != mat2.size(1)) {
    return false;
  }
  GemmRequest request{
      GemmKind::Mm, &mat1, &mat2, &out, nullptr,
      1, mat1.size(0), mat2.size(1), mat1.size(1), 0.0f, 1.0f,
  };
  return canUsePlainGemmRequest(request);
}

bool canUseAddmmKernel(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const at::Tensor& out,
    const c10::Scalar& beta,
    const c10::Scalar& alpha) {
  if (self.dim() != 1 || mat1.dim() != 2 || mat2.dim() != 2 || out.dim() != 2) {
    return false;
  }
  if (mat1.size(1) != mat2.size(0) || self.numel() != mat2.size(1)) {
    return false;
  }
  if (out.size(0) != mat1.size(0) || out.size(1) != mat2.size(1)) {
    return false;
  }
  GemmRequest request{
      GemmKind::Addmm, &mat1, &mat2, &out, &self,
      1, mat1.size(0), mat2.size(1), mat1.size(1),
      beta.to<float>(), alpha.to<float>(),
  };
  return canUsePlainGemmRequest(request);
}

bool canUseAddmmMmaKernel(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const c10::Scalar& beta,
    const c10::Scalar& alpha) {
  if (self.device().type() != c10::DeviceType::Ventus ||
      mat1.device().type() != c10::DeviceType::Ventus ||
      mat2.device().type() != c10::DeviceType::Ventus) {
    return false;
  }
  if (self.scalar_type() != c10::ScalarType::Half ||
      mat1.scalar_type() != c10::ScalarType::Half ||
      mat2.scalar_type() != c10::ScalarType::Half) {
    return false;
  }
  if (self.dim() != 1 || mat1.dim() != 2 || mat2.dim() != 2) {
    return false;
  }
  if (!self.is_contiguous() || !mat1.is_contiguous() || !mat2.is_contiguous()) {
    return false;
  }
  if (self.storage_offset() != 0 || mat1.storage_offset() != 0 ||
      mat2.storage_offset() != 0) {
    return false;
  }
  if (mat1.size(1) != mat2.size(0) || self.numel() != mat2.size(1)) {
    return false;
  }
  if (mat1.size(0) <= 0 || mat1.size(1) <= 0 || mat2.size(1) <= 0) {
    return false;
  }
  if (beta.to<float>() != 1.0f || alpha.to<float>() != 1.0f) {
    return false;
  }
  return true;
}

bool canUseBmmKernel(
    const at::Tensor& batch1,
    const at::Tensor& batch2,
    const at::Tensor& out) {
  if (batch1.dim() != 3 || batch2.dim() != 3 || out.dim() != 3) {
    return false;
  }
  if (batch1.size(0) != batch2.size(0) || out.size(0) != batch1.size(0)) {
    return false;
  }
  if (batch1.size(2) != batch2.size(1)) {
    return false;
  }
  if (out.size(1) != batch1.size(1) || out.size(2) != batch2.size(2)) {
    return false;
  }
  GemmRequest request{
      GemmKind::Bmm, &batch1, &batch2, &out, nullptr,
      batch1.size(0), batch1.size(1), batch2.size(2), batch1.size(2), 0.0f, 1.0f,
  };
  return canUsePlainGemmRequest(request);
}

void launchMm(const at::Tensor& mat1, const at::Tensor& mat2, at::Tensor& out) {
  TORCH_CHECK(
      canUseMmKernel(mat1, mat2, out),
      "Ventus runtime mm kernel requirements are not satisfied");
  GemmRequest request{
      GemmKind::Mm, &mat1, &mat2, &out, nullptr,
      1, mat1.size(0), mat2.size(1), mat1.size(1), 0.0f, 1.0f,
  };
  launchPlainGemmRequest(request);
}

void launchAddmm(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    at::Tensor& out,
    const c10::Scalar& beta,
    const c10::Scalar& alpha) {
  TORCH_CHECK(
      canUseAddmmKernel(self, mat1, mat2, out, beta, alpha),
      "Ventus runtime addmm kernel requirements are not satisfied");
  GemmRequest request{
      GemmKind::Addmm, &mat1, &mat2, &out, &self,
      1, mat1.size(0), mat2.size(1), mat1.size(1),
      beta.to<float>(), alpha.to<float>(),
  };
  launchPlainGemmRequest(request);
}

void launchBmm(const at::Tensor& batch1, const at::Tensor& batch2, at::Tensor& out) {
  TORCH_CHECK(
      canUseBmmKernel(batch1, batch2, out),
      "Ventus runtime bmm kernel requirements are not satisfied");
  GemmRequest request{
      GemmKind::Bmm, &batch1, &batch2, &out, nullptr,
      batch1.size(0), batch1.size(1), batch2.size(2), batch1.size(2), 0.0f, 1.0f,
  };
  launchPlainGemmRequest(request);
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
      "Ventus runtime addmm MMA kernel requirements are not satisfied");

  auto self_cpu = self.cpu().to(at::kFloat).contiguous();
  auto mat1_cpu = mat1.cpu().to(at::kFloat).contiguous();
  auto mat2_cpu = mat2.cpu().to(at::kFloat).contiguous();

  const int64_t m = mat1.size(0);
  const int64_t k = mat1.size(1);
  const int64_t n = mat2.size(1);
  const int64_t padded_m = static_cast<int64_t>(alignUp(static_cast<size_t>(m), kMmaTileM));
  const int64_t padded_k = static_cast<int64_t>(alignUp(static_cast<size_t>(k), kMmaTileK));
  const int64_t padded_n = static_cast<int64_t>(alignUp(static_cast<size_t>(n), kMmaTileN));
  const int64_t m_tiles = padded_m / kMmaTileM;
  const int64_t k_tiles = padded_k / kMmaTileK;
  const int64_t n_tiles = padded_n / kMmaTileN;
  const size_t tile_count = static_cast<size_t>(m_tiles * n_tiles);

  std::vector<float> padded_a(static_cast<size_t>(padded_m * padded_k), 0.0f);
  std::vector<float> padded_b(static_cast<size_t>(padded_k * padded_n), 0.0f);
  std::vector<float> padded_bias(static_cast<size_t>(padded_n), 0.0f);

  std::memcpy(
      padded_bias.data(),
      self_cpu.const_data_ptr<float>(),
      static_cast<size_t>(n) * sizeof(float));

  const float* a_ptr = mat1_cpu.const_data_ptr<float>();
  for (int64_t row = 0; row < m; ++row) {
    std::memcpy(
        padded_a.data() + row * padded_k,
        a_ptr + row * k,
        static_cast<size_t>(k) * sizeof(float));
  }

  const float* b_ptr = mat2_cpu.const_data_ptr<float>();
  for (int64_t row = 0; row < k; ++row) {
    std::memcpy(
        padded_b.data() + row * padded_n,
        b_ptr + row * n,
        static_cast<size_t>(n) * sizeof(float));
  }

  std::vector<uint32_t> packed_a;
  packed_a.reserve(static_cast<size_t>(m_tiles * k_tiles) * aTileWords());
  for (int64_t mt = 0; mt < m_tiles; ++mt) {
    for (int64_t kt = 0; kt < k_tiles; ++kt) {
      auto tile = packATileRowMajorFp16(
          padded_a.data(),
          static_cast<int>(padded_m),
          static_cast<int>(padded_k),
          static_cast<int>(mt * kMmaTileM),
          static_cast<int>(kt * kMmaTileK));
      packed_a.insert(packed_a.end(), tile.begin(), tile.end());
    }
  }

  std::vector<uint32_t> packed_b;
  packed_b.reserve(static_cast<size_t>(n_tiles * k_tiles) * bTileWords());
  for (int64_t nt = 0; nt < n_tiles; ++nt) {
    for (int64_t kt = 0; kt < k_tiles; ++kt) {
      auto tile = packBTileColMajorFp16(
          padded_b.data(),
          static_cast<int>(padded_k),
          static_cast<int>(padded_n),
          static_cast<int>(kt * kMmaTileK),
          static_cast<int>(nt * kMmaTileN));
      packed_b.insert(packed_b.end(), tile.begin(), tile.end());
    }
  }

  std::vector<float> packed_out(tile_count * cdTileScalars(), 0.0f);

  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("addmm_mma").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("addmm_mma");
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  const auto [wf_size, wg_size] = effectiveVecAddConfig(artifact);
  const auto launch_geometry = mmaTileLaunchGeometry(tile_count, wf_size, wg_size);
  validateAddProfileConsistency(resolved_artifacts, artifact, wf_size, wg_size);

  auto packed_a_ptr = allocateDataPtr(packed_a.size() * sizeof(uint32_t), 0);
  auto packed_b_ptr = allocateDataPtr(packed_b.size() * sizeof(uint32_t), 0);
  auto bias_ptr = allocateDataPtr(padded_bias.size() * sizeof(float), 0);
  auto packed_out_ptr = allocateDataPtr(packed_out.size() * sizeof(float), 0);
  auto arg_data_ptr = allocateDataPtr(7 * sizeof(uint32_t), 0);
  auto metadata_data_ptr = allocateDataPtr(
      bufferSizeForBase(artifact, artifact.metadata_base_address), 0);
  auto pds_data_ptr = allocateDataPtr(
      bufferAllocSizeForBase(artifact, artifact.pds_base_address), 0);

  copyH2D(
      bufferFromDataPtr(packed_a_ptr),
      packed_a.data(),
      packed_a.size() * sizeof(uint32_t));
  copyH2D(
      bufferFromDataPtr(packed_b_ptr),
      packed_b.data(),
      packed_b.size() * sizeof(uint32_t));
  copyH2D(
      bufferFromDataPtr(bias_ptr),
      padded_bias.data(),
      padded_bias.size() * sizeof(float));
  copyH2D(
      bufferFromDataPtr(packed_out_ptr),
      packed_out.data(),
      packed_out.size() * sizeof(float));

  uint32_t arg_words_arr[7] = {
      static_cast<uint32_t>(bufferFromDataPtr(packed_a_ptr).device_address),
      static_cast<uint32_t>(bufferFromDataPtr(packed_b_ptr).device_address),
      static_cast<uint32_t>(bufferFromDataPtr(bias_ptr).device_address),
      static_cast<uint32_t>(bufferFromDataPtr(packed_out_ptr).device_address),
      static_cast<uint32_t>(tile_count),
      static_cast<uint32_t>(n_tiles),
      static_cast<uint32_t>(k_tiles),
  };
  copyH2D(bufferFromDataPtr(arg_data_ptr), arg_words_arr, sizeof(arg_words_arr));

  std::vector<uint32_t> metadata_words;
  {
    size_t cursor = 0;
    for (size_t i = 0; i < artifact.num_buffer; ++i) {
      const size_t words = static_cast<size_t>(artifact.buffer_sizes[i] / 4);
      if (artifact.buffer_bases[i] == artifact.metadata_base_address) {
        metadata_words.assign(
            artifact_words.begin() + cursor,
            artifact_words.begin() + cursor + words);
        break;
      }
      cursor += words;
    }
  }
  TORCH_CHECK(
      !metadata_words.empty(),
      "Ventus addmm_mma metadata buffer payload was not found in .data file");
  patchMmaTileLaunchMetadata(
      metadata_words,
      bufferFromDataPtr(arg_data_ptr).device_address,
      launch_geometry);
  copyH2D(
      bufferFromDataPtr(metadata_data_ptr),
      metadata_words.data(),
      metadata_words.size() * sizeof(uint32_t));

  VentusLaunchDesc desc{};
  desc.kernel_id = artifact.kernel_id;
  desc.kernel_size = {launch_geometry.workgroup_count, 1, 1};
  desc.wf_size = wf_size;
  desc.wg_size = wg_size;
  desc.metadata_base_address = bufferFromDataPtr(metadata_data_ptr).device_address;
  desc.lds_size = artifact.lds_size;
  desc.pds_size = artifact.pds_size;
  desc.sgpr_usage = artifact.sgpr_usage;
  desc.vgpr_usage = artifact.vgpr_usage;
  desc.pds_base_address = bufferFromDataPtr(pds_data_ptr).device_address;
  desc.kernel_name = "addmm_mma";
  launchKernel(desc);
  wait();

  copyD2H(
      packed_out.data(),
      bufferFromDataPtr(packed_out_ptr),
      packed_out.size() * sizeof(float));

  std::vector<float> cpu_result(static_cast<size_t>(m * n), 0.0f);
  for (int64_t mt = 0; mt < m_tiles; ++mt) {
    for (int64_t nt = 0; nt < n_tiles; ++nt) {
      const size_t tile_index = static_cast<size_t>(mt * n_tiles + nt);
      const float* tile_ptr =
          packed_out.data() + tile_index * cdTileScalars();
      const int valid_rows =
          static_cast<int>(std::min<int64_t>(kMmaTileM, m - mt * kMmaTileM));
      const int valid_cols =
          static_cast<int>(std::min<int64_t>(kMmaTileN, n - nt * kMmaTileN));
      unpackCTileFp32(
          tile_ptr,
          cpu_result.data(),
          static_cast<int>(n),
          static_cast<int>(mt * kMmaTileM),
          static_cast<int>(nt * kMmaTileN),
          valid_rows,
          valid_cols);
    }
  }

  auto cpu_result_tensor = at::empty(
      {m, n},
      at::TensorOptions().device(c10::DeviceType::CPU).dtype(at::kFloat));
  std::memcpy(
      cpu_result_tensor.data_ptr<float>(),
      cpu_result.data(),
      cpu_result.size() * sizeof(float));
  out.copy_(cpu_result_tensor);
}

bool canUseMmMmaKernel(
    const at::Tensor& mat1,
    const at::Tensor& mat2) {
  if (mat1.device().type() != c10::DeviceType::Ventus ||
      mat2.device().type() != c10::DeviceType::Ventus) {
    return false;
  }
  if (mat1.scalar_type() != c10::ScalarType::Half ||
      mat2.scalar_type() != c10::ScalarType::Half) {
    return false;
  }
  if (mat1.dim() != 2 || mat2.dim() != 2) {
    return false;
  }
  if (!mat1.is_contiguous() || !mat2.is_contiguous()) {
    return false;
  }
  if (mat1.storage_offset() != 0 || mat2.storage_offset() != 0) {
    return false;
  }
  if (mat1.size(1) != mat2.size(0)) {
    return false;
  }
  if (mat1.size(0) <= 0 || mat1.size(1) <= 0 || mat2.size(1) <= 0) {
    return false;
  }
  return true;
}

void launchMmMma(
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    at::Tensor& out) {
  TORCH_CHECK(canUseMmMmaKernel(mat1, mat2),
      "Ventus runtime mm MMA FP16 kernel requirements are not satisfied");
  // Reuse addmm MMA launch with zero bias
  auto zero_bias = at::zeros({mat2.size(1)}, mat1.options());
  launchAddmmMma(zero_bias, mat1, mat2, out, /*beta=*/1.0, /*alpha=*/1.0);
}

// ---------------------------------------------------------------------------
// BF16 MMA GEMM (m16n16k16): BF16 inputs, FP32 accumulator
// ---------------------------------------------------------------------------

bool canUseAddmmMmaBf16Kernel(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const c10::Scalar& beta,
    const c10::Scalar& alpha) {
  if (self.device().type() != c10::DeviceType::Ventus ||
      mat1.device().type() != c10::DeviceType::Ventus ||
      mat2.device().type() != c10::DeviceType::Ventus) {
    return false;
  }
  if (self.scalar_type() != c10::ScalarType::BFloat16 ||
      mat1.scalar_type() != c10::ScalarType::BFloat16 ||
      mat2.scalar_type() != c10::ScalarType::BFloat16) {
    return false;
  }
  if (self.dim() != 1 || mat1.dim() != 2 || mat2.dim() != 2) {
    return false;
  }
  if (!self.is_contiguous() || !mat1.is_contiguous() || !mat2.is_contiguous()) {
    return false;
  }
  if (self.storage_offset() != 0 || mat1.storage_offset() != 0 ||
      mat2.storage_offset() != 0) {
    return false;
  }
  if (mat1.size(1) != mat2.size(0) || self.numel() != mat2.size(1)) {
    return false;
  }
  if (mat1.size(0) <= 0 || mat1.size(1) <= 0 || mat2.size(1) <= 0) {
    return false;
  }
  if (beta.to<float>() != 1.0f || alpha.to<float>() != 1.0f) {
    return false;
  }
  return true;
}

bool canUseMmMmaBf16Kernel(
    const at::Tensor& mat1,
    const at::Tensor& mat2) {
  if (mat1.device().type() != c10::DeviceType::Ventus ||
      mat2.device().type() != c10::DeviceType::Ventus) {
    return false;
  }
  if (mat1.scalar_type() != c10::ScalarType::BFloat16 ||
      mat2.scalar_type() != c10::ScalarType::BFloat16) {
    return false;
  }
  if (mat1.dim() != 2 || mat2.dim() != 2) {
    return false;
  }
  if (!mat1.is_contiguous() || !mat2.is_contiguous()) {
    return false;
  }
  if (mat1.storage_offset() != 0 || mat2.storage_offset() != 0) {
    return false;
  }
  if (mat1.size(1) != mat2.size(0)) {
    return false;
  }
  if (mat1.size(0) <= 0 || mat1.size(1) <= 0 || mat2.size(1) <= 0) {
    return false;
  }
  return true;
}

namespace {

uint16_t floatToBf16Bits(float value) {
  uint32_t bits = floatToWord(value);
  // BF16: truncate lower 16 mantissa bits with round-to-nearest-even
  uint32_t rounding = (bits & 0x0000ffffu) + 0x00007fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>((bits + rounding) >> 16);
}

uint32_t packBf16x2(float lo, float hi) {
  return static_cast<uint32_t>(floatToBf16Bits(lo)) |
      (static_cast<uint32_t>(floatToBf16Bits(hi)) << 16);
}

std::vector<uint32_t> packATileRowMajorBf16(
    const float* mat, int /*rows*/, int cols, int row_base, int col_base) {
  std::vector<uint32_t> out(aTileWords());
  for (int reg = 0; reg < kARegsPerThread; ++reg) {
    for (int lane = 0; lane < kWarpThreads; ++lane) {
      int idx0 = reg * 64 + lane * 2;
      int idx1 = idx0 + 1;
      float lo = mat[(row_base + idx0 / 16) * cols + (col_base + idx0 % 16)];
      float hi = mat[(row_base + idx1 / 16) * cols + (col_base + idx1 % 16)];
      out[lane * kARegsPerThread + reg] = packBf16x2(lo, hi);
    }
  }
  return out;
}

std::vector<uint32_t> packBTileColMajorBf16(
    const float* mat, int /*rows*/, int cols, int row_base, int col_base) {
  std::vector<uint32_t> out(bTileWords());
  for (int reg = 0; reg < kBRegsPerThread; ++reg) {
    for (int lane = 0; lane < kWarpThreads; ++lane) {
      int idx0 = reg * 64 + lane * 2;
      int idx1 = idx0 + 1;
      float lo = mat[(row_base + idx0 / 16) * cols + (col_base + idx0 % 16)];
      float hi = mat[(row_base + idx1 / 16) * cols + (col_base + idx1 % 16)];
      out[lane * kBRegsPerThread + reg] = packBf16x2(lo, hi);
    }
  }
  return out;
}

void launchMmaBf16Common(
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    at::Tensor& out,
    const float* bias_data,
    int64_t bias_numel) {
  auto mat1_cpu = mat1.cpu().to(at::kFloat).contiguous();
  auto mat2_cpu = mat2.cpu().to(at::kFloat).contiguous();

  const int64_t m = mat1.size(0);
  const int64_t k = mat1.size(1);
  const int64_t n = mat2.size(1);
  const int64_t padded_m = static_cast<int64_t>(alignUp(static_cast<size_t>(m), kMmaTileM));
  const int64_t padded_k = static_cast<int64_t>(alignUp(static_cast<size_t>(k), kMmaTileK));
  const int64_t padded_n = static_cast<int64_t>(alignUp(static_cast<size_t>(n), kMmaTileN));
  const int64_t m_tiles = padded_m / kMmaTileM;
  const int64_t k_tiles = padded_k / kMmaTileK;
  const int64_t n_tiles = padded_n / kMmaTileN;
  const size_t tile_count = static_cast<size_t>(m_tiles * n_tiles);

  std::vector<float> padded_a(static_cast<size_t>(padded_m * padded_k), 0.0f);
  std::vector<float> padded_b(static_cast<size_t>(padded_k * padded_n), 0.0f);
  std::vector<float> padded_bias(static_cast<size_t>(padded_n), 0.0f);

  if (bias_data && bias_numel > 0) {
    std::memcpy(padded_bias.data(), bias_data,
                static_cast<size_t>(std::min(bias_numel, padded_n)) * sizeof(float));
  }

  const float* a_ptr = mat1_cpu.const_data_ptr<float>();
  for (int64_t row = 0; row < m; ++row) {
    std::memcpy(padded_a.data() + row * padded_k, a_ptr + row * k,
                static_cast<size_t>(k) * sizeof(float));
  }

  const float* b_ptr = mat2_cpu.const_data_ptr<float>();
  for (int64_t row = 0; row < k; ++row) {
    std::memcpy(padded_b.data() + row * padded_n, b_ptr + row * n,
                static_cast<size_t>(n) * sizeof(float));
  }

  std::vector<uint32_t> packed_a;
  packed_a.reserve(static_cast<size_t>(m_tiles * k_tiles) * aTileWords());
  for (int64_t mt = 0; mt < m_tiles; ++mt) {
    for (int64_t kt = 0; kt < k_tiles; ++kt) {
      auto tile = packATileRowMajorBf16(
          padded_a.data(), static_cast<int>(padded_m), static_cast<int>(padded_k),
          static_cast<int>(mt * kMmaTileM), static_cast<int>(kt * kMmaTileK));
      packed_a.insert(packed_a.end(), tile.begin(), tile.end());
    }
  }

  std::vector<uint32_t> packed_b;
  packed_b.reserve(static_cast<size_t>(n_tiles * k_tiles) * bTileWords());
  for (int64_t nt = 0; nt < n_tiles; ++nt) {
    for (int64_t kt = 0; kt < k_tiles; ++kt) {
      auto tile = packBTileColMajorBf16(
          padded_b.data(), static_cast<int>(padded_k), static_cast<int>(padded_n),
          static_cast<int>(kt * kMmaTileK), static_cast<int>(nt * kMmaTileN));
      packed_b.insert(packed_b.end(), tile.begin(), tile.end());
    }
  }

  std::vector<float> packed_out(tile_count * cdTileScalars(), 0.0f);

  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("addmm_mma_bf16").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("addmm_mma_bf16");
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  const auto [wf_size, wg_size] = effectiveVecAddConfig(artifact);
  const auto launch_geometry = mmaTileLaunchGeometry(tile_count, wf_size, wg_size);
  validateAddProfileConsistency(resolved_artifacts, artifact, wf_size, wg_size);

  auto packed_a_ptr = allocateDataPtr(packed_a.size() * sizeof(uint32_t), 0);
  auto packed_b_ptr = allocateDataPtr(packed_b.size() * sizeof(uint32_t), 0);
  auto bias_ptr_dev = allocateDataPtr(padded_bias.size() * sizeof(float), 0);
  auto packed_out_ptr = allocateDataPtr(packed_out.size() * sizeof(float), 0);
  auto arg_data_ptr = allocateDataPtr(7 * sizeof(uint32_t), 0);
  auto metadata_data_ptr = allocateDataPtr(
      bufferSizeForBase(artifact, artifact.metadata_base_address), 0);
  auto pds_data_ptr = allocateDataPtr(
      bufferAllocSizeForBase(artifact, artifact.pds_base_address), 0);

  copyH2D(bufferFromDataPtr(packed_a_ptr), packed_a.data(), packed_a.size() * sizeof(uint32_t));
  copyH2D(bufferFromDataPtr(packed_b_ptr), packed_b.data(), packed_b.size() * sizeof(uint32_t));
  copyH2D(bufferFromDataPtr(bias_ptr_dev), padded_bias.data(), padded_bias.size() * sizeof(float));
  copyH2D(bufferFromDataPtr(packed_out_ptr), packed_out.data(), packed_out.size() * sizeof(float));

  uint32_t arg_words_arr[7] = {
      static_cast<uint32_t>(bufferFromDataPtr(packed_a_ptr).device_address),
      static_cast<uint32_t>(bufferFromDataPtr(packed_b_ptr).device_address),
      static_cast<uint32_t>(bufferFromDataPtr(bias_ptr_dev).device_address),
      static_cast<uint32_t>(bufferFromDataPtr(packed_out_ptr).device_address),
      static_cast<uint32_t>(tile_count),
      static_cast<uint32_t>(n_tiles),
      static_cast<uint32_t>(k_tiles),
  };
  copyH2D(bufferFromDataPtr(arg_data_ptr), arg_words_arr, sizeof(arg_words_arr));

  std::vector<uint32_t> metadata_words;
  {
    size_t cursor = 0;
    for (size_t i = 0; i < artifact.num_buffer; ++i) {
      const size_t words = static_cast<size_t>(artifact.buffer_sizes[i] / 4);
      if (artifact.buffer_bases[i] == artifact.metadata_base_address) {
        metadata_words.assign(artifact_words.begin() + cursor, artifact_words.begin() + cursor + words);
        break;
      }
      cursor += words;
    }
  }
  TORCH_CHECK(!metadata_words.empty(), "Ventus addmm_mma_bf16 metadata buffer payload was not found in .data file");
  patchMmaTileLaunchMetadata(
      metadata_words,
      bufferFromDataPtr(arg_data_ptr).device_address,
      launch_geometry);
  copyH2D(bufferFromDataPtr(metadata_data_ptr), metadata_words.data(), metadata_words.size() * sizeof(uint32_t));

  VentusLaunchDesc desc{};
  desc.kernel_id = artifact.kernel_id;
  desc.kernel_size = {launch_geometry.workgroup_count, 1, 1};
  desc.wf_size = wf_size;
  desc.wg_size = wg_size;
  desc.metadata_base_address = bufferFromDataPtr(metadata_data_ptr).device_address;
  desc.lds_size = artifact.lds_size;
  desc.pds_size = artifact.pds_size;
  desc.sgpr_usage = artifact.sgpr_usage;
  desc.vgpr_usage = artifact.vgpr_usage;
  desc.pds_base_address = bufferFromDataPtr(pds_data_ptr).device_address;
  desc.kernel_name = "addmm_mma_bf16";
  launchKernel(desc);
  wait();

  copyD2H(packed_out.data(), bufferFromDataPtr(packed_out_ptr), packed_out.size() * sizeof(float));

  std::vector<float> cpu_result(static_cast<size_t>(m * n), 0.0f);
  for (int64_t mt = 0; mt < m_tiles; ++mt) {
    for (int64_t nt = 0; nt < n_tiles; ++nt) {
      const size_t tile_index = static_cast<size_t>(mt * n_tiles + nt);
      const float* tile_ptr = packed_out.data() + tile_index * cdTileScalars();
      const int valid_rows = static_cast<int>(std::min<int64_t>(kMmaTileM, m - mt * kMmaTileM));
      const int valid_cols = static_cast<int>(std::min<int64_t>(kMmaTileN, n - nt * kMmaTileN));
      unpackCTileFp32(tile_ptr, cpu_result.data(), static_cast<int>(n),
                      static_cast<int>(mt * kMmaTileM), static_cast<int>(nt * kMmaTileN),
                      valid_rows, valid_cols);
    }
  }

  auto cpu_result_tensor = at::empty({m, n}, at::TensorOptions().device(c10::DeviceType::CPU).dtype(at::kFloat));
  std::memcpy(cpu_result_tensor.data_ptr<float>(), cpu_result.data(), cpu_result.size() * sizeof(float));
  out.copy_(cpu_result_tensor);
}

} // namespace

void launchAddmmMmaBf16(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    at::Tensor& out,
    const c10::Scalar& beta,
    const c10::Scalar& alpha) {
  TORCH_CHECK(canUseAddmmMmaBf16Kernel(self, mat1, mat2, beta, alpha),
      "Ventus runtime addmm MMA BF16 kernel requirements are not satisfied");
  auto self_cpu = self.cpu().to(at::kFloat).contiguous();
  launchMmaBf16Common(mat1, mat2, out,
      self_cpu.const_data_ptr<float>(), self_cpu.numel());
}

void launchMmMmaBf16(
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    at::Tensor& out) {
  TORCH_CHECK(canUseMmMmaBf16Kernel(mat1, mat2),
      "Ventus runtime mm MMA BF16 kernel requirements are not satisfied");
  launchMmaBf16Common(mat1, mat2, out, nullptr, 0);
}

// ---------------------------------------------------------------------------
// TF32 MMA GEMM (m16n16k8): FP32 inputs treated as TF32 by hardware
// ---------------------------------------------------------------------------

namespace {

bool canUseGemmTf32Common(
    const at::Tensor& mat1,
    const at::Tensor& mat2) {
  if (mat1.device().type() != c10::DeviceType::Ventus ||
      mat2.device().type() != c10::DeviceType::Ventus) {
    return false;
  }
  if (mat1.scalar_type() != c10::ScalarType::Float ||
      mat2.scalar_type() != c10::ScalarType::Float) {
    return false;
  }
  if (mat1.dim() != 2 || mat2.dim() != 2) {
    return false;
  }
  if (!mat1.is_contiguous() || !mat2.is_contiguous()) {
    return false;
  }
  if (mat1.storage_offset() != 0 || mat2.storage_offset() != 0) {
    return false;
  }
  if (mat1.size(1) != mat2.size(0)) {
    return false;
  }
  if (mat1.size(0) <= 0 || mat1.size(1) <= 0 || mat2.size(1) <= 0) {
    return false;
  }
  return true;
}

void launchGemmTf32Common(
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    at::Tensor& out,
    const float* bias_data,
    int64_t bias_numel,
    bool has_bias) {
  auto mat1_cpu = mat1.cpu().to(at::kFloat).contiguous();
  auto mat2_cpu = mat2.cpu().to(at::kFloat).contiguous();

  const int64_t m = mat1.size(0);
  const int64_t k = mat1.size(1);
  const int64_t n = mat2.size(1);
  const int64_t padded_m = static_cast<int64_t>(alignUp(static_cast<size_t>(m), kMmaTileM));
  const int64_t padded_k = static_cast<int64_t>(alignUp(static_cast<size_t>(k), kMmaTf32TileK));
  const int64_t padded_n = static_cast<int64_t>(alignUp(static_cast<size_t>(n), kMmaTileN));
  const int64_t m_tiles = padded_m / kMmaTileM;
  const int64_t k_tiles = padded_k / kMmaTf32TileK;
  const int64_t n_tiles = padded_n / kMmaTileN;
  const size_t tile_count = static_cast<size_t>(m_tiles * n_tiles);

  // Padded matrices (zero-filled beyond original dimensions)
  std::vector<float> padded_a(static_cast<size_t>(padded_m * padded_k), 0.0f);
  std::vector<float> padded_b(static_cast<size_t>(padded_k * padded_n), 0.0f);
  std::vector<float> padded_bias(static_cast<size_t>(padded_n), 0.0f);

  if (has_bias && bias_data) {
    std::memcpy(padded_bias.data(), bias_data,
                static_cast<size_t>(std::min(bias_numel, padded_n)) * sizeof(float));
  }

  const float* a_ptr = mat1_cpu.const_data_ptr<float>();
  for (int64_t row = 0; row < m; ++row) {
    std::memcpy(
        padded_a.data() + row * padded_k,
        a_ptr + row * k,
        static_cast<size_t>(k) * sizeof(float));
  }

  const float* b_ptr = mat2_cpu.const_data_ptr<float>();
  for (int64_t row = 0; row < k; ++row) {
    std::memcpy(
        padded_b.data() + row * padded_n,
        b_ptr + row * n,
        static_cast<size_t>(n) * sizeof(float));
  }

  // Pack A tiles (row-major, TF32)
  std::vector<uint32_t> packed_a;
  packed_a.reserve(static_cast<size_t>(m_tiles * k_tiles) * aTileWords());
  for (int64_t mt = 0; mt < m_tiles; ++mt) {
    for (int64_t kt = 0; kt < k_tiles; ++kt) {
      auto tile = packATileRowMajorTf32(
          padded_a.data(),
          static_cast<int>(padded_m),
          static_cast<int>(padded_k),
          static_cast<int>(mt * kMmaTileM),
          static_cast<int>(kt * kMmaTf32TileK));
      packed_a.insert(packed_a.end(), tile.begin(), tile.end());
    }
  }

  // Pack B tiles (col-major, TF32)
  std::vector<uint32_t> packed_b;
  packed_b.reserve(static_cast<size_t>(n_tiles * k_tiles) * bTileWords());
  for (int64_t nt = 0; nt < n_tiles; ++nt) {
    for (int64_t kt = 0; kt < k_tiles; ++kt) {
      auto tile = packBTileColMajorTf32(
          padded_b.data(),
          static_cast<int>(padded_k),
          static_cast<int>(padded_n),
          static_cast<int>(kt * kMmaTf32TileK),
          static_cast<int>(nt * kMmaTileN));
      packed_b.insert(packed_b.end(), tile.begin(), tile.end());
    }
  }

  std::vector<float> packed_out(tile_count * cdTileScalars(), 0.0f);

  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("gemm_tf32").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("gemm_tf32");
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  const auto [wf_size, wg_size] = effectiveVecAddConfig(artifact);
  const auto launch_geometry = mmaTileLaunchGeometry(tile_count, wf_size, wg_size);
  validateAddProfileConsistency(resolved_artifacts, artifact, wf_size, wg_size);

  // Allocate device buffers
  auto packed_a_ptr = allocateDataPtr(packed_a.size() * sizeof(uint32_t), 0);
  auto packed_b_ptr = allocateDataPtr(packed_b.size() * sizeof(uint32_t), 0);
  auto bias_dev_ptr = allocateDataPtr(padded_bias.size() * sizeof(float), 0);
  auto packed_out_ptr = allocateDataPtr(packed_out.size() * sizeof(float), 0);
  auto arg_data_ptr = allocateDataPtr(8 * sizeof(uint32_t), 0);
  auto metadata_data_ptr = allocateDataPtr(
      bufferSizeForBase(artifact, artifact.metadata_base_address), 0);
  auto pds_data_ptr = allocateDataPtr(
      bufferAllocSizeForBase(artifact, artifact.pds_base_address), 0);

  // H2D transfers
  copyH2D(bufferFromDataPtr(packed_a_ptr),
      packed_a.data(), packed_a.size() * sizeof(uint32_t));
  copyH2D(bufferFromDataPtr(packed_b_ptr),
      packed_b.data(), packed_b.size() * sizeof(uint32_t));
  copyH2D(bufferFromDataPtr(bias_dev_ptr),
      padded_bias.data(), padded_bias.size() * sizeof(float));
  copyH2D(bufferFromDataPtr(packed_out_ptr),
      packed_out.data(), packed_out.size() * sizeof(float));

  // Kernel arguments: a_tiles, b_tiles, bias, out_tiles, total_tiles, n_tiles, k_tiles, has_bias
  uint32_t arg_words_arr[8] = {
      static_cast<uint32_t>(bufferFromDataPtr(packed_a_ptr).device_address),
      static_cast<uint32_t>(bufferFromDataPtr(packed_b_ptr).device_address),
      static_cast<uint32_t>(bufferFromDataPtr(bias_dev_ptr).device_address),
      static_cast<uint32_t>(bufferFromDataPtr(packed_out_ptr).device_address),
      static_cast<uint32_t>(tile_count),
      static_cast<uint32_t>(n_tiles),
      static_cast<uint32_t>(k_tiles),
      static_cast<uint32_t>(has_bias ? 1 : 0),
  };
  copyH2D(bufferFromDataPtr(arg_data_ptr), arg_words_arr, sizeof(arg_words_arr));

  // Patch metadata
  std::vector<uint32_t> metadata_words;
  {
    size_t cursor = 0;
    for (size_t i = 0; i < artifact.num_buffer; ++i) {
      const size_t words = static_cast<size_t>(artifact.buffer_sizes[i] / 4);
      if (artifact.buffer_bases[i] == artifact.metadata_base_address) {
        metadata_words.assign(
            artifact_words.begin() + cursor,
            artifact_words.begin() + cursor + words);
        break;
      }
      cursor += words;
    }
  }
  TORCH_CHECK(
      !metadata_words.empty(),
      "Ventus gemm_tf32 metadata buffer payload was not found in .data file");
  patchMmaTileLaunchMetadata(
      metadata_words,
      bufferFromDataPtr(arg_data_ptr).device_address,
      launch_geometry);
  copyH2D(bufferFromDataPtr(metadata_data_ptr),
      metadata_words.data(), metadata_words.size() * sizeof(uint32_t));

  VentusLaunchDesc desc{};
  desc.kernel_id = artifact.kernel_id;
  desc.kernel_size = {launch_geometry.workgroup_count, 1, 1};
  desc.wf_size = wf_size;
  desc.wg_size = wg_size;
  desc.metadata_base_address = bufferFromDataPtr(metadata_data_ptr).device_address;
  desc.lds_size = artifact.lds_size;
  desc.pds_size = artifact.pds_size;
  desc.sgpr_usage = artifact.sgpr_usage;
  desc.vgpr_usage = artifact.vgpr_usage;
  desc.pds_base_address = bufferFromDataPtr(pds_data_ptr).device_address;
  desc.kernel_name = "gemm_tf32";
  launchKernel(desc);
  wait();

  // D2H and unpack
  copyD2H(packed_out.data(), bufferFromDataPtr(packed_out_ptr),
      packed_out.size() * sizeof(float));

  std::vector<float> cpu_result(static_cast<size_t>(m * n), 0.0f);
  for (int64_t mt = 0; mt < m_tiles; ++mt) {
    for (int64_t nt = 0; nt < n_tiles; ++nt) {
      const size_t tile_index = static_cast<size_t>(mt * n_tiles + nt);
      const float* tile_ptr =
          packed_out.data() + tile_index * cdTileScalars();
      const int valid_rows =
          static_cast<int>(std::min<int64_t>(kMmaTileM, m - mt * kMmaTileM));
      const int valid_cols =
          static_cast<int>(std::min<int64_t>(kMmaTileN, n - nt * kMmaTileN));
      unpackCTileFp32(
          tile_ptr,
          cpu_result.data(),
          static_cast<int>(n),
          static_cast<int>(mt * kMmaTileM),
          static_cast<int>(nt * kMmaTileN),
          valid_rows,
          valid_cols);
    }
  }

  auto cpu_result_tensor = at::empty(
      {m, n},
      at::TensorOptions().device(c10::DeviceType::CPU).dtype(at::kFloat));
  std::memcpy(
      cpu_result_tensor.data_ptr<float>(),
      cpu_result.data(),
      cpu_result.size() * sizeof(float));
  out.copy_(cpu_result_tensor);
}

} // anonymous namespace

bool canUseMmMmaTf32Kernel(
    const at::Tensor& mat1,
    const at::Tensor& mat2) {
  return canUseGemmTf32Common(mat1, mat2);
}

bool canUseAddmmMmaTf32Kernel(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const c10::Scalar& beta,
    const c10::Scalar& alpha) {
  if (self.device().type() != c10::DeviceType::Ventus) return false;
  if (self.scalar_type() != c10::ScalarType::Float) return false;
  if (self.dim() != 1 || !self.is_contiguous() || self.storage_offset() != 0) return false;
  if (self.numel() != mat2.size(1)) return false;
  if (beta.to<float>() != 1.0f || alpha.to<float>() != 1.0f) return false;
  return canUseGemmTf32Common(mat1, mat2);
}

void launchMmMmaTf32(
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    at::Tensor& out) {
  TORCH_CHECK(
      canUseMmMmaTf32Kernel(mat1, mat2),
      "Ventus runtime mm TF32 MMA kernel requirements are not satisfied");
  launchGemmTf32Common(mat1, mat2, out, nullptr, 0, false);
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
  auto self_cpu = self.cpu().to(at::kFloat).contiguous();
  launchGemmTf32Common(
      mat1, mat2, out,
      self_cpu.const_data_ptr<float>(), self_cpu.numel(), true);
}

} // namespace at::ventus::runtime
