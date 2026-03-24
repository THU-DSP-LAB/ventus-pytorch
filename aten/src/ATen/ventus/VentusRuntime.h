#pragma once

#include <c10/core/Allocator.h>
#include <c10/core/DeviceType.h>
#include <c10/core/Scalar.h>
#include <c10/macros/Export.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace at {
class Tensor;
}

namespace at::ventus::runtime {

struct TORCH_API VentusBuffer {
  uint64_t device_address = 0;
  size_t nbytes = 0;
  c10::DeviceIndex device_index = 0;
  uint64_t task_id = 0;
  uint64_t kernel_id = 0;
};

struct TORCH_API ArtifactLaunchInfo {
  uint64_t start_addr = 0;
  uint64_t kernel_id = 0;
  std::array<uint64_t, 3> kernel_size{1, 1, 1};
  uint64_t wf_size = 1;
  uint64_t wg_size = 1;
  uint64_t metadata_base_address = 0;
  uint64_t lds_size = 0;
  uint64_t pds_size = 0;
  uint64_t sgpr_usage = 0;
  uint64_t vgpr_usage = 0;
  uint64_t pds_base_address = 0;
  uint64_t num_buffer = 0;
  std::vector<uint64_t> buffer_bases;
  std::vector<uint64_t> buffer_sizes;
  std::vector<uint64_t> buffer_alloc_sizes;
};

struct TORCH_API VentusLaunchDesc {
  uint64_t kernel_id = 0;
  std::array<uint64_t, 3> kernel_size{1, 1, 1};
  uint64_t wf_size = 1;
  uint64_t wg_size = 1;
  uint64_t metadata_base_address = 0;
  uint64_t lds_size = 0;
  uint64_t pds_size = 0;
  uint64_t sgpr_usage = 0;
  uint64_t vgpr_usage = 0;
  uint64_t pds_base_address = 0;
  const char* kernel_name = nullptr;
};

struct TORCH_API ResolvedKernelArtifacts {
  std::string op_name;
  std::string backend_name;
  std::string profile_name;
  std::string kernel_path;
  std::string metadata_path;
  std::string data_path;
};

struct TORCH_API KernelArtifactRequest {
  std::string op_name;
  std::string backend_name;
  std::string profile_name;
  bool allow_source_fallback = false;
};

TORCH_API void initialize();
TORCH_API std::string currentProfileName();
TORCH_API KernelArtifactRequest buildKernelArtifactRequest(const char* op_name);
TORCH_API ResolvedKernelArtifacts resolveKernelArtifacts(const char* op_name);
TORCH_API ResolvedKernelArtifacts resolveKernelArtifacts(const KernelArtifactRequest& request);
TORCH_API c10::DataPtr allocateDataPtr(
    size_t nbytes,
    c10::DeviceIndex device_index = 0);
TORCH_API const VentusBuffer& bufferFromDataPtr(const c10::DataPtr& data_ptr);
TORCH_API const VentusBuffer& bufferFromTensor(const at::Tensor& tensor);
TORCH_API void copyH2D(
    const VentusBuffer& dst,
    const void* src,
    size_t nbytes);
TORCH_API void copyD2H(
    void* dst,
    const VentusBuffer& src,
    size_t nbytes);
TORCH_API void copyD2D(
    const VentusBuffer& dst,
    const VentusBuffer& src,
    size_t nbytes);
TORCH_API void uploadKernelFile(const char* filename, int kernel_id);
TORCH_API void launchKernel(const VentusLaunchDesc& desc);
TORCH_API void wait(uint64_t timeout_ms = 60ULL * 60ULL * 1000ULL);
TORCH_API bool canUseAddKernel(const at::Tensor& self, const at::Tensor& other, const c10::Scalar& alpha);
TORCH_API void launchAdd(const at::Tensor& self, const at::Tensor& other, at::Tensor& out, const c10::Scalar& alpha);
TORCH_API bool canUseMmKernel(
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const at::Tensor& out);
TORCH_API void launchMm(
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    at::Tensor& out);
TORCH_API bool canUseAddmmKernel(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const at::Tensor& out,
    const c10::Scalar& beta,
    const c10::Scalar& alpha);
TORCH_API bool canUseAddmmMmaKernel(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const c10::Scalar& beta,
    const c10::Scalar& alpha);
TORCH_API void launchAddmm(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    at::Tensor& out,
    const c10::Scalar& beta,
    const c10::Scalar& alpha);
TORCH_API void launchAddmmMma(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    at::Tensor& out,
    const c10::Scalar& beta,
    const c10::Scalar& alpha);
// addmm MMA BF16 (m16n16k16): BF16 inputs, FP32 accumulator
TORCH_API bool canUseAddmmMmaBf16Kernel(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const c10::Scalar& beta,
    const c10::Scalar& alpha);
TORCH_API void launchAddmmMmaBf16(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    at::Tensor& out,
    const c10::Scalar& beta,
    const c10::Scalar& alpha);
TORCH_API bool canUseMmMmaKernel(
    const at::Tensor& mat1,
    const at::Tensor& mat2);
TORCH_API void launchMmMma(
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    at::Tensor& out);
TORCH_API bool canUseMmMmaBf16Kernel(
    const at::Tensor& mat1,
    const at::Tensor& mat2);
TORCH_API void launchMmMmaBf16(
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    at::Tensor& out);

TORCH_API bool canUseMmMmaTf32Kernel(
    const at::Tensor& mat1,
    const at::Tensor& mat2);
TORCH_API void launchMmMmaTf32(
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    at::Tensor& out);
TORCH_API bool canUseAddmmMmaTf32Kernel(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const c10::Scalar& beta,
    const c10::Scalar& alpha);
TORCH_API void launchAddmmMmaTf32(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    at::Tensor& out,
    const c10::Scalar& beta,
    const c10::Scalar& alpha);
TORCH_API bool canUseBmmKernel(
    const at::Tensor& batch1,
    const at::Tensor& batch2,
    const at::Tensor& out);
TORCH_API void launchBmm(
    const at::Tensor& batch1,
    const at::Tensor& batch2,
    at::Tensor& out);
TORCH_API bool canUseMulKernel(const at::Tensor& self, const at::Tensor& other);
TORCH_API void launchMul(const at::Tensor& self, const at::Tensor& other, at::Tensor& out);
TORCH_API bool canUseSubKernel(const at::Tensor& self, const at::Tensor& other, const c10::Scalar& alpha);
TORCH_API void launchSub(const at::Tensor& self, const at::Tensor& other, at::Tensor& out, const c10::Scalar& alpha);
TORCH_API bool canUseDivKernel(const at::Tensor& self, const at::Tensor& other);
TORCH_API void launchDiv(const at::Tensor& self, const at::Tensor& other, at::Tensor& out);
// int64 arithmetic family
TORCH_API bool canUseAddI64Kernel(const at::Tensor& self, const at::Tensor& other);
TORCH_API void launchAddI64(const at::Tensor& self, const at::Tensor& other, at::Tensor& out);
TORCH_API bool canUseSubI64Kernel(const at::Tensor& self, const at::Tensor& other);
TORCH_API void launchSubI64(const at::Tensor& self, const at::Tensor& other, at::Tensor& out);
TORCH_API bool canUseMulI64Kernel(const at::Tensor& self, const at::Tensor& other);
TORCH_API void launchMulI64(const at::Tensor& self, const at::Tensor& other, at::Tensor& out);
TORCH_API bool canUseReluKernel(const at::Tensor& self);
TORCH_API void launchRelu(const at::Tensor& self, at::Tensor& out);
TORCH_API bool canUseTanhKernel(const at::Tensor& self);
TORCH_API void launchTanh(const at::Tensor& self, at::Tensor& out);
TORCH_API bool canUseNegKernel(const at::Tensor& self);
TORCH_API void launchNeg(const at::Tensor& self, at::Tensor& out);
TORCH_API bool canUseSumKernel(const at::Tensor& self, std::optional<c10::ScalarType> dtype);
TORCH_API void launchSum(const at::Tensor& self, at::Tensor& out, int64_t outer, int64_t reduce, int64_t inner);
TORCH_API bool canUseMeanKernel(const at::Tensor& self, std::optional<c10::ScalarType> dtype);
TORCH_API void launchMean(const at::Tensor& self, at::Tensor& out, int64_t outer, int64_t reduce, int64_t inner);
TORCH_API bool canUseCumsumKernel(const at::Tensor& self, int64_t dim, std::optional<c10::ScalarType> dtype);
TORCH_API void launchCumsum(const at::Tensor& self, int64_t dim, std::optional<c10::ScalarType> dtype, at::Tensor& out);
TORCH_API bool canUseEqScalarKernel(const at::Tensor& self, const c10::Scalar& other);
TORCH_API void launchEqScalar(const at::Tensor& self, const c10::Scalar& other, at::Tensor& out);
TORCH_API bool canUseNeScalarKernel(const at::Tensor& self, const c10::Scalar& other);
TORCH_API void launchNeScalar(const at::Tensor& self, const c10::Scalar& other, at::Tensor& out);
TORCH_API bool canUseNeTensorKernel(const at::Tensor& self, const at::Tensor& other);
TORCH_API void launchNeTensor(const at::Tensor& self, const at::Tensor& other, at::Tensor& out);
TORCH_API bool canUseBitwiseNotBoolKernel(const at::Tensor& self);
TORCH_API void launchBitwiseNotBool(const at::Tensor& self, at::Tensor& out);
TORCH_API bool canUseLtScalarKernel(const at::Tensor& self, const c10::Scalar& other);
TORCH_API void launchLtScalar(const at::Tensor& self, const c10::Scalar& other, at::Tensor& out);
TORCH_API bool canUseRsubScalarKernel(const at::Tensor& self, const c10::Scalar& other, const c10::Scalar& alpha);
TORCH_API void launchRsubScalar(const at::Tensor& self, const c10::Scalar& other, const c10::Scalar& alpha, at::Tensor& out);
TORCH_API bool canUseBitwiseOrBoolKernel(const at::Tensor& self, const at::Tensor& other);
TORCH_API void launchBitwiseOrBool(const at::Tensor& self, const at::Tensor& other, at::Tensor& out);
TORCH_API bool canUseBitwiseAndBoolKernel(const at::Tensor& self, const at::Tensor& other);
TORCH_API void launchBitwiseAndBool(const at::Tensor& self, const at::Tensor& other, at::Tensor& out);
TORCH_API bool canUseBitwiseAndI64BoolKernel(const at::Tensor& self, const at::Tensor& other);
TORCH_API void launchBitwiseAndI64Bool(const at::Tensor& self, const at::Tensor& other, at::Tensor& out);
TORCH_API bool canUseMaskedFillI64BoolScalarKernel(const at::Tensor& self, const at::Tensor& mask, const c10::Scalar& value);
TORCH_API void launchMaskedFillI64BoolScalar(const at::Tensor& self, const at::Tensor& mask, const c10::Scalar& value, at::Tensor& out);
TORCH_API bool canUseAnyBoolKernel(const at::Tensor& self);
TORCH_API void launchAnyBool(const at::Tensor& self, at::Tensor& out);
TORCH_API bool canUseMaxI64Kernel(const at::Tensor& self);
TORCH_API void launchMaxI64(const at::Tensor& self, at::Tensor& out);
TORCH_API bool canUseArgmaxF32Kernel(const at::Tensor& self, std::optional<int64_t> dim, bool keepdim);
TORCH_API void launchArgmaxF32(const at::Tensor& self, std::optional<int64_t> dim, bool keepdim, at::Tensor& out);
TORCH_API bool canUseIsinI64Kernel(
    const at::Tensor& elements,
    const at::Tensor& test_elements,
    bool assume_unique,
    bool invert);
TORCH_API void launchIsinI64(
    const at::Tensor& elements,
    const at::Tensor& test_elements,
    bool assume_unique,
    bool invert,
    at::Tensor& out);
TORCH_API void setKernelArtifacts(std::string kernel_path, std::string metadata_path, std::string data_path);

// pow.Tensor_Scalar: out[i] = base[i]^exponent  (float32, uses VLG2/VEX2 SFU)
TORCH_API bool canUsePowScalarKernel(const at::Tensor& self, const c10::Scalar& exponent);
TORCH_API void launchPowScalar(const at::Tensor& self, const c10::Scalar& exponent, at::Tensor& out);

// addcmul: out[i] = self[i] + value * t1[i] * t2[i]  (float32)
TORCH_API bool canUseAddcmulKernel(const at::Tensor& self, const at::Tensor& t1, const at::Tensor& t2, const c10::Scalar& value);
TORCH_API void launchAddcmul(const at::Tensor& self, const at::Tensor& t1, const at::Tensor& t2, const c10::Scalar& value, at::Tensor& out);

// tril: out = lower-triangular mask applied to self  (float32 or int64)
TORCH_API bool canUseTrilKernel(const at::Tensor& self, int64_t diagonal);
TORCH_API void launchTril(const at::Tensor& self, int64_t diagonal, at::Tensor& out);

// where: out[i] = condition[i] ? self[i] : other[i]  (float32 or int64)
TORCH_API bool canUseWhereKernel(const at::Tensor& condition, const at::Tensor& self, const at::Tensor& other);
TORCH_API void launchWhere(const at::Tensor& condition, const at::Tensor& self, const at::Tensor& other, at::Tensor& out);

// softmax: online row-wise softmax (float32), uses native_exp2 → VEX2_APPROX_F32
TORCH_API bool canUseSoftmaxKernel(const at::Tensor& self, int64_t dim, bool half_to_float);
TORCH_API void launchSoftmax(const at::Tensor& self, int64_t dim, bool half_to_float, at::Tensor& out);

// arange: out[i] = start + i * step
TORCH_API bool canUseArangeKernel(const c10::Scalar& start, const c10::Scalar& end, const c10::Scalar& step, const at::Tensor& out);
TORCH_API void launchArange(const c10::Scalar& start, const c10::Scalar& end, const c10::Scalar& step, at::Tensor& out);

// index_select: gather operation along one dimension
TORCH_API bool canUseIndexSelectKernel(const at::Tensor& self, int64_t dim, const at::Tensor& index);
TORCH_API void launchIndexSelect(const at::Tensor& self, int64_t dim, const at::Tensor& index, at::Tensor& out);

// isneginf: out[i] = isinf(self[i]) && self[i] < 0  (float32)
TORCH_API bool canUseIsNegInfKernel(const at::Tensor& self);
TORCH_API void launchIsNegInf(const at::Tensor& self, at::Tensor& out);

// all.out (dim): logical AND reduction over a single dimension
TORCH_API bool canUseAllDimKernel(const at::Tensor& self, int64_t dim, bool keepdim);
TORCH_API void launchAllDim(const at::Tensor& self, int64_t dim, bool keepdim, at::Tensor& out);

// gelu: out[i] = gelu(self[i])  (float32/fp16/bf16, SFU VGELU)
TORCH_API bool canUseGeluKernel(const at::Tensor& self, std::string_view approximate);
TORCH_API void launchGelu(const at::Tensor& self, at::Tensor& out);

// silu: out[i] = silu(self[i])  (float32/fp16/bf16, SFU VSILU)
TORCH_API bool canUseSiluKernel(const at::Tensor& self);
TORCH_API void launchSilu(const at::Tensor& self, at::Tensor& out);

// rsqrt: out[i] = 1/sqrt(self[i])  (float32, SFU VRSQRT)
TORCH_API bool canUseRsqrtKernel(const at::Tensor& self);
TORCH_API void launchRsqrt(const at::Tensor& self, at::Tensor& out);

// dtype conversion: device-side FP32↔FP16/BF16 via vcvt
TORCH_API bool canUseConvertKernel(const at::Tensor& src, c10::ScalarType dst_dtype);
TORCH_API void launchConvert(const at::Tensor& src, at::Tensor& dst);

// native_layer_norm: per-row normalization  (float32)
TORCH_API bool canUseLayerNormKernel(
    const at::Tensor& input,
    c10::IntArrayRef normalized_shape,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias);
TORCH_API void launchLayerNorm(
    const at::Tensor& input,
    c10::IntArrayRef normalized_shape,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias,
    double eps,
    at::Tensor& output,
    at::Tensor& mean_out,
    at::Tensor& rstd_out);

} // namespace at::ventus::runtime
