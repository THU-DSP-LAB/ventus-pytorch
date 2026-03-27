#include <ATen/ventus/ventus_runtime_internal.h>
#include <ATen/ventus/VentusRuntime.h>
#include <ATen/Tensor.h>

#include <c10/util/Exception.h>

#include <array>
#include <cstdint>
#include <mutex>
#include <vector>

namespace at::ventus::runtime {
namespace {

bool canUseCompareScalarLongKernelCommon(const at::Tensor& self, const c10::Scalar& other) {
  if (self.device().type() != c10::DeviceType::Ventus) return false;
  if (self.scalar_type() != c10::ScalarType::Long) return false;
  if (!other.isIntegral(false)) return false;
  if (!self.is_contiguous()) return false;
  if (self.storage_offset() != 0) return false;
  return self.numel() > 0;
}

bool canUseCompareScalarFloatKernelCommon(const at::Tensor& self, const c10::Scalar& other) {
  if (self.device().type() != c10::DeviceType::Ventus) return false;
  if (self.scalar_type() != c10::ScalarType::Float) return false;
  if (!other.isFloatingPoint() && !other.isIntegral(false)) return false;
  if (!self.is_contiguous()) return false;
  if (self.storage_offset() != 0) return false;
  return self.numel() > 0;
}

void launchCompareScalarLongKernelCommon(
    const at::Tensor& self,
    const c10::Scalar& other,
    at::Tensor& out,
    const char* op_name,
    const char* missing_metadata_msg,
    const char* kernel_name) {
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot(op_name).mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked(op_name);
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  const auto [wf_size, wg_size] = effectiveVecAddConfig(artifact);
  validateAddProfileConsistency(resolved_artifacts, artifact, wf_size, wg_size);
  const uint64_t local_threads = wf_size * wg_size;
  const uint64_t numel = static_cast<uint64_t>(self.numel());

  auto scalar_data_ptr = allocateDataPtr(sizeof(int64_t), 0);
  auto arg_data_ptr = allocateDataPtr(4 * sizeof(uint32_t), 0);
  auto metadata_data_ptr = allocateDataPtr(bufferSizeForBase(artifact, artifact.metadata_base_address), 0);
  auto pds_data_ptr = allocateDataPtr(bufferAllocSizeForBase(artifact, artifact.pds_base_address), 0);

  const int64_t scalar_value = other.toLong();
  copyH2D(bufferFromDataPtr(scalar_data_ptr), &scalar_value, sizeof(scalar_value));

  uint32_t arg_words[4] = {
      static_cast<uint32_t>(bufferFromTensor(self).device_address),
      static_cast<uint32_t>(bufferFromDataPtr(scalar_data_ptr).device_address),
      static_cast<uint32_t>(bufferFromTensor(out).device_address),
      static_cast<uint32_t>(numel),
  };
  copyH2D(bufferFromDataPtr(arg_data_ptr), arg_words, sizeof(arg_words));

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
  TORCH_CHECK(!metadata_words.empty(), missing_metadata_msg);
  metadata_words[1] = static_cast<uint32_t>(bufferFromDataPtr(arg_data_ptr).device_address);
  if (metadata_words.size() > 3) metadata_words[3] = static_cast<uint32_t>(numel);
  if (metadata_words.size() > 6) metadata_words[6] = static_cast<uint32_t>(local_threads);
  if (metadata_words.size() > 12) metadata_words[12] = 0;
  if (metadata_words.size() > 13) metadata_words[13] = 0;
  copyH2D(bufferFromDataPtr(metadata_data_ptr), metadata_words.data(), metadata_words.size() * sizeof(uint32_t));

  VentusLaunchDesc desc{};
  desc.kernel_id = artifact.kernel_id;
  desc.kernel_size = {(numel + local_threads - 1) / local_threads, 1, 1};
  desc.wf_size = wf_size;
  desc.wg_size = wg_size;
  desc.metadata_base_address = bufferFromDataPtr(metadata_data_ptr).device_address;
  desc.lds_size = artifact.lds_size;
  desc.pds_size = artifact.pds_size;
  desc.sgpr_usage = artifact.sgpr_usage;
  desc.vgpr_usage = artifact.vgpr_usage;
  desc.pds_base_address = bufferFromDataPtr(pds_data_ptr).device_address;
  desc.kernel_name = kernel_name;
  launchKernel(desc);
  wait();
}

void launchCompareScalarFloatKernelCommon(
    const at::Tensor& self,
    const c10::Scalar& other,
    at::Tensor& out,
    const char* op_name,
    const char* missing_metadata_msg,
    const char* kernel_name) {
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot(op_name).mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked(op_name);
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  const auto [wf_size, wg_size] = effectiveVecAddConfig(artifact);
  validateAddProfileConsistency(resolved_artifacts, artifact, wf_size, wg_size);
  const uint64_t local_threads = wf_size * wg_size;
  const uint64_t numel = static_cast<uint64_t>(self.numel());

  auto scalar_data_ptr = allocateDataPtr(sizeof(float), 0);
  auto arg_data_ptr = allocateDataPtr(4 * sizeof(uint32_t), 0);
  auto metadata_data_ptr = allocateDataPtr(bufferSizeForBase(artifact, artifact.metadata_base_address), 0);
  auto pds_data_ptr = allocateDataPtr(bufferAllocSizeForBase(artifact, artifact.pds_base_address), 0);

  const float scalar_value = other.to<float>();
  copyH2D(bufferFromDataPtr(scalar_data_ptr), &scalar_value, sizeof(scalar_value));

  uint32_t arg_words[4] = {
      static_cast<uint32_t>(bufferFromTensor(self).device_address),
      static_cast<uint32_t>(bufferFromDataPtr(scalar_data_ptr).device_address),
      static_cast<uint32_t>(bufferFromTensor(out).device_address),
      static_cast<uint32_t>(numel),
  };
  copyH2D(bufferFromDataPtr(arg_data_ptr), arg_words, sizeof(arg_words));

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
  TORCH_CHECK(!metadata_words.empty(), missing_metadata_msg);
  metadata_words[1] = static_cast<uint32_t>(bufferFromDataPtr(arg_data_ptr).device_address);
  if (metadata_words.size() > 3) metadata_words[3] = static_cast<uint32_t>(numel);
  if (metadata_words.size() > 6) metadata_words[6] = static_cast<uint32_t>(local_threads);
  if (metadata_words.size() > 12) metadata_words[12] = 0;
  if (metadata_words.size() > 13) metadata_words[13] = 0;
  copyH2D(bufferFromDataPtr(metadata_data_ptr), metadata_words.data(), metadata_words.size() * sizeof(uint32_t));

  VentusLaunchDesc desc{};
  desc.kernel_id = artifact.kernel_id;
  desc.kernel_size = {(numel + local_threads - 1) / local_threads, 1, 1};
  desc.wf_size = wf_size;
  desc.wg_size = wg_size;
  desc.metadata_base_address = bufferFromDataPtr(metadata_data_ptr).device_address;
  desc.lds_size = artifact.lds_size;
  desc.pds_size = artifact.pds_size;
  desc.sgpr_usage = artifact.sgpr_usage;
  desc.vgpr_usage = artifact.vgpr_usage;
  desc.pds_base_address = bufferFromDataPtr(pds_data_ptr).device_address;
  desc.kernel_name = kernel_name;
  launchKernel(desc);
  wait();
}

} // namespace

bool computeBoolBroadcastShape(
    const at::Tensor& self,
    const at::Tensor& other,
    std::array<uint32_t, 4>& out_sizes) {
  out_sizes = {1, 1, 1, 1};
  const int64_t ndim = std::max(self.dim(), other.dim());
  if (ndim > 4) {
    return false;
  }
  const int64_t offset = 4 - ndim;
  for (int64_t index = 0; index < ndim; ++index) {
    const int64_t self_dim = self.dim() - ndim + index;
    const int64_t other_dim = other.dim() - ndim + index;
    const int64_t self_size = self_dim >= 0 ? self.size(self_dim) : 1;
    const int64_t other_size = other_dim >= 0 ? other.size(other_dim) : 1;
    if (self_size != other_size && self_size != 1 && other_size != 1) {
      return false;
    }
    out_sizes[static_cast<size_t>(offset + index)] =
        static_cast<uint32_t>(std::max(self_size, other_size));
  }
  return true;
}

std::array<uint32_t, 4> canonicalBroadcastStrides(
    const at::Tensor& tensor,
    const std::array<uint32_t, 4>& out_sizes,
    int64_t out_ndim) {
  std::array<uint32_t, 4> strides{0, 0, 0, 0};
  const int64_t offset = 4 - out_ndim;
  for (int64_t index = 0; index < out_ndim; ++index) {
    const int64_t tensor_dim = tensor.dim() - out_ndim + index;
    const int64_t out_index = offset + index;
    const int64_t tensor_size = tensor_dim >= 0 ? tensor.size(tensor_dim) : 1;
    int64_t stride = tensor_dim >= 0 ? tensor.stride(tensor_dim) : 0;
    if (tensor_size == 1 && out_sizes[static_cast<size_t>(out_index)] != 1) {
      stride = 0;
    }
    strides[static_cast<size_t>(out_index)] = static_cast<uint32_t>(stride);
  }
  return strides;
}

uint64_t productOfBroadcastSizes(const std::array<uint32_t, 4>& out_sizes) {
  uint64_t numel = 1;
  for (const auto size : out_sizes) {
    numel *= static_cast<uint64_t>(size);
  }
  return numel;
}

bool canUseEqScalarKernel(const at::Tensor& self, const c10::Scalar& other) {
  return canUseCompareScalarLongKernelCommon(self, other);
}

bool canUseNeScalarKernel(const at::Tensor& self, const c10::Scalar& other) {
  return canUseCompareScalarLongKernelCommon(self, other);
}

bool canUseNeTensorKernel(const at::Tensor& self, const at::Tensor& other) {
  if (self.device().type() != c10::DeviceType::Ventus ||
      other.device().type() != c10::DeviceType::Ventus) {
    return false;
  }
  if (self.scalar_type() != c10::ScalarType::Long ||
      other.scalar_type() != c10::ScalarType::Long) {
    return false;
  }
  if (!self.sizes().equals(other.sizes()) ||
      !self.strides().equals(other.strides())) {
    return false;
  }
  if (!self.is_contiguous() || !other.is_contiguous()) {
    return false;
  }
  if (self.storage_offset() != 0 || other.storage_offset() != 0) {
    return false;
  }
  return self.numel() > 0;
}

bool canUseBitwiseNotBoolKernel(const at::Tensor& self) {
  if (self.device().type() != c10::DeviceType::Ventus) return false;
  if (self.scalar_type() != c10::ScalarType::Bool) return false;
  if (!self.is_contiguous()) return false;
  if (self.storage_offset() != 0) return false;
  return self.numel() > 0;
}

bool canUseLtScalarKernel(const at::Tensor& self, const c10::Scalar& other) {
  return canUseCompareScalarLongKernelCommon(self, other) ||
      canUseCompareScalarFloatKernelCommon(self, other);
}

bool canUseRsubScalarKernel(const at::Tensor& self, const c10::Scalar& other, const c10::Scalar& alpha) {
  if (!canUseCompareScalarLongKernelCommon(self, other)) {
    return false;
  }
  return alpha.isIntegral(false);
}

bool canUseBitwiseOrBoolKernel(const at::Tensor& self, const at::Tensor& other) {
  if (self.device().type() != c10::DeviceType::Ventus ||
      other.device().type() != c10::DeviceType::Ventus) {
    return false;
  }
  if (self.scalar_type() != c10::ScalarType::Bool ||
      other.scalar_type() != c10::ScalarType::Bool) {
    return false;
  }
  if (!self.sizes().equals(other.sizes()) ||
      !self.strides().equals(other.strides())) {
    return false;
  }
  if (!self.is_contiguous() || !other.is_contiguous()) {
    return false;
  }
  if (self.storage_offset() != 0 || other.storage_offset() != 0) {
    return false;
  }
  return self.numel() > 0;
}

bool canUseBitwiseAndBoolKernel(const at::Tensor& self, const at::Tensor& other) {
  if (self.device().type() != c10::DeviceType::Ventus ||
      other.device().type() != c10::DeviceType::Ventus) {
    return false;
  }
  if (self.scalar_type() != c10::ScalarType::Bool ||
      other.scalar_type() != c10::ScalarType::Bool) {
    return false;
  }
  if (!self.is_contiguous() || !other.is_contiguous()) {
    return false;
  }
  if (self.storage_offset() != 0 || other.storage_offset() != 0) {
    return false;
  }
  if (self.numel() <= 0 || other.numel() <= 0) {
    return false;
  }
  std::array<uint32_t, 4> out_sizes{};
  return computeBoolBroadcastShape(self, other, out_sizes);
}

bool canUseBitwiseAndI64BoolKernel(const at::Tensor& self, const at::Tensor& other) {
  if (self.device().type() != c10::DeviceType::Ventus ||
      other.device().type() != c10::DeviceType::Ventus) {
    return false;
  }
  if (self.scalar_type() != c10::ScalarType::Long ||
      other.scalar_type() != c10::ScalarType::Bool) {
    return false;
  }
  if (!self.sizes().equals(other.sizes()) ||
      !self.strides().equals(other.strides())) {
    return false;
  }
  if (!self.is_contiguous() || !other.is_contiguous()) {
    return false;
  }
  if (self.storage_offset() != 0 || other.storage_offset() != 0) {
    return false;
  }
  return self.numel() > 0;
}

bool canUseMaskedFillI64BoolScalarKernel(const at::Tensor& self, const at::Tensor& mask, const c10::Scalar& value) {
  if (self.device().type() != c10::DeviceType::Ventus ||
      mask.device().type() != c10::DeviceType::Ventus) {
    return false;
  }
  if (self.scalar_type() != c10::ScalarType::Long ||
      mask.scalar_type() != c10::ScalarType::Bool) {
    return false;
  }
  if (!value.isIntegral(false)) {
    return false;
  }
  if (!self.sizes().equals(mask.sizes()) ||
      !self.strides().equals(mask.strides())) {
    return false;
  }
  if (!self.is_contiguous() || !mask.is_contiguous()) {
    return false;
  }
  if (self.storage_offset() != 0 || mask.storage_offset() != 0) {
    return false;
  }
  return self.numel() > 0;
}

bool canUseIsinI64Kernel(
    const at::Tensor& elements,
    const at::Tensor& test_elements,
    bool /*assume_unique*/,
    bool /*invert*/) {
  if (elements.device().type() != c10::DeviceType::Ventus ||
      test_elements.device().type() != c10::DeviceType::Ventus) {
    return false;
  }
  if (elements.scalar_type() != c10::ScalarType::Long ||
      test_elements.scalar_type() != c10::ScalarType::Long) {
    return false;
  }
  if (!elements.is_contiguous() || !test_elements.is_contiguous()) {
    return false;
  }
  if (elements.storage_offset() != 0 || test_elements.storage_offset() != 0) {
    return false;
  }
  if (elements.numel() <= 0 || test_elements.numel() <= 0) {
    return false;
  }
  return test_elements.dim() <= 1;
}

bool canUseIsNegInfKernel(const at::Tensor& self) {
  if (self.device().type() != c10::DeviceType::Ventus) return false;
  if (self.scalar_type() != c10::ScalarType::Float) return false;
  if (!self.is_contiguous()) return false;
  if (self.storage_offset() != 0) return false;
  return self.numel() > 0;
}

void launchEqScalar(const at::Tensor& self, const c10::Scalar& other, at::Tensor& out) {
  TORCH_CHECK(
      canUseEqScalarKernel(self, other),
      "Ventus runtime eq.Scalar kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus &&
          out.scalar_type() == c10::ScalarType::Bool &&
          out.is_contiguous() &&
          out.storage_offset() == 0,
      "Ventus runtime eq.Scalar expects contiguous bool output on Ventus");
  launchCompareScalarLongKernelCommon(
      self, other, out,
      "eq_scalar",
      "Ventus veceqscalar metadata buffer payload was not found in .data file",
      "veceqscalar_i64");
}

void launchNeScalar(const at::Tensor& self, const c10::Scalar& other, at::Tensor& out) {
  TORCH_CHECK(
      canUseNeScalarKernel(self, other),
      "Ventus runtime ne.Scalar kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus &&
          out.scalar_type() == c10::ScalarType::Bool &&
          out.is_contiguous() &&
          out.storage_offset() == 0,
      "Ventus runtime ne.Scalar expects contiguous bool output on Ventus");
  launchCompareScalarLongKernelCommon(
      self, other, out,
      "ne_scalar",
      "Ventus vecnescalar metadata buffer payload was not found in .data file",
      "vecnescalar_i64");
}

void launchNeTensor(const at::Tensor& self, const at::Tensor& other, at::Tensor& out) {
  TORCH_CHECK(
      canUseNeTensorKernel(self, other),
      "Ventus runtime ne.Tensor kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus &&
          out.scalar_type() == c10::ScalarType::Bool &&
          out.is_contiguous() &&
          out.storage_offset() == 0,
      "Ventus runtime ne.Tensor expects contiguous bool output on Ventus");
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("ne_tensor").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("ne_tensor");
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  launchFlatKernelCommon(
      resolved_artifacts, artifact, artifact_words,
      {
          static_cast<uint32_t>(bufferFromTensor(self).device_address),
          static_cast<uint32_t>(bufferFromTensor(other).device_address),
          static_cast<uint32_t>(bufferFromTensor(out).device_address),
          static_cast<uint32_t>(self.numel()),
      },
      static_cast<uint64_t>(self.numel()),
      "Ventus vecnetensor metadata buffer payload was not found in .data file",
      "vecnetensor_i64");
}

void launchBitwiseNotBool(const at::Tensor& self, at::Tensor& out) {
  TORCH_CHECK(
      canUseBitwiseNotBoolKernel(self),
      "Ventus runtime bitwise_not(bool) kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus &&
          out.scalar_type() == c10::ScalarType::Bool &&
          out.is_contiguous() &&
          out.storage_offset() == 0,
      "Ventus runtime bitwise_not(bool) expects contiguous bool output on Ventus");
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("bitwise_not_bool").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("bitwise_not_bool");
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  const auto [wf_size, wg_size] = effectiveVecAddConfig(artifact);
  validateAddProfileConsistency(resolved_artifacts, artifact, wf_size, wg_size);
  const uint64_t local_threads = wf_size * wg_size;
  const uint64_t numel = static_cast<uint64_t>(self.numel());

  auto arg_data_ptr = allocateDataPtr(3 * sizeof(uint32_t), 0);
  auto metadata_data_ptr = allocateDataPtr(bufferSizeForBase(artifact, artifact.metadata_base_address), 0);
  auto pds_data_ptr = allocateDataPtr(bufferAllocSizeForBase(artifact, artifact.pds_base_address), 0);

  uint32_t arg_words[3] = {
      static_cast<uint32_t>(bufferFromTensor(self).device_address),
      static_cast<uint32_t>(bufferFromTensor(out).device_address),
      static_cast<uint32_t>(numel),
  };
  copyH2D(bufferFromDataPtr(arg_data_ptr), arg_words, sizeof(arg_words));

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
  TORCH_CHECK(!metadata_words.empty(), "Ventus vecbitwisenotbool metadata buffer payload was not found in .data file");
  metadata_words[1] = static_cast<uint32_t>(bufferFromDataPtr(arg_data_ptr).device_address);
  if (metadata_words.size() > 3) metadata_words[3] = static_cast<uint32_t>(numel);
  if (metadata_words.size() > 6) metadata_words[6] = static_cast<uint32_t>(local_threads);
  if (metadata_words.size() > 12) metadata_words[12] = 0;
  if (metadata_words.size() > 13) metadata_words[13] = 0;
  copyH2D(bufferFromDataPtr(metadata_data_ptr), metadata_words.data(), metadata_words.size() * sizeof(uint32_t));

  VentusLaunchDesc desc{};
  desc.kernel_id = artifact.kernel_id;
  desc.kernel_size = {(numel + local_threads - 1) / local_threads, 1, 1};
  desc.wf_size = wf_size;
  desc.wg_size = wg_size;
  desc.metadata_base_address = bufferFromDataPtr(metadata_data_ptr).device_address;
  desc.lds_size = artifact.lds_size;
  desc.pds_size = artifact.pds_size;
  desc.sgpr_usage = artifact.sgpr_usage;
  desc.vgpr_usage = artifact.vgpr_usage;
  desc.pds_base_address = bufferFromDataPtr(pds_data_ptr).device_address;
  desc.kernel_name = "vecbitwisenotbool";
  launchKernel(desc);
  wait();
}

void launchLtScalar(const at::Tensor& self, const c10::Scalar& other, at::Tensor& out) {
  TORCH_CHECK(
      canUseLtScalarKernel(self, other),
      "Ventus runtime lt.Scalar kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus &&
          out.scalar_type() == c10::ScalarType::Bool &&
          out.is_contiguous() &&
          out.storage_offset() == 0,
      "Ventus runtime lt.Scalar expects contiguous bool output on Ventus");
  if (self.scalar_type() == c10::ScalarType::Long) {
    launchCompareScalarLongKernelCommon(
        self, other, out,
        "lt_scalar",
        "Ventus vecltscalar metadata buffer payload was not found in .data file",
        "vecltscalar_i64");
    return;
  }
  if (self.scalar_type() == c10::ScalarType::Float) {
    launchCompareScalarFloatKernelCommon(
        self, other, out,
        "lt_scalar_f32",
        "Ventus vecltscalarf32 metadata buffer payload was not found in .data file",
        "vecltscalar_f32");
    return;
  }
  TORCH_CHECK(false, "Ventus runtime lt.Scalar unsupported dtype ", self.scalar_type());
}

void launchRsubScalar(const at::Tensor& self, const c10::Scalar& other, const c10::Scalar& alpha, at::Tensor& out) {
  TORCH_CHECK(
      canUseRsubScalarKernel(self, other, alpha),
      "Ventus runtime rsub.Scalar kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus &&
          out.scalar_type() == c10::ScalarType::Long &&
          out.is_contiguous() &&
          out.storage_offset() == 0,
      "Ventus runtime rsub.Scalar expects contiguous int64 output on Ventus");
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("rsub_scalar").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("rsub_scalar");
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);

  const int64_t scalar_value = other.toLong();
  const int64_t alpha_value = alpha.toLong();
  auto scalar_data_ptr = allocateDataPtr(sizeof(int64_t), 0);
  auto alpha_data_ptr = allocateDataPtr(sizeof(int64_t), 0);
  copyH2D(bufferFromDataPtr(scalar_data_ptr), &scalar_value, sizeof(scalar_value));
  copyH2D(bufferFromDataPtr(alpha_data_ptr), &alpha_value, sizeof(alpha_value));

  launchFlatKernelCommon(
      resolved_artifacts, artifact, artifact_words,
      {
          static_cast<uint32_t>(bufferFromTensor(self).device_address),
          static_cast<uint32_t>(bufferFromDataPtr(scalar_data_ptr).device_address),
          static_cast<uint32_t>(bufferFromDataPtr(alpha_data_ptr).device_address),
          static_cast<uint32_t>(bufferFromTensor(out).device_address),
          static_cast<uint32_t>(self.numel()),
      },
      static_cast<uint64_t>(self.numel()),
      "Ventus vecrsubscalar metadata buffer payload was not found in .data file",
      "vecrsubscalar_i64");
}

void launchBitwiseOrBool(const at::Tensor& self, const at::Tensor& other, at::Tensor& out) {
  TORCH_CHECK(
      canUseBitwiseOrBoolKernel(self, other),
      "Ventus runtime bitwise_or(bool) kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus &&
          out.scalar_type() == c10::ScalarType::Bool &&
          out.is_contiguous() &&
          out.storage_offset() == 0,
      "Ventus runtime bitwise_or(bool) expects contiguous bool output on Ventus");
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("bitwise_or_bool").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("bitwise_or_bool");
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  launchFlatKernelCommon(
      resolved_artifacts, artifact, artifact_words,
      {
          static_cast<uint32_t>(bufferFromTensor(self).device_address),
          static_cast<uint32_t>(bufferFromTensor(other).device_address),
          static_cast<uint32_t>(bufferFromTensor(out).device_address),
          static_cast<uint32_t>(self.numel()),
      },
      static_cast<uint64_t>(self.numel()),
      "Ventus vecbitwiseorbool metadata buffer payload was not found in .data file",
      "vecbitwiseorbool");
}

void launchBitwiseAndBool(const at::Tensor& self, const at::Tensor& other, at::Tensor& out) {
  TORCH_CHECK(
      canUseBitwiseAndBoolKernel(self, other),
      "Ventus runtime bitwise_and(bool) kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus &&
          out.scalar_type() == c10::ScalarType::Bool &&
          out.is_contiguous() &&
          out.storage_offset() == 0,
      "Ventus runtime bitwise_and(bool) expects contiguous bool output on Ventus");
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("bitwise_and_bool").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("bitwise_and_bool");
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  std::array<uint32_t, 4> out_sizes{};
  TORCH_CHECK(
      computeBoolBroadcastShape(self, other, out_sizes),
      "Ventus runtime bitwise_and(bool) broadcast shape is not supported");
  const int64_t out_ndim = std::max(self.dim(), other.dim());
  const auto self_strides = canonicalBroadcastStrides(self, out_sizes, out_ndim);
  const auto other_strides = canonicalBroadcastStrides(other, out_sizes, out_ndim);
  const uint64_t output_numel = productOfBroadcastSizes(out_sizes);
  std::vector<uint32_t> arg_words;
  arg_words.reserve(16);
  arg_words.push_back(static_cast<uint32_t>(bufferFromTensor(self).device_address));
  arg_words.push_back(static_cast<uint32_t>(bufferFromTensor(other).device_address));
  arg_words.push_back(static_cast<uint32_t>(bufferFromTensor(out).device_address));
  arg_words.push_back(static_cast<uint32_t>(output_numel));
  arg_words.push_back(out_sizes[0]);
  arg_words.push_back(out_sizes[1]);
  arg_words.push_back(out_sizes[2]);
  arg_words.push_back(out_sizes[3]);
  arg_words.push_back(self_strides[0]);
  arg_words.push_back(self_strides[1]);
  arg_words.push_back(self_strides[2]);
  arg_words.push_back(self_strides[3]);
  arg_words.push_back(other_strides[0]);
  arg_words.push_back(other_strides[1]);
  arg_words.push_back(other_strides[2]);
  arg_words.push_back(other_strides[3]);
  launchFlatKernelCommon(
      resolved_artifacts, artifact, artifact_words,
      arg_words,
      output_numel,
      "Ventus vecbitwiseandbool metadata buffer payload was not found in .data file",
      "vecbitwiseandbool");
}

void launchBitwiseAndI64Bool(const at::Tensor& self, const at::Tensor& other, at::Tensor& out) {
  TORCH_CHECK(
      canUseBitwiseAndI64BoolKernel(self, other),
      "Ventus runtime bitwise_and(i64,bool) kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus &&
          out.scalar_type() == c10::ScalarType::Long &&
          out.is_contiguous() &&
          out.storage_offset() == 0,
      "Ventus runtime bitwise_and(i64,bool) expects contiguous int64 output on Ventus");
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("bitwise_and_i64_bool").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("bitwise_and_i64_bool");
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  launchFlatKernelCommon(
      resolved_artifacts, artifact, artifact_words,
      {
          static_cast<uint32_t>(bufferFromTensor(self).device_address),
          static_cast<uint32_t>(bufferFromTensor(other).device_address),
          static_cast<uint32_t>(bufferFromTensor(out).device_address),
          static_cast<uint32_t>(self.numel()),
      },
      static_cast<uint64_t>(self.numel()),
      "Ventus vecbitwiseandi64bool metadata buffer payload was not found in .data file",
      "vecbitwiseandi64bool");
}

void launchMaskedFillI64BoolScalar(const at::Tensor& self, const at::Tensor& mask, const c10::Scalar& value, at::Tensor& out) {
  TORCH_CHECK(
      canUseMaskedFillI64BoolScalarKernel(self, mask, value),
      "Ventus runtime masked_fill.Scalar kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus &&
          out.scalar_type() == c10::ScalarType::Long &&
          out.is_contiguous() &&
          out.storage_offset() == 0,
      "Ventus runtime masked_fill.Scalar expects contiguous int64 output on Ventus");
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("masked_fill_i64_bool").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("masked_fill_i64_bool");
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);

  const int64_t fill_value = value.toLong();
  auto scalar_data_ptr = allocateDataPtr(sizeof(int64_t), 0);
  copyH2D(bufferFromDataPtr(scalar_data_ptr), &fill_value, sizeof(fill_value));

  launchFlatKernelCommon(
      resolved_artifacts, artifact, artifact_words,
      {
          static_cast<uint32_t>(bufferFromTensor(self).device_address),
          static_cast<uint32_t>(bufferFromTensor(mask).device_address),
          static_cast<uint32_t>(bufferFromDataPtr(scalar_data_ptr).device_address),
          static_cast<uint32_t>(bufferFromTensor(out).device_address),
          static_cast<uint32_t>(self.numel()),
      },
      static_cast<uint64_t>(self.numel()),
      "Ventus vecmaskedfilli64bool metadata buffer payload was not found in .data file",
      "vecmaskedfilli64bool");
}

void launchIsinI64(
    const at::Tensor& elements,
    const at::Tensor& test_elements,
    bool assume_unique,
    bool invert,
    at::Tensor& out) {
  TORCH_CHECK(
      canUseIsinI64Kernel(elements, test_elements, assume_unique, invert),
      "Ventus runtime isin kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus &&
          out.scalar_type() == c10::ScalarType::Bool &&
          out.is_contiguous() &&
          out.storage_offset() == 0,
      "Ventus runtime isin expects contiguous bool output on Ventus");
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("isin_i64").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("isin_i64");
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  launchFlatKernelCommon(
      resolved_artifacts, artifact, artifact_words,
      {
          static_cast<uint32_t>(bufferFromTensor(elements).device_address),
          static_cast<uint32_t>(bufferFromTensor(test_elements).device_address),
          static_cast<uint32_t>(bufferFromTensor(out).device_address),
          static_cast<uint32_t>(elements.numel()),
          static_cast<uint32_t>(test_elements.numel()),
          static_cast<uint32_t>(invert ? 1 : 0),
      },
      static_cast<uint64_t>(elements.numel()),
      "Ventus vecisini64 metadata buffer payload was not found in .data file",
      "vecisini64");
}

void launchIsNegInf(const at::Tensor& self, at::Tensor& out) {
  TORCH_CHECK(
      canUseIsNegInfKernel(self),
      "Ventus runtime isneginf kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus &&
          out.scalar_type() == c10::ScalarType::Bool &&
          out.is_contiguous() &&
          out.storage_offset() == 0,
      "Ventus runtime isneginf expects contiguous bool output on Ventus");
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("isneginf_f32").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("isneginf_f32");
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  launchFlatKernelCommon(
      resolved_artifacts, artifact, artifact_words,
      {
          static_cast<uint32_t>(bufferFromTensor(self).device_address),
          static_cast<uint32_t>(bufferFromTensor(out).device_address),
          static_cast<uint32_t>(self.numel()),
      },
      static_cast<uint64_t>(self.numel()),
      "Ventus vecisneginff32 metadata buffer payload was not found in .data file",
      "vecisneginff32");
}

} // namespace at::ventus::runtime
