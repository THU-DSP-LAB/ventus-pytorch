#include <ATen/ventus/ventus_runtime_internal.h>
#include <ATen/ventus/VentusRuntime.h>
#include <ATen/Tensor.h>

#include <c10/util/Exception.h>

#include <cstdint>
#include <mutex>
#include <vector>

namespace at::ventus::runtime {

bool canUseAddKernel(const at::Tensor& self, const at::Tensor& other, const c10::Scalar& alpha) {
  if (self.device().type() != c10::DeviceType::Ventus || other.device().type() != c10::DeviceType::Ventus) return false;
  const auto dt = self.scalar_type();
  if (dt != c10::ScalarType::Float && dt != c10::ScalarType::Half && dt != c10::ScalarType::BFloat16) return false;
  if (other.scalar_type() != dt) return false;
  if (alpha.to<float>() != 1.0f) return false;
  if (!self.sizes().equals(other.sizes()) || !self.strides().equals(other.strides())) return false;
  if (!self.is_contiguous() || !other.is_contiguous()) return false;
  if (self.storage_offset() != 0 || other.storage_offset() != 0) return false;
  if (dt != c10::ScalarType::Float && self.numel() % 2 != 0) return false;
  const int64_t work_items = dt == c10::ScalarType::Float ? self.numel() : self.numel() / 2;
  return work_items > 0 &&
      (work_items % static_cast<int64_t>(effectiveFlatLocalThreads())) == 0;
}

bool canUseMulKernel(const at::Tensor& self, const at::Tensor& other) {
  if (self.device().type() != c10::DeviceType::Ventus || other.device().type() != c10::DeviceType::Ventus) return false;
  const auto dt = self.scalar_type();
  if (dt != c10::ScalarType::Float && dt != c10::ScalarType::Half && dt != c10::ScalarType::BFloat16) return false;
  if (other.scalar_type() != dt) return false;
  if (!self.sizes().equals(other.sizes()) || !self.strides().equals(other.strides())) return false;
  if (!self.is_contiguous() || !other.is_contiguous()) return false;
  if (self.storage_offset() != 0 || other.storage_offset() != 0) return false;
  if (dt != c10::ScalarType::Float && self.numel() % 2 != 0) return false;
  const int64_t work_items = dt == c10::ScalarType::Float ? self.numel() : self.numel() / 2;
  return work_items > 0 &&
      (work_items % static_cast<int64_t>(effectiveFlatLocalThreads())) == 0;
}

bool canUseSubKernel(const at::Tensor& self, const at::Tensor& other, const c10::Scalar& alpha) {
  if (self.device().type() != c10::DeviceType::Ventus || other.device().type() != c10::DeviceType::Ventus) return false;
  const auto dt = self.scalar_type();
  if (dt != c10::ScalarType::Float && dt != c10::ScalarType::Half && dt != c10::ScalarType::BFloat16) return false;
  if (other.scalar_type() != dt) return false;
  if (alpha.to<float>() != 1.0f) return false;
  if (!self.sizes().equals(other.sizes()) || !self.strides().equals(other.strides())) return false;
  if (!self.is_contiguous() || !other.is_contiguous()) return false;
  if (self.storage_offset() != 0 || other.storage_offset() != 0) return false;
  if (dt != c10::ScalarType::Float && self.numel() % 2 != 0) return false;
  const int64_t work_items = dt == c10::ScalarType::Float ? self.numel() : self.numel() / 2;
  return work_items > 0 &&
      (work_items % static_cast<int64_t>(effectiveFlatLocalThreads())) == 0;
}

bool canUseDivKernel(const at::Tensor& self, const at::Tensor& other) {
  if (self.device().type() != c10::DeviceType::Ventus || other.device().type() != c10::DeviceType::Ventus) return false;
  const auto dt = self.scalar_type();
  if (dt != c10::ScalarType::Float && dt != c10::ScalarType::Half && dt != c10::ScalarType::BFloat16) return false;
  if (other.scalar_type() != dt) return false;
  if (!self.sizes().equals(other.sizes()) || !self.strides().equals(other.strides())) return false;
  if (!self.is_contiguous() || !other.is_contiguous()) return false;
  if (self.storage_offset() != 0 || other.storage_offset() != 0) return false;
  if (dt != c10::ScalarType::Float && self.numel() % 2 != 0) return false;
  const int64_t work_items = dt == c10::ScalarType::Float ? self.numel() : self.numel() / 2;
  return work_items > 0 &&
      (work_items % static_cast<int64_t>(effectiveFlatLocalThreads())) == 0;
}

bool canUseReluKernel(const at::Tensor& self) {
  if (self.device().type() != c10::DeviceType::Ventus) return false;
  if (self.scalar_type() != c10::ScalarType::Float) return false;
  if (!self.is_contiguous()) return false;
  if (self.storage_offset() != 0) return false;
  return self.numel() > 0 &&
      (self.numel() % static_cast<int64_t>(effectiveFlatLocalThreads())) == 0;
}

bool canUseTanhKernel(const at::Tensor& self) {
  if (self.device().type() != c10::DeviceType::Ventus) return false;
  if (self.scalar_type() != c10::ScalarType::Float) return false;
  if (!self.is_contiguous()) return false;
  if (self.storage_offset() != 0) return false;
  return self.numel() > 0;
}

bool canUseNegKernel(const at::Tensor& self) {
  if (self.device().type() != c10::DeviceType::Ventus) return false;
  const auto dt = self.scalar_type();
  if (dt != c10::ScalarType::Float && dt != c10::ScalarType::Half && dt != c10::ScalarType::BFloat16) return false;
  if (!self.is_contiguous()) return false;
  if (self.storage_offset() != 0) return false;
  if (dt != c10::ScalarType::Float && self.numel() % 2 != 0) return false;
  const int64_t work_items = dt == c10::ScalarType::Float ? self.numel() : self.numel() / 2;
  return work_items > 0 &&
      (work_items % static_cast<int64_t>(effectiveFlatLocalThreads())) == 0;
}

bool canUsePowScalarKernel(const at::Tensor& self, const c10::Scalar& /*exponent*/) {
  if (self.device().type() != c10::DeviceType::Ventus) return false;
  if (self.scalar_type() != c10::ScalarType::Float) return false;
  if (!self.is_contiguous()) return false;
  if (self.storage_offset() != 0) return false;
  return self.numel() > 0;
}

bool canUseAddcmulKernel(
    const at::Tensor& self,
    const at::Tensor& t1,
    const at::Tensor& t2,
    const c10::Scalar& /*value*/) {
  if (self.device().type() != c10::DeviceType::Ventus ||
      t1.device().type() != c10::DeviceType::Ventus ||
      t2.device().type() != c10::DeviceType::Ventus) {
    return false;
  }
  if (self.scalar_type() != c10::ScalarType::Float ||
      t1.scalar_type() != c10::ScalarType::Float ||
      t2.scalar_type() != c10::ScalarType::Float) {
    return false;
  }
  if (!self.is_contiguous() || !t1.is_contiguous() || !t2.is_contiguous()) return false;
  if (self.storage_offset() != 0 || t1.storage_offset() != 0 || t2.storage_offset() != 0) return false;
  if (self.numel() != t1.numel() || self.numel() != t2.numel()) return false;
  return self.numel() > 0;
}

// Helper: select op name and work_items for dtype-aware binary elementwise ops
static const char* binaryOpName(const at::Tensor& self, const char* f32_name, const char* f16_name, const char* bf16_name) {
  switch (self.scalar_type()) {
    case c10::ScalarType::Half: return f16_name;
    case c10::ScalarType::BFloat16: return bf16_name;
    default: return f32_name;
  }
}

static uint64_t packedWorkItems(const at::Tensor& self) {
  return self.scalar_type() == c10::ScalarType::Float
      ? static_cast<uint64_t>(self.numel())
      : static_cast<uint64_t>(self.numel() / 2);
}

void launchAdd(const at::Tensor& self, const at::Tensor& other, at::Tensor& out, const c10::Scalar& alpha) {
  TORCH_CHECK(canUseAddKernel(self, other, alpha), "Ventus runtime add kernel requirements are not satisfied");
  const char* op = binaryOpName(self, "vecadd_f32", "vecadd_f16", "vecadd_bf16");
  const uint64_t work = packedWorkItems(self);
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot(op).mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked(op);
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  const uint64_t wf_size = artifact.wf_size;
  const uint64_t wg_size = artifact.wg_size;
  validateLaunchConfigMatchesArtifact(resolved_artifacts, artifact, wf_size, wg_size);
  const uint64_t local_threads = wf_size * wg_size;
  const std::array<uint64_t, 3> launch_kernel_size = {work / local_threads, 1, 1};

  const bool packed = (self.scalar_type() != c10::ScalarType::Float);
  const size_t n_args = packed ? 4 : 3;
  auto arg_data_ptr = allocateDataPtr(n_args * sizeof(uint32_t), 0);
  auto metadata_data_ptr = allocateDataPtr(
      bufferSizeForBase(artifact, artifact.metadata_base_address), 0);
  auto pds_data_ptr = allocateDataPtr(
      pdsAllocSizeForLaunch(artifact, launch_kernel_size), 0);

  uint32_t arg_words_arr[4] = {
      static_cast<uint32_t>(bufferFromTensor(self).device_address),
      static_cast<uint32_t>(bufferFromTensor(other).device_address),
      static_cast<uint32_t>(bufferFromTensor(out).device_address),
      static_cast<uint32_t>(work),
  };
  copyH2D(bufferFromDataPtr(arg_data_ptr), arg_words_arr, n_args * sizeof(uint32_t));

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
  TORCH_CHECK(!metadata_words.empty(), "Ventus ", op, " metadata buffer payload was not found in .data file");
  metadata_words[1] = static_cast<uint32_t>(bufferFromDataPtr(arg_data_ptr).device_address);
  if (metadata_words.size() > 3) metadata_words[3] = static_cast<uint32_t>(work);
  if (metadata_words.size() > 6) metadata_words[6] = static_cast<uint32_t>(local_threads);
  if (metadata_words.size() > 12) metadata_words[12] = 0;
  if (metadata_words.size() > 13) metadata_words[13] = 0;
  copyH2D(bufferFromDataPtr(metadata_data_ptr), metadata_words.data(), metadata_words.size() * sizeof(uint32_t));

  VentusLaunchDesc desc{};
  desc.kernel_id = artifact.kernel_id;
  desc.kernel_size = launch_kernel_size;
  desc.wf_size = wf_size;
  desc.wg_size = wg_size;
  desc.metadata_base_address = bufferFromDataPtr(metadata_data_ptr).device_address;
  desc.lds_size = artifact.lds_size;
  desc.pds_size = artifact.pds_size;
  desc.sgpr_usage = artifact.sgpr_usage;
  desc.vgpr_usage = artifact.vgpr_usage;
  desc.pds_base_address = bufferFromDataPtr(pds_data_ptr).device_address;
  desc.kernel_name = op;
  launchKernel(desc);
  wait();
}

void launchMul(const at::Tensor& self, const at::Tensor& other, at::Tensor& out) {
  TORCH_CHECK(canUseMulKernel(self, other), "Ventus runtime mul kernel requirements are not satisfied");
  const char* op = binaryOpName(self, "vecmul_f32", "vecmul_f16", "vecmul_bf16");
  const uint64_t work = packedWorkItems(self);
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot(op).mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked(op);
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  const uint64_t wf_size = artifact.wf_size;
  const uint64_t wg_size = artifact.wg_size;
  validateLaunchConfigMatchesArtifact(resolved_artifacts, artifact, wf_size, wg_size);
  const uint64_t local_threads = wf_size * wg_size;
  const std::array<uint64_t, 3> launch_kernel_size = {work / local_threads, 1, 1};
  const bool packed = (self.scalar_type() != c10::ScalarType::Float);
  const size_t n_args = packed ? 4 : 3;
  auto arg_data_ptr = allocateDataPtr(n_args * sizeof(uint32_t), 0);
  auto metadata_data_ptr = allocateDataPtr(bufferSizeForBase(artifact, artifact.metadata_base_address), 0);
  auto pds_data_ptr = allocateDataPtr(pdsAllocSizeForLaunch(artifact, launch_kernel_size), 0);
  uint32_t arg_words_arr[4] = {
      static_cast<uint32_t>(bufferFromTensor(self).device_address),
      static_cast<uint32_t>(bufferFromTensor(other).device_address),
      static_cast<uint32_t>(bufferFromTensor(out).device_address),
      static_cast<uint32_t>(work),
  };
  copyH2D(bufferFromDataPtr(arg_data_ptr), arg_words_arr, n_args * sizeof(uint32_t));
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
  TORCH_CHECK(!metadata_words.empty(), "Ventus ", op, " metadata buffer payload was not found in .data file");
  metadata_words[1] = static_cast<uint32_t>(bufferFromDataPtr(arg_data_ptr).device_address);
  if (metadata_words.size() > 3) metadata_words[3] = static_cast<uint32_t>(work);
  if (metadata_words.size() > 6) metadata_words[6] = static_cast<uint32_t>(local_threads);
  if (metadata_words.size() > 12) metadata_words[12] = 0;
  if (metadata_words.size() > 13) metadata_words[13] = 0;
  copyH2D(bufferFromDataPtr(metadata_data_ptr), metadata_words.data(), metadata_words.size() * sizeof(uint32_t));
  VentusLaunchDesc desc{};
  desc.kernel_id = artifact.kernel_id;
  desc.kernel_size = launch_kernel_size;
  desc.wf_size = wf_size;
  desc.wg_size = wg_size;
  desc.metadata_base_address = bufferFromDataPtr(metadata_data_ptr).device_address;
  desc.lds_size = artifact.lds_size;
  desc.pds_size = artifact.pds_size;
  desc.sgpr_usage = artifact.sgpr_usage;
  desc.vgpr_usage = artifact.vgpr_usage;
  desc.pds_base_address = bufferFromDataPtr(pds_data_ptr).device_address;
  desc.kernel_name = op;
  launchKernel(desc);
  wait();
}

void launchSub(const at::Tensor& self, const at::Tensor& other, at::Tensor& out, const c10::Scalar& alpha) {
  TORCH_CHECK(canUseSubKernel(self, other, alpha), "Ventus runtime sub kernel requirements are not satisfied");
  const char* op = binaryOpName(self, "vecsub_f32", "vecsub_f16", "vecsub_bf16");
  const uint64_t work = packedWorkItems(self);
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot(op).mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked(op);
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  const uint64_t wf_size = artifact.wf_size;
  const uint64_t wg_size = artifact.wg_size;
  validateLaunchConfigMatchesArtifact(resolved_artifacts, artifact, wf_size, wg_size);
  const uint64_t local_threads = wf_size * wg_size;
  const std::array<uint64_t, 3> launch_kernel_size = {work / local_threads, 1, 1};
  const bool packed = (self.scalar_type() != c10::ScalarType::Float);
  const size_t n_args = packed ? 4 : 3;
  auto arg_data_ptr = allocateDataPtr(n_args * sizeof(uint32_t), 0);
  auto metadata_data_ptr = allocateDataPtr(bufferSizeForBase(artifact, artifact.metadata_base_address), 0);
  auto pds_data_ptr = allocateDataPtr(pdsAllocSizeForLaunch(artifact, launch_kernel_size), 0);
  uint32_t arg_words_arr[4] = {
      static_cast<uint32_t>(bufferFromTensor(self).device_address),
      static_cast<uint32_t>(bufferFromTensor(other).device_address),
      static_cast<uint32_t>(bufferFromTensor(out).device_address),
      static_cast<uint32_t>(work),
  };
  copyH2D(bufferFromDataPtr(arg_data_ptr), arg_words_arr, n_args * sizeof(uint32_t));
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
  TORCH_CHECK(!metadata_words.empty(), "Ventus ", op, " metadata buffer payload was not found in .data file");
  metadata_words[1] = static_cast<uint32_t>(bufferFromDataPtr(arg_data_ptr).device_address);
  if (metadata_words.size() > 3) metadata_words[3] = static_cast<uint32_t>(work);
  if (metadata_words.size() > 6) metadata_words[6] = static_cast<uint32_t>(local_threads);
  if (metadata_words.size() > 12) metadata_words[12] = 0;
  if (metadata_words.size() > 13) metadata_words[13] = 0;
  copyH2D(bufferFromDataPtr(metadata_data_ptr), metadata_words.data(), metadata_words.size() * sizeof(uint32_t));
  VentusLaunchDesc desc{};
  desc.kernel_id = artifact.kernel_id;
  desc.kernel_size = launch_kernel_size;
  desc.wf_size = wf_size;
  desc.wg_size = wg_size;
  desc.metadata_base_address = bufferFromDataPtr(metadata_data_ptr).device_address;
  desc.lds_size = artifact.lds_size;
  desc.pds_size = artifact.pds_size;
  desc.sgpr_usage = artifact.sgpr_usage;
  desc.vgpr_usage = artifact.vgpr_usage;
  desc.pds_base_address = bufferFromDataPtr(pds_data_ptr).device_address;
  desc.kernel_name = op;
  launchKernel(desc);
  wait();
}

void launchDiv(const at::Tensor& self, const at::Tensor& other, at::Tensor& out) {
  TORCH_CHECK(canUseDivKernel(self, other), "Ventus runtime div kernel requirements are not satisfied");
  const char* op = binaryOpName(self, "vecdiv_f32", "vecdiv_f16", "vecdiv_bf16");
  const uint64_t work = packedWorkItems(self);
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot(op).mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked(op);
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  const uint64_t wf_size = artifact.wf_size;
  const uint64_t wg_size = artifact.wg_size;
  validateLaunchConfigMatchesArtifact(resolved_artifacts, artifact, wf_size, wg_size);
  const uint64_t local_threads = wf_size * wg_size;
  const std::array<uint64_t, 3> launch_kernel_size = {
      static_cast<uint64_t>(self.numel() / local_threads), 1, 1};
  const bool packed = (self.scalar_type() != c10::ScalarType::Float);
  const size_t n_args = packed ? 4 : 3;
  auto arg_data_ptr = allocateDataPtr(n_args * sizeof(uint32_t), 0);
  auto metadata_data_ptr = allocateDataPtr(bufferSizeForBase(artifact, artifact.metadata_base_address), 0);
  auto pds_data_ptr = allocateDataPtr(pdsAllocSizeForLaunch(artifact, launch_kernel_size), 0);
  uint32_t arg_words[4] = {
      static_cast<uint32_t>(bufferFromTensor(self).device_address),
      static_cast<uint32_t>(bufferFromTensor(other).device_address),
      static_cast<uint32_t>(bufferFromTensor(out).device_address),
      static_cast<uint32_t>(work),
  };
  copyH2D(bufferFromDataPtr(arg_data_ptr), arg_words, n_args * sizeof(uint32_t));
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
  TORCH_CHECK(!metadata_words.empty(), "Ventus ", op, " metadata buffer payload was not found in .data file");
  metadata_words[1] = static_cast<uint32_t>(bufferFromDataPtr(arg_data_ptr).device_address);
  if (metadata_words.size() > 3) metadata_words[3] = static_cast<uint32_t>(work);
  if (metadata_words.size() > 6) metadata_words[6] = static_cast<uint32_t>(local_threads);
  if (metadata_words.size() > 12) metadata_words[12] = 0;
  if (metadata_words.size() > 13) metadata_words[13] = 0;
  copyH2D(bufferFromDataPtr(metadata_data_ptr), metadata_words.data(), metadata_words.size() * sizeof(uint32_t));
  VentusLaunchDesc desc{};
  desc.kernel_id = artifact.kernel_id;
  desc.kernel_size = launch_kernel_size;
  desc.wf_size = wf_size;
  desc.wg_size = wg_size;
  desc.metadata_base_address = bufferFromDataPtr(metadata_data_ptr).device_address;
  desc.lds_size = artifact.lds_size;
  desc.pds_size = artifact.pds_size;
  desc.sgpr_usage = artifact.sgpr_usage;
  desc.vgpr_usage = artifact.vgpr_usage;
  desc.pds_base_address = bufferFromDataPtr(pds_data_ptr).device_address;
  desc.kernel_name = op;
  launchKernel(desc);
  wait();
}

void launchRelu(const at::Tensor& self, at::Tensor& out) {
  TORCH_CHECK(canUseReluKernel(self), "Ventus runtime relu kernel requirements are not satisfied");
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("relu_f32").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("relu_f32");
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  const uint64_t wf_size = artifact.wf_size;
  const uint64_t wg_size = artifact.wg_size;
  validateLaunchConfigMatchesArtifact(resolved_artifacts, artifact, wf_size, wg_size);
  const uint64_t local_threads = wf_size * wg_size;
  const std::array<uint64_t, 3> launch_kernel_size = {
      (static_cast<uint64_t>(self.numel()) + local_threads - 1) / local_threads, 1, 1};
  auto arg_data_ptr = allocateDataPtr(2 * sizeof(uint32_t), 0);
  auto metadata_data_ptr = allocateDataPtr(bufferSizeForBase(artifact, artifact.metadata_base_address), 0);
  auto pds_data_ptr = allocateDataPtr(pdsAllocSizeForLaunch(artifact, launch_kernel_size), 0);
  uint32_t arg_words[2] = {
      static_cast<uint32_t>(bufferFromTensor(self).device_address),
      static_cast<uint32_t>(bufferFromTensor(out).device_address),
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
  TORCH_CHECK(!metadata_words.empty(), "Ventus vecrelu_f32 metadata buffer payload was not found in .data file");
  metadata_words[1] = static_cast<uint32_t>(bufferFromDataPtr(arg_data_ptr).device_address);
  if (metadata_words.size() > 3) metadata_words[3] = static_cast<uint32_t>(self.numel());
  if (metadata_words.size() > 6) metadata_words[6] = static_cast<uint32_t>(local_threads);
  if (metadata_words.size() > 12) metadata_words[12] = 0;
  if (metadata_words.size() > 13) metadata_words[13] = 0;
  copyH2D(bufferFromDataPtr(metadata_data_ptr), metadata_words.data(), metadata_words.size() * sizeof(uint32_t));
  VentusLaunchDesc desc{};
  desc.kernel_id = artifact.kernel_id;
  desc.kernel_size = launch_kernel_size;
  desc.wf_size = wf_size;
  desc.wg_size = wg_size;
  desc.metadata_base_address = bufferFromDataPtr(metadata_data_ptr).device_address;
  desc.lds_size = artifact.lds_size;
  desc.pds_size = artifact.pds_size;
  desc.sgpr_usage = artifact.sgpr_usage;
  desc.vgpr_usage = artifact.vgpr_usage;
  desc.pds_base_address = bufferFromDataPtr(pds_data_ptr).device_address;
  desc.kernel_name = "vecrelu_f32";
  launchKernel(desc);
  wait();
}

void launchTanh(const at::Tensor& self, at::Tensor& out) {
  TORCH_CHECK(canUseTanhKernel(self), "Ventus runtime tanh kernel requirements are not satisfied");
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("tanh_f32").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("tanh_f32");
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  const uint64_t wf_size = artifact.wf_size;
  const uint64_t wg_size = artifact.wg_size;
  validateLaunchConfigMatchesArtifact(resolved_artifacts, artifact, wf_size, wg_size);
  const uint64_t local_threads = wf_size * wg_size;
  const std::array<uint64_t, 3> launch_kernel_size = {
      (static_cast<uint64_t>(self.numel()) + local_threads - 1) / local_threads, 1, 1};
  auto arg_data_ptr = allocateDataPtr(3 * sizeof(uint32_t), 0);
  auto metadata_data_ptr = allocateDataPtr(bufferSizeForBase(artifact, artifact.metadata_base_address), 0);
  auto pds_data_ptr = allocateDataPtr(pdsAllocSizeForLaunch(artifact, launch_kernel_size), 0);
  uint32_t arg_words[3] = {
      static_cast<uint32_t>(bufferFromTensor(self).device_address),
      static_cast<uint32_t>(bufferFromTensor(out).device_address),
      static_cast<uint32_t>(self.numel()),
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
  TORCH_CHECK(!metadata_words.empty(), "Ventus vectanh_f32 metadata buffer payload was not found in .data file");
  metadata_words[1] = static_cast<uint32_t>(bufferFromDataPtr(arg_data_ptr).device_address);
  if (metadata_words.size() > 3) metadata_words[3] = static_cast<uint32_t>(self.numel());
  if (metadata_words.size() > 6) metadata_words[6] = static_cast<uint32_t>(local_threads);
  if (metadata_words.size() > 12) metadata_words[12] = 0;
  if (metadata_words.size() > 13) metadata_words[13] = 0;
  copyH2D(bufferFromDataPtr(metadata_data_ptr), metadata_words.data(), metadata_words.size() * sizeof(uint32_t));
  VentusLaunchDesc desc{};
  desc.kernel_id = artifact.kernel_id;
  desc.kernel_size = launch_kernel_size;
  desc.wf_size = wf_size;
  desc.wg_size = wg_size;
  desc.metadata_base_address = bufferFromDataPtr(metadata_data_ptr).device_address;
  desc.lds_size = artifact.lds_size;
  desc.pds_size = artifact.pds_size;
  desc.sgpr_usage = artifact.sgpr_usage;
  desc.vgpr_usage = artifact.vgpr_usage;
  desc.pds_base_address = bufferFromDataPtr(pds_data_ptr).device_address;
  desc.kernel_name = "vectanh_f32";
  launchKernel(desc);
  wait();
}

void launchNeg(const at::Tensor& self, at::Tensor& out) {
  TORCH_CHECK(canUseNegKernel(self), "Ventus runtime neg kernel requirements are not satisfied");
  const char* op = self.scalar_type() == c10::ScalarType::Half ? "vecneg_f16"
                 : self.scalar_type() == c10::ScalarType::BFloat16 ? "vecneg_bf16"
                 : "vecneg_f32";
  const uint64_t work = packedWorkItems(self);
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot(op).mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked(op);
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  const uint64_t wf_size = artifact.wf_size;
  const uint64_t wg_size = artifact.wg_size;
  validateLaunchConfigMatchesArtifact(resolved_artifacts, artifact, wf_size, wg_size);
  const uint64_t local_threads = wf_size * wg_size;
  const std::array<uint64_t, 3> launch_kernel_size = {work / local_threads, 1, 1};
  const bool packed = (self.scalar_type() != c10::ScalarType::Float);
  const size_t n_args = packed ? 3 : 2;
  auto arg_data_ptr = allocateDataPtr(n_args * sizeof(uint32_t), 0);
  auto metadata_data_ptr = allocateDataPtr(bufferSizeForBase(artifact, artifact.metadata_base_address), 0);
  auto pds_data_ptr = allocateDataPtr(pdsAllocSizeForLaunch(artifact, launch_kernel_size), 0);
  uint32_t arg_words_arr[3] = {
      static_cast<uint32_t>(bufferFromTensor(self).device_address),
      static_cast<uint32_t>(bufferFromTensor(out).device_address),
      static_cast<uint32_t>(work),
  };
  copyH2D(bufferFromDataPtr(arg_data_ptr), arg_words_arr, n_args * sizeof(uint32_t));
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
  TORCH_CHECK(!metadata_words.empty(), "Ventus ", op, " metadata buffer payload was not found in .data file");
  metadata_words[1] = static_cast<uint32_t>(bufferFromDataPtr(arg_data_ptr).device_address);
  if (metadata_words.size() > 3) metadata_words[3] = static_cast<uint32_t>(work);
  if (metadata_words.size() > 6) metadata_words[6] = static_cast<uint32_t>(local_threads);
  if (metadata_words.size() > 12) metadata_words[12] = 0;
  if (metadata_words.size() > 13) metadata_words[13] = 0;
  copyH2D(bufferFromDataPtr(metadata_data_ptr), metadata_words.data(), metadata_words.size() * sizeof(uint32_t));
  VentusLaunchDesc desc{};
  desc.kernel_id = artifact.kernel_id;
  desc.kernel_size = launch_kernel_size;
  desc.wf_size = wf_size;
  desc.wg_size = wg_size;
  desc.metadata_base_address = bufferFromDataPtr(metadata_data_ptr).device_address;
  desc.lds_size = artifact.lds_size;
  desc.pds_size = artifact.pds_size;
  desc.sgpr_usage = artifact.sgpr_usage;
  desc.vgpr_usage = artifact.vgpr_usage;
  desc.pds_base_address = bufferFromDataPtr(pds_data_ptr).device_address;
  desc.kernel_name = op;
  launchKernel(desc);
  wait();
}

void launchPowScalar(const at::Tensor& self, const c10::Scalar& exponent, at::Tensor& out) {
  TORCH_CHECK(
      canUsePowScalarKernel(self, exponent),
      "Ventus runtime pow.Scalar kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus &&
          out.scalar_type() == c10::ScalarType::Float &&
          out.is_contiguous() &&
          out.storage_offset() == 0,
      "Ventus runtime pow.Scalar expects contiguous float output on Ventus");
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("pow_scalar_f32").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("pow_scalar_f32");
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  const float exp_val = exponent.toFloat();
  auto exp_data_ptr = allocateDataPtr(sizeof(float), 0);
  copyH2D(bufferFromDataPtr(exp_data_ptr), &exp_val, sizeof(float));
  launchFlatElementwiseKernelCommon(
      artifact,
      artifact_words,
      {
          static_cast<uint32_t>(bufferFromTensor(self).device_address),
          static_cast<uint32_t>(bufferFromDataPtr(exp_data_ptr).device_address),
          static_cast<uint32_t>(bufferFromTensor(out).device_address),
          static_cast<uint32_t>(self.numel()),
      },
      static_cast<uint64_t>(self.numel()),
      "Ventus vecpowscalarf32 metadata buffer payload was not found in .data file",
      "vecpowscalarf32");
}

void launchAddcmul(
    const at::Tensor& self,
    const at::Tensor& t1,
    const at::Tensor& t2,
    const c10::Scalar& value,
    at::Tensor& out) {
  TORCH_CHECK(
      canUseAddcmulKernel(self, t1, t2, value),
      "Ventus runtime addcmul kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus &&
          out.scalar_type() == c10::ScalarType::Float &&
          out.is_contiguous() &&
          out.storage_offset() == 0,
      "Ventus runtime addcmul expects contiguous float output on Ventus");
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("addcmul_f32").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("addcmul_f32");
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  const float val = value.toFloat();
  auto val_data_ptr = allocateDataPtr(sizeof(float), 0);
  copyH2D(bufferFromDataPtr(val_data_ptr), &val, sizeof(float));
  launchFlatElementwiseKernelCommon(
      artifact,
      artifact_words,
      {
          static_cast<uint32_t>(bufferFromTensor(self).device_address),
          static_cast<uint32_t>(bufferFromTensor(t1).device_address),
          static_cast<uint32_t>(bufferFromTensor(t2).device_address),
          static_cast<uint32_t>(bufferFromDataPtr(val_data_ptr).device_address),
          static_cast<uint32_t>(bufferFromTensor(out).device_address),
          static_cast<uint32_t>(self.numel()),
      },
      static_cast<uint64_t>(self.numel()),
      "Ventus vecaddcmulf32 metadata buffer payload was not found in .data file",
      "vecaddcmulf32");
}

bool canUseGeluKernel(const at::Tensor& self, std::string_view /*approximate*/) {
  if (self.device().type() != c10::DeviceType::Ventus) return false;
  const auto dt = self.scalar_type();
  if (dt != c10::ScalarType::Float && dt != c10::ScalarType::Half && dt != c10::ScalarType::BFloat16) return false;
  if (!self.is_contiguous()) return false;
  if (self.storage_offset() != 0) return false;
  if (dt != c10::ScalarType::Float && self.numel() % 2 != 0) return false;
  return self.numel() > 0;
}

bool canUseSiluKernel(const at::Tensor& self) {
  if (self.device().type() != c10::DeviceType::Ventus) return false;
  const auto dt = self.scalar_type();
  if (dt != c10::ScalarType::Float && dt != c10::ScalarType::Half && dt != c10::ScalarType::BFloat16) return false;
  if (!self.is_contiguous()) return false;
  if (self.storage_offset() != 0) return false;
  if (dt != c10::ScalarType::Float && self.numel() % 2 != 0) return false;
  return self.numel() > 0;
}

bool canUseRsqrtKernel(const at::Tensor& self) {
  if (self.device().type() != c10::DeviceType::Ventus) return false;
  if (self.scalar_type() != c10::ScalarType::Float) return false;
  if (!self.is_contiguous()) return false;
  if (self.storage_offset() != 0) return false;
  return self.numel() > 0;
}

void launchGelu(const at::Tensor& self, at::Tensor& out) {
  const char* op = self.scalar_type() == c10::ScalarType::Half ? "gelu_f16"
                 : self.scalar_type() == c10::ScalarType::BFloat16 ? "gelu_bf16"
                 : "gelu_f32";
  const uint64_t work = packedWorkItems(self);
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot(op).mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked(op);
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  launchFlatElementwiseKernelCommon(
      artifact, artifact_words,
      {
          static_cast<uint32_t>(bufferFromTensor(self).device_address),
          static_cast<uint32_t>(bufferFromTensor(out).device_address),
          static_cast<uint32_t>(work),
      },
      work,
      "Ventus vecgelu metadata buffer payload was not found in .data file",
      op);
}

void launchSilu(const at::Tensor& self, at::Tensor& out) {
  const char* op = self.scalar_type() == c10::ScalarType::Half ? "silu_f16"
                 : self.scalar_type() == c10::ScalarType::BFloat16 ? "silu_bf16"
                 : "silu_f32";
  const uint64_t work = packedWorkItems(self);
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot(op).mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked(op);
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  launchFlatElementwiseKernelCommon(
      artifact, artifact_words,
      {
          static_cast<uint32_t>(bufferFromTensor(self).device_address),
          static_cast<uint32_t>(bufferFromTensor(out).device_address),
          static_cast<uint32_t>(work),
      },
      work,
      "Ventus vecsilu metadata buffer payload was not found in .data file",
      op);
}

void launchRsqrt(const at::Tensor& self, at::Tensor& out) {
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("rsqrt_f32").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("rsqrt_f32");
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  launchFlatElementwiseKernelCommon(
      artifact, artifact_words,
      {
          static_cast<uint32_t>(bufferFromTensor(self).device_address),
          static_cast<uint32_t>(bufferFromTensor(out).device_address),
          static_cast<uint32_t>(self.numel()),
      },
      static_cast<uint64_t>(self.numel()),
      "Ventus vecrsqrtf32 metadata buffer payload was not found in .data file",
      "vecrsqrtf32");
}

bool canUseConvertKernel(const at::Tensor& src, c10::ScalarType dst_dtype) {
  if (src.device().type() != c10::DeviceType::Ventus) return false;
  if (!src.is_contiguous()) return false;
  if (src.storage_offset() != 0) return false;
  if (src.numel() == 0) return false;
  const auto s = src.scalar_type();
  // Supported conversions: FP32↔FP16, FP32↔BF16, FP32↔Bool, Bool→FP32, Int64→FP32
  if (s == c10::ScalarType::Float && (dst_dtype == c10::ScalarType::Half || dst_dtype == c10::ScalarType::BFloat16)) return true;
  if ((s == c10::ScalarType::Half || s == c10::ScalarType::BFloat16) && dst_dtype == c10::ScalarType::Float) return true;
  if (s == c10::ScalarType::Float && dst_dtype == c10::ScalarType::Bool) return true;
  if ((s == c10::ScalarType::Bool || s == c10::ScalarType::Long) && dst_dtype == c10::ScalarType::Float) return true;
  return false;
}

void launchConvert(const at::Tensor& src, at::Tensor& dst) {
  const auto s = src.scalar_type();
  const auto d = dst.scalar_type();
  const char* op = nullptr;
  const char* kernel_name = nullptr;
  bool packed_pairs = false;
  if (s == c10::ScalarType::Float && d == c10::ScalarType::Half) {
    op = "convert_f32_f16"; kernel_name = "vec_f32_to_f16"; packed_pairs = true;
  } else if (s == c10::ScalarType::Half && d == c10::ScalarType::Float) {
    op = "convert_f16_f32"; kernel_name = "vec_f16_to_f32"; packed_pairs = true;
  } else if (s == c10::ScalarType::Float && d == c10::ScalarType::BFloat16) {
    op = "convert_f32_bf16"; kernel_name = "vec_f32_to_bf16"; packed_pairs = true;
  } else if (s == c10::ScalarType::BFloat16 && d == c10::ScalarType::Float) {
    op = "convert_bf16_f32"; kernel_name = "vec_bf16_to_f32"; packed_pairs = true;
  } else if (s == c10::ScalarType::Float && d == c10::ScalarType::Bool) {
    op = "convert_f32_bool"; kernel_name = "vec_f32_to_bool";
  } else if (s == c10::ScalarType::Bool && d == c10::ScalarType::Float) {
    op = "convert_bool_f32"; kernel_name = "vec_bool_to_f32";
  } else if (s == c10::ScalarType::Long && d == c10::ScalarType::Float) {
    op = "convert_i64_f32"; kernel_name = "vec_i64_to_f32";
  } else {
    TORCH_CHECK(false, "Ventus convert: unsupported dtype pair ", s, " -> ", d);
  }
  const uint64_t work = packed_pairs
      ? (static_cast<uint64_t>(src.numel()) + 1) / 2
      : static_cast<uint64_t>(src.numel());
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot(op).mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked(op);
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  launchFlatElementwiseKernelCommon(
      artifact, artifact_words,
      {
          static_cast<uint32_t>(bufferFromTensor(src).device_address),
          static_cast<uint32_t>(bufferFromTensor(dst).device_address),
          static_cast<uint32_t>(src.numel()),
      },
      work,
      "Ventus convert metadata buffer payload was not found in .data file",
      kernel_name);
}

// --- int64 arithmetic family ---

static bool canUseBinaryI64Kernel(const at::Tensor& self, const at::Tensor& other) {
  if (self.device().type() != c10::DeviceType::Ventus ||
      other.device().type() != c10::DeviceType::Ventus) return false;
  if (self.scalar_type() != c10::ScalarType::Long ||
      other.scalar_type() != c10::ScalarType::Long) return false;
  if (!self.sizes().equals(other.sizes())) return false;
  if (!self.is_contiguous() || !other.is_contiguous()) return false;
  if (self.storage_offset() != 0 || other.storage_offset() != 0) return false;
  return self.numel() > 0;
}

bool canUseAddI64Kernel(const at::Tensor& self, const at::Tensor& other) {
  return canUseBinaryI64Kernel(self, other);
}
bool canUseSubI64Kernel(const at::Tensor& self, const at::Tensor& other) {
  return canUseBinaryI64Kernel(self, other);
}
bool canUseMulI64Kernel(const at::Tensor& self, const at::Tensor& other) {
  return canUseBinaryI64Kernel(self, other);
}

static void launchBinaryI64Common(
    const at::Tensor& self,
    const at::Tensor& other,
    at::Tensor& out,
    const char* op_name,
    const char* kernel_name) {
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot(op_name).mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked(op_name);
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  launchFlatElementwiseKernelCommon(
      artifact, artifact_words,
      {
          static_cast<uint32_t>(bufferFromTensor(self).device_address),
          static_cast<uint32_t>(bufferFromTensor(other).device_address),
          static_cast<uint32_t>(bufferFromTensor(out).device_address),
          static_cast<uint32_t>(self.numel()),
      },
      static_cast<uint64_t>(self.numel()),
      (std::string("Ventus ") + kernel_name + " metadata buffer payload was not found in .data file").c_str(),
      kernel_name);
}

void launchAddI64(const at::Tensor& self, const at::Tensor& other, at::Tensor& out) {
  TORCH_CHECK(canUseAddI64Kernel(self, other), "Ventus runtime add_i64 kernel requirements are not satisfied");
  launchBinaryI64Common(self, other, out, "add_i64", "vecadd_i64");
}

void launchSubI64(const at::Tensor& self, const at::Tensor& other, at::Tensor& out) {
  TORCH_CHECK(canUseSubI64Kernel(self, other), "Ventus runtime sub_i64 kernel requirements are not satisfied");
  launchBinaryI64Common(self, other, out, "sub_i64", "vecsub_i64");
}

void launchMulI64(const at::Tensor& self, const at::Tensor& other, at::Tensor& out) {
  TORCH_CHECK(canUseMulI64Kernel(self, other), "Ventus runtime mul_i64 kernel requirements are not satisfied");
  launchBinaryI64Common(self, other, out, "mul_i64", "vecmul_i64");
}

} // namespace at::ventus::runtime
