#include <ATen/ventus/ventus_runtime_internal.h>
#include <ATen/ventus/VentusRuntime.h>
#include <ATen/Tensor.h>

#include <c10/util/Exception.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

namespace at::ventus::runtime {
namespace {

std::array<uint64_t, 3> cumsumShape(const at::Tensor& self, int64_t dim) {
  const int64_t normalized_dim = normalizeVentusDim(dim, self.dim());
  TORCH_CHECK(
      normalized_dim >= 0 && normalized_dim < self.dim(),
      "Ventus cumsum dim out of range: dim=",
      dim,
      ", ndim=",
      self.dim());
  uint64_t outer = 1;
  uint64_t inner = 1;
  for (int64_t index = 0; index < normalized_dim; ++index) {
    outer *= static_cast<uint64_t>(self.size(index));
  }
  for (int64_t index = normalized_dim + 1; index < self.dim(); ++index) {
    inner *= static_cast<uint64_t>(self.size(index));
  }
  return {
      outer,
      static_cast<uint64_t>(self.size(normalized_dim)),
      inner,
  };
}

std::pair<uint64_t, uint64_t> argmaxOuterReduceShape(
    const at::Tensor& self,
    std::optional<int64_t> dim) {
  if (!dim.has_value()) {
    return {1, static_cast<uint64_t>(self.numel())};
  }
  const int64_t normalized_dim = normalizeVentusDim(*dim, self.dim());
  TORCH_CHECK(
      normalized_dim == self.dim() - 1,
      "Ventus argmax currently supports only the last dimension");
  uint64_t outer = 1;
  for (int64_t index = 0; index < self.dim() - 1; ++index) {
    outer *= static_cast<uint64_t>(self.size(index));
  }
  return {
      std::max<uint64_t>(outer, 1),
      static_cast<uint64_t>(self.size(self.dim() - 1)),
  };
}

} // namespace

bool canUseSumKernel(const at::Tensor& self, std::optional<c10::ScalarType> dtype) {
  if (self.device().type() != c10::DeviceType::Ventus) return false;
  if (self.scalar_type() != c10::ScalarType::Float) return false;
  if (dtype.has_value() && dtype.value() != c10::ScalarType::Float) return false;
  if (!self.is_contiguous()) return false;
  if (self.storage_offset() != 0) return false;
  return self.numel() > 0;
}

bool canUseMeanKernel(const at::Tensor& self, std::optional<c10::ScalarType> dtype) {
  if (self.device().type() != c10::DeviceType::Ventus) return false;
  if (self.scalar_type() != c10::ScalarType::Float) return false;
  if (dtype.has_value() && dtype.value() != c10::ScalarType::Float) return false;
  if (!self.is_contiguous()) return false;
  if (self.storage_offset() != 0) return false;
  return self.numel() > 0;
}

bool canUseCumsumKernel(const at::Tensor& self, int64_t dim, std::optional<c10::ScalarType> dtype) {
  if (self.device().type() != c10::DeviceType::Ventus) return false;
  if (self.dim() <= 0) return false;
  if (self.scalar_type() != c10::ScalarType::Long) return false;
  if (dtype.has_value() && dtype.value() != c10::ScalarType::Long) return false;
  if (!self.is_contiguous()) return false;
  if (self.storage_offset() != 0) return false;
  if (self.numel() <= 0) return false;
  const int64_t normalized_dim = normalizeVentusDim(dim, self.dim());
  if (normalized_dim < 0 || normalized_dim >= self.dim()) return false;
  return self.size(normalized_dim) > 0;
}

bool canUseAnyBoolKernel(const at::Tensor& self) {
  if (self.device().type() != c10::DeviceType::Ventus) return false;
  if (self.scalar_type() != c10::ScalarType::Bool) return false;
  if (!self.is_contiguous()) return false;
  if (self.storage_offset() != 0) return false;
  return self.numel() > 0;
}

bool canUseMaxI64Kernel(const at::Tensor& self) {
  if (self.device().type() != c10::DeviceType::Ventus) return false;
  if (self.scalar_type() != c10::ScalarType::Long) return false;
  if (!self.is_contiguous()) return false;
  if (self.storage_offset() != 0) return false;
  return self.numel() > 0;
}

bool canUseArgmaxF32Kernel(const at::Tensor& self, std::optional<int64_t> dim, bool keepdim) {
  if (self.device().type() != c10::DeviceType::Ventus) return false;
  if (self.scalar_type() != c10::ScalarType::Float) return false;
  if (!self.is_contiguous()) return false;
  if (self.storage_offset() != 0) return false;
  if (self.numel() <= 0) return false;
  if (keepdim) return false;
  if (!dim.has_value()) {
    return true;
  }
  const int64_t normalized_dim = normalizeVentusDim(*dim, self.dim());
  return self.dim() > 0 && normalized_dim == self.dim() - 1;
}

bool canUseAllDimKernel(const at::Tensor& self, int64_t /*dim*/, bool /*keepdim*/) {
  if (self.device().type() != c10::DeviceType::Ventus) return false;
  if (self.scalar_type() != c10::ScalarType::Bool) return false;
  if (!self.is_contiguous()) return false;
  if (self.storage_offset() != 0) return false;
  return self.numel() > 0;
}

void launchSum(const at::Tensor& self, at::Tensor& out, int64_t outer, int64_t reduce, int64_t inner) {
  TORCH_CHECK(canUseSumKernel(self, std::nullopt), "Ventus runtime sum kernel requirements are not satisfied");
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("sum").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("sum");
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  launchUnaryReductionCommon(
      self, out, resolved_artifacts, artifact, artifact_words,
      static_cast<uint64_t>(outer), static_cast<uint64_t>(reduce), static_cast<uint64_t>(inner),
      "Ventus vecsum metadata buffer payload was not found in .data file",
      "vecsum_reduce");
}

void launchMean(const at::Tensor& self, at::Tensor& out, int64_t outer, int64_t reduce, int64_t inner) {
  TORCH_CHECK(canUseMeanKernel(self, std::nullopt), "Ventus runtime mean kernel requirements are not satisfied");
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("mean").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("mean");
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  launchUnaryReductionCommon(
      self, out, resolved_artifacts, artifact, artifact_words,
      static_cast<uint64_t>(outer), static_cast<uint64_t>(reduce), static_cast<uint64_t>(inner),
      "Ventus vecmean metadata buffer payload was not found in .data file",
      "vecmean_reduce");
}

void launchCumsum(const at::Tensor& self, int64_t dim, std::optional<c10::ScalarType> dtype, at::Tensor& out) {
  TORCH_CHECK(
      canUseCumsumKernel(self, dim, dtype),
      "Ventus runtime cumsum kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus,
      "Ventus runtime cumsum expected output on Ventus");
  TORCH_CHECK(
      out.scalar_type() == c10::ScalarType::Long,
      "Ventus runtime cumsum currently expects int64 output");
  TORCH_CHECK(out.is_contiguous(), "Ventus runtime cumsum expects contiguous output");
  TORCH_CHECK(out.storage_offset() == 0, "Ventus runtime cumsum expects zero-offset output");

  const auto [outer, reduce, inner] = cumsumShape(self, dim);
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("cumsum").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("cumsum");
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  const auto [wf_size, wg_size] = effectiveVecAddConfig(artifact);
  validateAddProfileConsistency(resolved_artifacts, artifact, wf_size, wg_size);
  const uint64_t local_threads = wf_size * wg_size;
  const uint64_t output_numel = std::max<uint64_t>(outer * reduce * inner, 1);

  auto arg_data_ptr = allocateDataPtr(5 * sizeof(uint32_t), 0);
  auto metadata_data_ptr = allocateDataPtr(bufferSizeForBase(artifact, artifact.metadata_base_address), 0);
  auto pds_data_ptr = allocateDataPtr(bufferAllocSizeForBase(artifact, artifact.pds_base_address), 0);

  uint32_t arg_words[5] = {
      static_cast<uint32_t>(bufferFromTensor(self).device_address),
      static_cast<uint32_t>(bufferFromTensor(out).device_address),
      static_cast<uint32_t>(outer),
      static_cast<uint32_t>(reduce),
      static_cast<uint32_t>(inner),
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
  TORCH_CHECK(!metadata_words.empty(), "Ventus veccumsum metadata buffer payload was not found in .data file");
  metadata_words[1] = static_cast<uint32_t>(bufferFromDataPtr(arg_data_ptr).device_address);
  if (metadata_words.size() > 3) metadata_words[3] = static_cast<uint32_t>(output_numel * local_threads);
  if (metadata_words.size() > 6) metadata_words[6] = static_cast<uint32_t>(local_threads);
  if (metadata_words.size() > 12) metadata_words[12] = 0;
  if (metadata_words.size() > 13) metadata_words[13] = 0;
  copyH2D(bufferFromDataPtr(metadata_data_ptr), metadata_words.data(), metadata_words.size() * sizeof(uint32_t));

  VentusLaunchDesc desc{};
  desc.kernel_id = artifact.kernel_id;
  desc.kernel_size = {output_numel, 1, 1};
  desc.wf_size = wf_size;
  desc.wg_size = wg_size;
  desc.metadata_base_address = bufferFromDataPtr(metadata_data_ptr).device_address;
  desc.lds_size = artifact.lds_size;
  desc.pds_size = artifact.pds_size;
  desc.sgpr_usage = artifact.sgpr_usage;
  desc.vgpr_usage = artifact.vgpr_usage;
  desc.pds_base_address = bufferFromDataPtr(pds_data_ptr).device_address;
  desc.kernel_name = "veccumsum";
  launchKernel(desc);
  wait();
}

void launchAnyBool(const at::Tensor& self, at::Tensor& out) {
  TORCH_CHECK(
      canUseAnyBoolKernel(self),
      "Ventus runtime any kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus &&
          out.scalar_type() == c10::ScalarType::Bool &&
          out.is_contiguous() &&
          out.storage_offset() == 0,
      "Ventus runtime any expects contiguous bool output on Ventus");
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("any_bool").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("any_bool");
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  launchUnaryReductionCommon(
      self, out, resolved_artifacts, artifact, artifact_words,
      1, static_cast<uint64_t>(self.numel()), 1,
      "Ventus vecanybool metadata buffer payload was not found in .data file",
      "vecanybool_reduce");
}

void launchMaxI64(const at::Tensor& self, at::Tensor& out) {
  TORCH_CHECK(
      canUseMaxI64Kernel(self),
      "Ventus runtime max kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus &&
          out.scalar_type() == c10::ScalarType::Long &&
          out.is_contiguous() &&
          out.storage_offset() == 0,
      "Ventus runtime max expects contiguous int64 output on Ventus");
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("max_i64").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("max_i64");
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  launchUnaryReductionCommon(
      self, out, resolved_artifacts, artifact, artifact_words,
      1, static_cast<uint64_t>(self.numel()), 1,
      "Ventus vecmaxi64 metadata buffer payload was not found in .data file",
      "vecmaxi64_reduce");
}

void launchArgmaxF32(const at::Tensor& self, std::optional<int64_t> dim, bool keepdim, at::Tensor& out) {
  TORCH_CHECK(
      canUseArgmaxF32Kernel(self, dim, keepdim),
      "Ventus runtime argmax kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus &&
          out.scalar_type() == c10::ScalarType::Long &&
          out.is_contiguous() &&
          out.storage_offset() == 0,
      "Ventus runtime argmax expects contiguous int64 output on Ventus");
  const auto [outer, reduce] = argmaxOuterReduceShape(self, dim);
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("argmax_f32").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("argmax_f32");
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  launchSingleWorkgroupPerOutputCommon(
      resolved_artifacts, artifact, artifact_words,
      {
          static_cast<uint32_t>(bufferFromTensor(self).device_address),
          static_cast<uint32_t>(bufferFromTensor(out).device_address),
          static_cast<uint32_t>(outer),
          static_cast<uint32_t>(reduce),
      },
      outer,
      "Ventus vecargmaxf32 metadata buffer payload was not found in .data file",
      "vecargmaxf32_reduce");
}

void launchAllDim(const at::Tensor& self, int64_t dim, bool keepdim, at::Tensor& out) {
  TORCH_CHECK(
      canUseAllDimKernel(self, dim, keepdim),
      "Ventus runtime all kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus &&
          out.scalar_type() == c10::ScalarType::Bool &&
          out.is_contiguous() &&
          out.storage_offset() == 0,
      "Ventus runtime all expects contiguous bool output on Ventus");
  const int64_t normalized_dim = normalizeVentusDim(dim, self.dim());
  uint64_t outer = 1;
  for (int64_t d = 0; d < normalized_dim; ++d) {
    outer *= static_cast<uint64_t>(self.size(d));
  }
  const uint64_t reduce = static_cast<uint64_t>(self.size(normalized_dim));
  uint64_t inner = 1;
  for (int64_t d = normalized_dim + 1; d < self.dim(); ++d) {
    inner *= static_cast<uint64_t>(self.size(d));
  }
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("all_bool").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("all_bool");
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  launchUnaryReductionCommon(
      self, out, resolved_artifacts, artifact, artifact_words,
      outer, reduce, inner,
      "Ventus vecallbool metadata buffer payload was not found in .data file",
      "vecallbool_reduce");
}

} // namespace at::ventus::runtime
