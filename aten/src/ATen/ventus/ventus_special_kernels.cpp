#include <ATen/ventus/ventus_runtime_internal.h>
#include <ATen/ventus/VentusRuntime.h>
#include <ATen/Tensor.h>

#include <c10/util/Exception.h>

#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace at::ventus::runtime {

int64_t normalizeVentusDim(int64_t dim, int64_t ndim) {
  if (dim < 0) {
    dim += ndim;
  }
  return dim;
}

bool canUseTrilKernel(const at::Tensor& self, int64_t /*diagonal*/) {
  if (self.device().type() != c10::DeviceType::Ventus) return false;
  if (self.scalar_type() != c10::ScalarType::Float) return false;
  if (!self.is_contiguous()) return false;
  if (self.storage_offset() != 0) return false;
  if (self.dim() != 2) return false;
  return self.numel() > 0;
}

bool canUseWhereKernel(
    const at::Tensor& condition,
    const at::Tensor& self,
    const at::Tensor& other) {
  if (condition.device().type() != c10::DeviceType::Ventus ||
      self.device().type() != c10::DeviceType::Ventus ||
      other.device().type() != c10::DeviceType::Ventus) {
    return false;
  }
  if (condition.scalar_type() != c10::ScalarType::Bool) return false;
  if (self.scalar_type() != c10::ScalarType::Float) return false;
  if (other.scalar_type() != c10::ScalarType::Float) return false;
  if (!condition.is_contiguous() || !self.is_contiguous() || !other.is_contiguous()) return false;
  if (condition.storage_offset() != 0 || self.storage_offset() != 0 || other.storage_offset() != 0) return false;
  if (condition.numel() != self.numel() || self.numel() != other.numel()) return false;
  return self.numel() > 0;
}

bool canUseSoftmaxKernel(const at::Tensor& self, int64_t dim, bool half_to_float) {
  if (self.device().type() != c10::DeviceType::Ventus) return false;
  const auto dt = self.scalar_type();
  if (dt != c10::ScalarType::Float && dt != c10::ScalarType::Half && dt != c10::ScalarType::BFloat16) return false;
  if (half_to_float) return false;
  if (!self.is_contiguous()) return false;
  if (self.storage_offset() != 0) return false;
  if (self.dim() < 1) return false;
  const int64_t normalized_dim = normalizeVentusDim(dim, self.dim());
  if (normalized_dim != self.dim() - 1) return false;
  if (dt != c10::ScalarType::Float) {
    const int64_t cols = self.size(self.dim() - 1);
    if (cols % 2 != 0) return false;
  }
  return self.numel() > 0;
}

bool canUseArangeKernel(
    const c10::Scalar& /*start*/,
    const c10::Scalar& /*end*/,
    const c10::Scalar& /*step*/,
    const at::Tensor& out) {
  if (out.device().type() != c10::DeviceType::Ventus) return false;
  const auto dtype = out.scalar_type();
  return dtype == c10::ScalarType::Float || dtype == c10::ScalarType::Long;
}

bool canUseIndexSelectKernel(
    const at::Tensor& self,
    int64_t dim,
    const at::Tensor& index) {
  if (self.device().type() != c10::DeviceType::Ventus ||
      index.device().type() != c10::DeviceType::Ventus) {
    return false;
  }
  const auto dt = self.scalar_type();
  if (dt != c10::ScalarType::Float &&
      dt != c10::ScalarType::Half &&
      dt != c10::ScalarType::BFloat16) {
    return false;
  }
  if (index.scalar_type() != c10::ScalarType::Long) return false;
  if (!self.is_contiguous() || !index.is_contiguous()) return false;
  if (self.storage_offset() != 0 || index.storage_offset() != 0) return false;
  if (self.numel() == 0 || index.numel() == 0) return false;
  // For 2-byte types we reuse the f32 kernel by treating pairs of elements as
  // one uint32 word.  This requires the product of dims after `dim` (inner) to
  // be even so that each indexed slice is an integral number of 32-bit words.
  if (dt != c10::ScalarType::Float) {
    const int64_t ndim = self.dim();
    const int64_t normalized_dim = (dim < 0 ? dim + ndim : dim);
    int64_t inner = 1;
    for (int64_t d = normalized_dim + 1; d < ndim; ++d) {
      inner *= self.size(d);
    }
    if (inner % 2 != 0) return false;
  }
  return true;
}

void launchTril(const at::Tensor& self, int64_t diagonal, at::Tensor& out) {
  TORCH_CHECK(
      canUseTrilKernel(self, diagonal),
      "Ventus runtime tril kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus &&
          out.scalar_type() == c10::ScalarType::Float &&
          out.is_contiguous() &&
          out.storage_offset() == 0,
      "Ventus runtime tril expects contiguous float output on Ventus");
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("tril_f32").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("tril_f32");
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  const uint32_t rows = static_cast<uint32_t>(self.size(0));
  const uint32_t cols = static_cast<uint32_t>(self.size(1));
  launchFlatKernelCommon(
      resolved_artifacts, artifact, artifact_words,
      {
          static_cast<uint32_t>(bufferFromTensor(self).device_address),
          static_cast<uint32_t>(bufferFromTensor(out).device_address),
          rows,
          cols,
          static_cast<uint32_t>(static_cast<int32_t>(diagonal)),
      },
      static_cast<uint64_t>(self.numel()),
      "Ventus vectrilf32 metadata buffer payload was not found in .data file",
      "vectrilf32");
}

void launchWhere(
    const at::Tensor& condition,
    const at::Tensor& self,
    const at::Tensor& other,
    at::Tensor& out) {
  TORCH_CHECK(
      canUseWhereKernel(condition, self, other),
      "Ventus runtime where kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus &&
          out.scalar_type() == c10::ScalarType::Float &&
          out.is_contiguous() &&
          out.storage_offset() == 0,
      "Ventus runtime where expects contiguous float output on Ventus");
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("where_f32").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("where_f32");
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  launchFlatKernelCommon(
      resolved_artifacts, artifact, artifact_words,
      {
          static_cast<uint32_t>(bufferFromTensor(condition).device_address),
          static_cast<uint32_t>(bufferFromTensor(self).device_address),
          static_cast<uint32_t>(bufferFromTensor(other).device_address),
          static_cast<uint32_t>(bufferFromTensor(out).device_address),
          static_cast<uint32_t>(self.numel()),
      },
      static_cast<uint64_t>(self.numel()),
      "Ventus vecwheref32 metadata buffer payload was not found in .data file",
      "vecwheref32");
}

void launchSoftmax(const at::Tensor& self, int64_t dim, bool half_to_float, at::Tensor& out) {
  TORCH_CHECK(
      canUseSoftmaxKernel(self, dim, half_to_float),
      "Ventus runtime softmax kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus &&
          out.scalar_type() == self.scalar_type() &&
          out.is_contiguous() &&
          out.storage_offset() == 0,
      "Ventus runtime softmax expects contiguous output with matching dtype on Ventus");

  const auto dt = self.scalar_type();
  const uint64_t cols = static_cast<uint64_t>(self.size(self.dim() - 1));
  const uint64_t rows = static_cast<uint64_t>(self.numel()) / cols;

  const char* op_name = dt == c10::ScalarType::Half    ? "softmax_f16"
                       : dt == c10::ScalarType::BFloat16 ? "softmax_bf16"
                       : "softmax_f32";
  const char* stem = dt == c10::ScalarType::Half    ? "vecsoftmax_f16"
                    : dt == c10::ScalarType::BFloat16 ? "vecsoftmax_bf16"
                    : "vecsoftmaxf32";
  const uint32_t cols_arg = dt == c10::ScalarType::Float
      ? static_cast<uint32_t>(cols)
      : static_cast<uint32_t>(cols / 2);

  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot(op_name).mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked(op_name);
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  std::string error_msg = std::string("Ventus ") + stem + " metadata buffer payload was not found in .data file";
  launchSingleWorkgroupPerOutputCommon(
      resolved_artifacts, artifact, artifact_words,
      {
          static_cast<uint32_t>(bufferFromTensor(self).device_address),
          static_cast<uint32_t>(bufferFromTensor(out).device_address),
          static_cast<uint32_t>(rows),
          cols_arg,
      },
      rows,
      error_msg.c_str(),
      stem);
}

void launchArange(
    const c10::Scalar& start,
    const c10::Scalar& /*end*/,
    const c10::Scalar& step,
    at::Tensor& out) {
  TORCH_CHECK(
      canUseArangeKernel(start, start, step, out),
      "Ventus runtime arange kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus &&
          out.is_contiguous() &&
          out.storage_offset() == 0,
      "Ventus runtime arange expects contiguous output on Ventus");
  const uint64_t n = static_cast<uint64_t>(out.numel());
  if (out.scalar_type() == c10::ScalarType::Float) {
    auto& state = driverState();
    std::lock_guard<std::mutex> launch_lock(state.slot("arange_f32").mtx);
    const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("arange_f32");
    validateRequestedProfileAgainstHardware();
    const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
    const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
    const float args[2] = {start.toFloat(), step.toFloat()};
    auto args_data_ptr = allocateDataPtr(sizeof(args), 0);
    copyH2D(bufferFromDataPtr(args_data_ptr), args, sizeof(args));
    launchFlatKernelCommon(
        resolved_artifacts, artifact, artifact_words,
        {
            static_cast<uint32_t>(bufferFromDataPtr(args_data_ptr).device_address),
            static_cast<uint32_t>(bufferFromTensor(out).device_address),
            static_cast<uint32_t>(n),
        },
        n,
        "Ventus vecarangef32 metadata buffer payload was not found in .data file",
        "vecarangef32");
  } else {
    auto& state = driverState();
    std::lock_guard<std::mutex> launch_lock(state.slot("arange_i64").mtx);
    const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("arange_i64");
    validateRequestedProfileAgainstHardware();
    const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
    const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
    const int64_t args[2] = {start.toLong(), step.toLong()};
    auto args_data_ptr = allocateDataPtr(sizeof(args), 0);
    copyH2D(bufferFromDataPtr(args_data_ptr), args, sizeof(args));
    launchFlatKernelCommon(
        resolved_artifacts, artifact, artifact_words,
        {
            static_cast<uint32_t>(bufferFromDataPtr(args_data_ptr).device_address),
            static_cast<uint32_t>(bufferFromTensor(out).device_address),
            static_cast<uint32_t>(n),
        },
        n,
        "Ventus vecarangei64 metadata buffer payload was not found in .data file",
        "vecarangei64");
  }
}

void launchIndexSelect(
    const at::Tensor& self,
    int64_t dim,
    const at::Tensor& index,
    at::Tensor& out) {
  TORCH_CHECK(
      canUseIndexSelectKernel(self, dim, index),
      "Ventus runtime index_select kernel requirements are not satisfied");
  TORCH_CHECK(
      out.device().type() == c10::DeviceType::Ventus &&
          out.scalar_type() == self.scalar_type() &&
          out.is_contiguous() &&
          out.storage_offset() == 0,
      "Ventus runtime index_select expects contiguous output with matching dtype on Ventus");
  const auto dt = self.scalar_type();
  const int64_t normalized_dim = normalizeVentusDim(dim, self.dim());
  uint64_t inner = 1;
  for (int64_t d = normalized_dim + 1; d < self.dim(); ++d) {
    inner *= static_cast<uint64_t>(self.size(d));
  }
  const uint32_t src_dim = static_cast<uint32_t>(self.size(normalized_dim));
  const uint32_t index_len = static_cast<uint32_t>(index.numel());
  uint64_t n = static_cast<uint64_t>(out.numel());
  // For 2-byte types, reuse the f32 kernel by treating each pair of elements
  // as one 32-bit word.  Halve both inner and n so the kernel's flat indexing
  // operates on uint32 granularity while the index[] lookup stays correct.
  if (dt != c10::ScalarType::Float) {
    inner /= 2;
    n /= 2;
  }
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot("index_select_f32").mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked("index_select_f32");
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  launchFlatKernelCommon(
      resolved_artifacts, artifact, artifact_words,
      {
          static_cast<uint32_t>(bufferFromTensor(self).device_address),
          static_cast<uint32_t>(bufferFromTensor(index).device_address),
          static_cast<uint32_t>(bufferFromTensor(out).device_address),
          static_cast<uint32_t>(inner),
          src_dim,
          index_len,
          static_cast<uint32_t>(n),
      },
      n,
      "Ventus vecindexselectf32 metadata buffer payload was not found in .data file",
      "vecindexselectf32");
}

bool canUseLayerNormKernel(
    const at::Tensor& input,
    c10::IntArrayRef normalized_shape,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias) {
  if (input.device().type() != c10::DeviceType::Ventus) return false;
  const auto dt = input.scalar_type();
  if (dt != c10::ScalarType::Float && dt != c10::ScalarType::Half) return false;
  if (!input.is_contiguous() || input.storage_offset() != 0) return false;
  if (normalized_shape.size() != 1) return false;
  if (input.dim() < 1) return false;
  if (input.size(input.dim() - 1) != normalized_shape[0]) return false;
  if (dt == c10::ScalarType::Half && normalized_shape[0] % 2 != 0) return false;
  if (weight.has_value()) {
    if (weight->scalar_type() != dt) return false;
    if (!weight->is_contiguous() || weight->storage_offset() != 0) return false;
  }
  if (bias.has_value()) {
    if (bias->scalar_type() != dt) return false;
    if (!bias->is_contiguous() || bias->storage_offset() != 0) return false;
  }
  return input.numel() > 0;
}

void launchLayerNorm(
    const at::Tensor& input,
    c10::IntArrayRef normalized_shape,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias,
    double eps,
    at::Tensor& output,
    at::Tensor& mean_out,
    at::Tensor& rstd_out) {
  TORCH_CHECK(
      canUseLayerNormKernel(input, normalized_shape, weight, bias),
      "Ventus runtime layer_norm kernel requirements are not satisfied");
  const uint32_t norm_size = static_cast<uint32_t>(normalized_shape[0]);
  const uint64_t num_rows = static_cast<uint64_t>(input.numel()) / norm_size;

  const auto dt = input.scalar_type();
  const char* op_name = dt == c10::ScalarType::Half ? "layer_norm_f16" : "layer_norm_f32";
  const char* stem = dt == c10::ScalarType::Half ? "veclayernormf16" : "veclayernormf32";
  const uint32_t norm_arg = dt == c10::ScalarType::Half
      ? norm_size / 2   /* norm_pairs for packed f16x2 */
      : norm_size;

  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot(op_name).mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked(op_name);
  validateRequestedProfileAgainstHardware();
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);

  float eps_f = static_cast<float>(eps);
  uint32_t eps_bits;
  std::memcpy(&eps_bits, &eps_f, sizeof(eps_bits));

  std::string error_msg = std::string("Ventus ") + stem + " metadata buffer payload was not found in .data file";
  launchSingleWorkgroupPerOutputCommon(
      resolved_artifacts, artifact, artifact_words,
      {
          static_cast<uint32_t>(bufferFromTensor(input).device_address),
          static_cast<uint32_t>(bufferFromTensor(*weight).device_address),
          static_cast<uint32_t>(bufferFromTensor(*bias).device_address),
          static_cast<uint32_t>(bufferFromTensor(output).device_address),
          static_cast<uint32_t>(bufferFromTensor(mean_out).device_address),
          static_cast<uint32_t>(bufferFromTensor(rstd_out).device_address),
          static_cast<uint32_t>(num_rows),
          norm_arg,
          eps_bits,
      },
      num_rows,
      error_msg.c_str(),
      stem);
}

} // namespace at::ventus::runtime
