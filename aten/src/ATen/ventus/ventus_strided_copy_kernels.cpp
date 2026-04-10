#include <ATen/Tensor.h>
#include <ATen/ventus/VentusRuntime.h>
#include <ATen/ventus/ventus_runtime_internal.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace at::ventus::runtime {
namespace {

constexpr int64_t kMaxCopyDims = 8;

bool hasPositiveStrides(const at::Tensor& tensor) {
  for (int64_t dim = 0; dim < tensor.dim(); ++dim) {
    if (tensor.stride(dim) <= 0) {
      return false;
    }
  }
  return true;
}

bool hasNonNegativeStrides(const at::Tensor& tensor) {
  for (int64_t dim = 0; dim < tensor.dim(); ++dim) {
    if (tensor.stride(dim) < 0) {
      return false;
    }
  }
  return true;
}

bool isPositiveNonOverlapping(const at::Tensor& tensor) {
  if (!hasPositiveStrides(tensor)) {
    return false;
  }
  std::vector<std::pair<int64_t, int64_t>> dim_order;
  dim_order.reserve(tensor.dim());
  for (int64_t dim = 0; dim < tensor.dim(); ++dim) {
    if (tensor.size(dim) <= 1) {
      continue;
    }
    dim_order.emplace_back(tensor.stride(dim), tensor.size(dim));
  }
  std::sort(dim_order.begin(), dim_order.end());
  int64_t required_stride = 1;
  for (const auto& [stride, size] : dim_order) {
    if (stride < required_stride) {
      return false;
    }
    required_stride *= size;
  }
  return true;
}

bool isReadableSourceView(const at::Tensor& tensor) {
  return hasNonNegativeStrides(tensor);
}

bool isSupportedStridedCopyDtype(c10::ScalarType dtype) {
  switch (dtype) {
    case c10::ScalarType::Float:
    case c10::ScalarType::Half:
    case c10::ScalarType::BFloat16:
    case c10::ScalarType::Long:
    case c10::ScalarType::Bool:
      return true;
    default:
      return false;
  }
}

const char* stridedCopyOpName(c10::ScalarType dtype) {
  switch (dtype) {
    case c10::ScalarType::Float:
      return "strided_copy_f32";
    case c10::ScalarType::Half:
      return "strided_copy_f16";
    case c10::ScalarType::BFloat16:
      return "strided_copy_bf16";
    case c10::ScalarType::Long:
      return "strided_copy_i64";
    case c10::ScalarType::Bool:
      return "strided_copy_bool";
    default:
      TORCH_CHECK(false, "Ventus strided copy unsupported dtype ", dtype);
  }
}

const char* stridedCopyKernelName(c10::ScalarType dtype) {
  switch (dtype) {
    case c10::ScalarType::Float:
      return "strided_copy_f32";
    case c10::ScalarType::Half:
      return "strided_copy_f16";
    case c10::ScalarType::BFloat16:
      return "strided_copy_bf16";
    case c10::ScalarType::Long:
      return "strided_copy_i64";
    case c10::ScalarType::Bool:
      return "strided_copy_bool";
    default:
      TORCH_CHECK(false, "Ventus strided copy unsupported dtype ", dtype);
  }
}

std::vector<uint32_t> stridedCopyArgs(
    const at::Tensor& src,
    const at::Tensor& dst) {
  std::vector<uint32_t> args;
  args.reserve(6 + kMaxCopyDims * 3);
  args.push_back(static_cast<uint32_t>(bufferFromTensor(src).device_address));
  args.push_back(static_cast<uint32_t>(bufferFromTensor(dst).device_address));
  args.push_back(static_cast<uint32_t>(src.numel()));
  args.push_back(static_cast<uint32_t>(src.dim()));
  args.push_back(static_cast<uint32_t>(src.storage_offset()));
  args.push_back(static_cast<uint32_t>(dst.storage_offset()));

  for (int64_t dim = 0; dim < kMaxCopyDims; ++dim) {
    args.push_back(dim < src.dim() ? static_cast<uint32_t>(src.size(dim)) : 1u);
  }
  for (int64_t dim = 0; dim < kMaxCopyDims; ++dim) {
    args.push_back(dim < src.dim() ? static_cast<uint32_t>(src.stride(dim)) : 0u);
  }
  for (int64_t dim = 0; dim < kMaxCopyDims; ++dim) {
    args.push_back(dim < dst.dim() ? static_cast<uint32_t>(dst.stride(dim)) : 0u);
  }
  return args;
}

} // namespace

bool canUseStridedCopyKernel(const at::Tensor& src, const at::Tensor& dst) {
  if (src.device().type() != c10::DeviceType::Ventus ||
      dst.device().type() != c10::DeviceType::Ventus) {
    return false;
  }
  if (src.scalar_type() != dst.scalar_type()) {
    return false;
  }
  if (!isSupportedStridedCopyDtype(src.scalar_type())) {
    return false;
  }
  if (src.dim() != dst.dim() || src.dim() > kMaxCopyDims) {
    return false;
  }
  if (!src.sizes().equals(dst.sizes())) {
    return false;
  }
  if (src.numel() == 0) {
    return false;
  }
  if (!isReadableSourceView(src) || !isPositiveNonOverlapping(dst)) {
    return false;
  }
  return true;
}

void launchStridedCopy(const at::Tensor& src, at::Tensor& dst) {
  TORCH_CHECK(
      canUseStridedCopyKernel(src, dst),
      "Ventus strided copy kernel requirements are not satisfied for src(",
      src.sizes(),
      ", strides=",
      src.strides(),
      ", offset=",
      src.storage_offset(),
      ", dtype=",
      src.scalar_type(),
      ") dst(",
      dst.sizes(),
      ", strides=",
      dst.strides(),
      ", offset=",
      dst.storage_offset(),
      ", dtype=",
      dst.scalar_type(),
      ")");

  const char* op_name = stridedCopyOpName(src.scalar_type());
  const char* kernel_name = stridedCopyKernelName(src.scalar_type());
  auto& state = driverState();
  std::lock_guard<std::mutex> launch_lock(state.slot(op_name).mtx);
  const auto resolved_artifacts = prepareKernelArtifactsReadyLocked(op_name);
  const auto artifact = readArtifactLaunchInfo(resolved_artifacts.metadata_path);
  const auto artifact_words = readDataWords32(resolved_artifacts.data_path);
  const auto error_message =
      std::string("Ventus ") + kernel_name +
      " metadata buffer payload was not found in .data file";
  launchFlatKernelCommon(
      resolved_artifacts,
      artifact,
      artifact_words,
      stridedCopyArgs(src, dst),
      static_cast<uint64_t>(src.numel()),
      error_message.c_str(),
      kernel_name);
}

} // namespace at::ventus::runtime
