#pragma once

#include <ATen/ventus/VentusRuntime.h>

#include <c10/core/Allocator.h>

#include <cstdio>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace at::ventus::runtime {

using vt_device_h = void*;

constexpr int kReadWriteBuffer = 0;
constexpr uint64_t kDefaultTaskId = 0;
constexpr uint64_t kDefaultKernelId = 0;
constexpr uint64_t kCapsMaxWarps = 0x2;
constexpr uint64_t kCapsMaxThreads = 0x3;
constexpr char kDefaultProfileName[] = "default";
constexpr char kOverrideProfileName[] = "override";
constexpr uint64_t kDefaultElementwiseWfSize = 16;
constexpr uint64_t kDefaultElementwiseWgSize = 4;

struct DriverMetadata {
  uint64_t kernel_id;
  uint64_t kernel_size[3];
  uint64_t wf_size;
  uint64_t wg_size;
  uint64_t metaDataBaseAddr;
  uint64_t ldsSize;
  uint64_t pdsSize;
  uint64_t sgprUsage;
  uint64_t vgprUsage;
  uint64_t pdsBaseAddr;
  const char* kernel_name;
};

struct DriverApi {
  int (*vt_dev_open)(vt_device_h*);
  int (*vt_dev_caps)(vt_device_h*, uint64_t, uint64_t*);
  int (*vt_dev_close)(vt_device_h);
  int (*vt_root_mem_alloc)(vt_device_h, int);
  int (*vt_root_mem_free)(vt_device_h, int);
  int (*vt_buf_alloc)(vt_device_h, uint64_t, uint64_t*, int, uint64_t, uint64_t);
  int (*vt_buf_free)(vt_device_h, uint64_t, uint64_t*, uint64_t, uint64_t);
  int (*vt_one_buf_free)(vt_device_h, uint64_t, uint64_t*, uint64_t, uint64_t);
  int (*vt_copy_to_dev)(vt_device_h, uint64_t, const void*, uint64_t, uint64_t, uint64_t);
  int (*vt_copy_from_dev)(vt_device_h, uint64_t, void*, uint64_t, uint64_t, uint64_t);
  int (*vt_start)(vt_device_h, void*, uint64_t);
  int (*vt_ready_wait)(vt_device_h, uint64_t);
  int (*vt_upload_kernel_file)(vt_device_h, const char*, int);
  int (*vt_dump_perf)(vt_device_h, FILE*);
};

struct KernelSlot {
  std::mutex mtx;
  bool uploaded = false;
  std::optional<ResolvedKernelArtifacts> configured_artifacts;
  std::string kernel_path, metadata_path, data_path;
};

struct DriverState {
  void* library_handle = nullptr;
  DriverApi api{};
  vt_device_h device = nullptr;
  uint64_t task_id = kDefaultTaskId;
  std::unordered_map<std::string, KernelSlot> kernels;
  std::mutex perf_mtx;
  std::unordered_map<std::string, uint64_t> perf_launch_counts;
  std::optional<std::string> active_perf_kernel_name;
  KernelSlot& slot(const std::string& op_name) { return kernels.at(op_name); }
};

struct VentusAllocationContext {
  VentusBuffer buffer;
};

DriverState& driverState();
void checkDriverCall(int rc, const char* what);

ResolvedKernelArtifacts resolveVecAddArtifacts(const KernelArtifactRequest& request);
ResolvedKernelArtifacts resolveProfiledArtifactsForRequest(const KernelArtifactRequest& request);

ResolvedKernelArtifacts prepareKernelArtifactsReadyLocked(const char* op_name);

void launchFlatKernelCommon(
    const ResolvedKernelArtifacts& resolved_artifacts,
    const ArtifactLaunchInfo& artifact,
    const std::vector<uint32_t>& artifact_words,
    const std::vector<uint32_t>& arg_words,
    uint64_t global_threads,
    const char* missing_metadata_msg,
    const char* kernel_name);

void launchUnaryReductionCommon(
    const at::Tensor& self,
    at::Tensor& out,
    const ResolvedKernelArtifacts& resolved_artifacts,
    const ArtifactLaunchInfo& artifact,
    const std::vector<uint32_t>& artifact_words,
    uint64_t outer,
    uint64_t reduce,
    uint64_t inner,
    const char* missing_metadata_msg,
    const char* kernel_name);

void launchSingleWorkgroupPerOutputCommon(
    const ResolvedKernelArtifacts& resolved_artifacts,
    const ArtifactLaunchInfo& artifact,
    const std::vector<uint32_t>& artifact_words,
    const std::vector<uint32_t>& arg_words,
    uint64_t output_numel,
    const char* missing_metadata_msg,
    const char* kernel_name);

void validateRequestedProfileAgainstHardware();

ArtifactLaunchInfo readArtifactLaunchInfo(const std::string& metadata_path);
std::vector<uint32_t> readDataWords32(const std::string& data_path);

std::pair<uint64_t, uint64_t> effectiveVecAddConfig(uint64_t fallback_wf_size, uint64_t fallback_wg_size);
std::pair<uint64_t, uint64_t> effectiveVecAddConfig(const ArtifactLaunchInfo& artifact);
std::pair<uint64_t, uint64_t> effectiveElementwiseConfig();
uint64_t effectiveElementwiseLocalThreads();
int64_t elementwiseAlignmentElems(c10::ScalarType dtype);

void validateAddProfileConsistency(
    const ResolvedKernelArtifacts& resolved_artifacts,
    const ArtifactLaunchInfo& artifact,
    uint64_t launch_wf_size,
    uint64_t launch_wg_size);

std::string canonicalBackendName();

uint64_t bufferSizeForBase(const ArtifactLaunchInfo& artifact, uint64_t base);
uint64_t bufferAllocSizeForBase(const ArtifactLaunchInfo& artifact, uint64_t base);

bool isDenseContiguousVentusFloatTensor(const at::Tensor& tensor);
bool isMaterializableStridedVentusFloatTensor(const at::Tensor& tensor);
c10::DataPtr materializeDense2DTensorToContiguousVentus(const at::Tensor& tensor);
c10::DataPtr materializeDense3DTensorToContiguousVentus(const at::Tensor& tensor);

bool computeBoolBroadcastShape(
    const at::Tensor& self,
    const at::Tensor& other,
    std::array<uint32_t, 4>& out_sizes);
std::array<uint32_t, 4> canonicalBroadcastStrides(
    const at::Tensor& tensor,
    const std::array<uint32_t, 4>& out_sizes,
    int64_t out_ndim);
uint64_t productOfBroadcastSizes(const std::array<uint32_t, 4>& out_sizes);

int64_t normalizeVentusDim(int64_t dim, int64_t ndim);

} // namespace at::ventus::runtime
