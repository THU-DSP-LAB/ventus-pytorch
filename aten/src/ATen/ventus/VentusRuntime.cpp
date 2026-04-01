#include <ATen/Tensor.h>
#include <ATen/ventus/ventus_runtime_internal.h>
#include <ATen/ventus/VentusRuntime.h>

#include <c10/util/Exception.h>

#include <dlfcn.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace at::ventus::runtime {
namespace {

uint64_t parseHexWord(const std::string& line) {
  return std::strtoull(line.c_str(), nullptr, 16);
}

std::vector<uint64_t> readMetadataWords64(const std::string& metadata_path) {
  std::ifstream input(metadata_path);
  TORCH_CHECK(input.good(), "Failed to open Ventus metadata file: ", metadata_path);
  std::vector<uint64_t> words32;
  std::string line;
  while (std::getline(input, line)) {
    if (line.empty()) {
      continue;
    }
    words32.push_back(parseHexWord(line));
  }
  TORCH_CHECK(words32.size() % 2 == 0, "Ventus metadata file has odd 32-bit word count: ", metadata_path);
  std::vector<uint64_t> words64;
  words64.reserve(words32.size() / 2);
  for (size_t i = 0; i < words32.size(); i += 2) {
    words64.push_back(words32[i] | (words32[i + 1] << 32));
  }
  return words64;
}

std::string prefixedDriverPath() {
  const char* prefix = std::getenv("VENTUS_INSTALL_PREFIX");
  if (!prefix || prefix[0] == '\0') {
    return {};
  }
  return std::string(prefix) + "/lib/libventus_driver.so";
}

bool envFlagEnabled(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr) {
    return false;
  }
  return std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 &&
      std::strcmp(value, "False") != 0;
}

std::filesystem::path perfSidecarDir() {
  const char* value = std::getenv("VENTUS_BENCH_PERF_DIR");
  if (value == nullptr || value[0] == '\0') {
    return ".";
  }
  return value;
}

std::string sanitizePerfBasename(const char* kernel_name) {
  const char* input = (kernel_name && kernel_name[0] != '\0') ? kernel_name : "unknown_kernel";
  std::string output;
  output.reserve(std::strlen(input));
  for (const char ch : std::string(input)) {
    const bool allowed =
        (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
        (ch >= '0' && ch <= '9') || ch == '_' || ch == '-' || ch == '.';
    output.push_back(allowed ? ch : '_');
  }
  return output;
}

void dumpPerfSidecarAfterLaunch(const std::string& kernel_name) {
  if (canonicalBackendName() != "rtlsim" || !envFlagEnabled("VENTUS_BENCH_ENABLE_PERF")) {
    return;
  }

  auto& state = driverState();
  const std::string kernel_key =
      kernel_name.empty() ? std::string("unknown_kernel") : kernel_name;
  uint64_t launch_idx = 0;
  {
    std::lock_guard<std::mutex> lock(state.perf_mtx);
    launch_idx = state.perf_launch_counts[kernel_key]++;
  }

  std::error_code ec;
  const auto dir = perfSidecarDir();
  std::filesystem::create_directories(dir, ec);
  if (ec) {
    std::fprintf(
        stderr,
        "[ventus-perf] failed to create perf dir %s: %s\n",
        dir.string().c_str(),
        ec.message().c_str());
    return;
  }

  const auto path =
      dir / (sanitizePerfBasename(kernel_key.c_str()) + "_" + std::to_string(launch_idx) + ".perf.json");
  FILE* fp = std::fopen(path.string().c_str(), "w");
  if (fp == nullptr) {
    std::fprintf(
        stderr,
        "[ventus-perf] failed to open perf sidecar %s\n",
        path.string().c_str());
    return;
  }

  const int rc = state.api.vt_dump_perf(state.device, fp);
  std::fclose(fp);
  if (rc != 0) {
    std::remove(path.string().c_str());
    std::fprintf(
        stderr,
        "[ventus-perf] vt_dump_perf failed for %s (rc=%d)\n",
        path.string().c_str(),
        rc);
  }
}

template <typename Fn>
Fn loadSymbol(void* library_handle, const char* symbol_name) {
  auto* symbol = dlsym(library_handle, symbol_name);
  TORCH_CHECK(symbol, "Failed to resolve Ventus driver symbol: ", symbol_name);
  return reinterpret_cast<Fn>(symbol);
}

DriverState* createDriverState() {
  auto* state = new DriverState();
  state->library_handle = dlopen("libventus_driver.so", RTLD_NOW | RTLD_LOCAL);
  if (!state->library_handle) {
    auto prefixed_path = prefixedDriverPath();
    if (!prefixed_path.empty()) {
      state->library_handle = dlopen(prefixed_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    }
  }
  TORCH_CHECK(
      state->library_handle,
      "Failed to load libventus_driver.so. Ensure `VENTUS_INSTALL_PREFIX` or `LD_LIBRARY_PATH` points to the Ventus driver installation.");

  state->api.vt_dev_open = loadSymbol<decltype(state->api.vt_dev_open)>(state->library_handle, "vt_dev_open");
  state->api.vt_dev_caps = loadSymbol<decltype(state->api.vt_dev_caps)>(state->library_handle, "vt_dev_caps");
  state->api.vt_dev_close = loadSymbol<decltype(state->api.vt_dev_close)>(state->library_handle, "vt_dev_close");
  state->api.vt_root_mem_alloc = loadSymbol<decltype(state->api.vt_root_mem_alloc)>(state->library_handle, "vt_root_mem_alloc");
  state->api.vt_root_mem_free = loadSymbol<decltype(state->api.vt_root_mem_free)>(state->library_handle, "vt_root_mem_free");
  state->api.vt_buf_alloc = loadSymbol<decltype(state->api.vt_buf_alloc)>(state->library_handle, "vt_buf_alloc");
  state->api.vt_buf_free = loadSymbol<decltype(state->api.vt_buf_free)>(state->library_handle, "vt_buf_free");
  state->api.vt_one_buf_free = loadSymbol<decltype(state->api.vt_one_buf_free)>(state->library_handle, "vt_one_buf_free");
  state->api.vt_copy_to_dev = loadSymbol<decltype(state->api.vt_copy_to_dev)>(state->library_handle, "vt_copy_to_dev");
  state->api.vt_copy_from_dev = loadSymbol<decltype(state->api.vt_copy_from_dev)>(state->library_handle, "vt_copy_from_dev");
  state->api.vt_start = loadSymbol<decltype(state->api.vt_start)>(state->library_handle, "vt_start");
  state->api.vt_ready_wait = loadSymbol<decltype(state->api.vt_ready_wait)>(state->library_handle, "vt_ready_wait");
  state->api.vt_upload_kernel_file = loadSymbol<decltype(state->api.vt_upload_kernel_file)>(state->library_handle, "vt_upload_kernel_file");
  state->api.vt_dump_perf = loadSymbol<decltype(state->api.vt_dump_perf)>(state->library_handle, "vt_dump_perf");

  checkDriverCall(state->api.vt_dev_open(&state->device), "vt_dev_open");
  int root_mem_rc = state->api.vt_root_mem_alloc(state->device, static_cast<int>(state->task_id));
  const char* backend = std::getenv("VENTUS_BACKEND");
  bool is_spike = backend && (std::string(backend) == "spike" || std::string(backend) == "isa");
  if (!(is_spike && root_mem_rc == -1)) {
    checkDriverCall(root_mem_rc, "vt_root_mem_alloc");
  }
  for (const char* op : {"vecadd", "addmm", "addmm_mma", "mul", "sub", "div", "relu", "tanh",
                          "neg", "sum", "mean", "cumsum", "eq_scalar", "ne_scalar", "ne_tensor",
                          "bitwise_not_bool", "lt_scalar", "lt_scalar_f32", "rsub_scalar", "bitwise_or_bool",
                          "bitwise_and_bool", "bitwise_and_i64_bool", "masked_fill_i64_bool",
                          "any_bool", "max_i64", "argmax_f32", "isin_i64", "pow_scalar_f32",
                          "addcmul_f32", "tril_f32", "where_f32", "softmax_f32", "arange_f32",
                          "arange_i64", "index_select_f32", "isneginf_f32", "all_bool",
                          "add_i64", "sub_i64", "mul_i64",
                          "gelu_f32", "gelu_f16", "gelu_bf16",
                          "silu_f32", "silu_f16", "silu_bf16",
                          "rsqrt_f32",
                          "vecadd_f16", "vecadd_bf16",
                          "vecdiv_f16", "vecdiv_bf16",
                          "vecmul_f16", "vecmul_bf16",
                          "vecsub_f16", "vecsub_bf16",
                          "vecneg_f16", "vecneg_bf16",
                          "convert_f32_f16", "convert_f16_f32",
                          "convert_f32_bf16", "convert_bf16_f32",
                          "addmm_mma_bf16",
                          "layer_norm_f32", "layer_norm_f16",
                          "softmax_f16", "softmax_bf16",
                          "gemm_tf32"}) {
    state->kernels.try_emplace(op);
  }
  return state;
}

std::optional<uint64_t> getenvU64(const char* name) {
  if (const char* value = std::getenv(name)) {
    return std::strtoull(value, nullptr, 10);
  }
  return std::nullopt;
}

std::optional<uint64_t> queryDriverCap(uint64_t cap_id) {
  auto& state = driverState();
  uint64_t value = 0;
  int rc = state.api.vt_dev_caps(&state.device, cap_id, &value);
  if (rc == 0) {
    return value;
  }
  return std::nullopt;
}

std::string profileNameFor(uint64_t num_warp, uint64_t num_thread) {
  std::ostringstream stream;
  stream << num_warp << "w" << num_thread << "t";
  return stream.str();
}

bool isFallbackProfileLabel(const std::string& profile_name) {
  return profile_name == kDefaultProfileName || profile_name == "fallback";
}

std::vector<uint32_t> extractMetadataWordsOrThrow(
    const ArtifactLaunchInfo& artifact,
    const std::vector<uint32_t>& artifact_words,
    const char* missing_metadata_msg) {
  std::vector<uint32_t> metadata_words;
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
  TORCH_CHECK(!metadata_words.empty(), missing_metadata_msg);
  return metadata_words;
}

void patchLaunchMetadata(
    std::vector<uint32_t>& metadata_words,
    uint64_t arg_buffer_address,
    uint64_t global_threads,
    uint64_t local_threads) {
  metadata_words[1] = static_cast<uint32_t>(arg_buffer_address);
  if (metadata_words.size() > 3) {
    metadata_words[3] = static_cast<uint32_t>(global_threads);
  }
  if (metadata_words.size() > 6) {
    metadata_words[6] = static_cast<uint32_t>(local_threads);
  }
  if (metadata_words.size() > 12) {
    metadata_words[12] = 0;
  }
  if (metadata_words.size() > 13) {
    metadata_words[13] = 0;
  }
}

} // namespace

void checkDriverCall(int rc, const char* what) {
  TORCH_CHECK(rc == 0, "Ventus driver call failed: ", what, " rc=", rc);
}

DriverState& driverState() {
  static DriverState* state = createDriverState();
  return *state;
}

uint64_t bufferSizeForBase(const ArtifactLaunchInfo& artifact, uint64_t base) {
  for (size_t i = 0; i < artifact.buffer_bases.size(); ++i) {
    if (artifact.buffer_bases[i] == base) {
      return artifact.buffer_sizes[i];
    }
  }
  TORCH_CHECK(false, "Ventus artifact does not contain buffer base 0x", std::hex, base);
}

uint64_t bufferAllocSizeForBase(const ArtifactLaunchInfo& artifact, uint64_t base) {
  for (size_t i = 0; i < artifact.buffer_bases.size(); ++i) {
    if (artifact.buffer_bases[i] == base) {
      return artifact.buffer_alloc_sizes[i];
    }
  }
  TORCH_CHECK(false, "Ventus artifact does not contain alloc buffer base 0x", std::hex, base);
}

std::vector<uint32_t> readDataWords32(const std::string& data_path) {
  std::ifstream input(data_path);
  TORCH_CHECK(input.good(), "Failed to open Ventus data file: ", data_path);
  std::vector<uint32_t> words;
  std::string line;
  while (std::getline(input, line)) {
    if (line.empty()) {
      continue;
    }
    words.push_back(static_cast<uint32_t>(parseHexWord(line)));
  }
  return words;
}

ArtifactLaunchInfo readArtifactLaunchInfo(const std::string& metadata_path) {
  auto values = readMetadataWords64(metadata_path);
  TORCH_CHECK(values.size() >= 14, "Ventus artifact metadata is too short: ", metadata_path);
  ArtifactLaunchInfo info;
  info.start_addr = values[0];
  info.kernel_id = values[1];
  info.kernel_size = {values[2], values[3], values[4]};
  info.wf_size = values[5];
  info.wg_size = values[6];
  info.metadata_base_address = values[7];
  info.lds_size = values[8];
  info.pds_size = values[9];
  info.sgpr_usage = values[10];
  info.vgpr_usage = values[11];
  info.pds_base_address = values[12];
  info.num_buffer = values[13];
  size_t idx = 14;
  TORCH_CHECK(values.size() >= idx + info.num_buffer * 3, "Ventus artifact metadata buffer tables are incomplete: ", metadata_path);
  info.buffer_bases.assign(values.begin() + idx, values.begin() + idx + info.num_buffer);
  idx += info.num_buffer;
  info.buffer_sizes.assign(values.begin() + idx, values.begin() + idx + info.num_buffer);
  idx += info.num_buffer;
  info.buffer_alloc_sizes.assign(values.begin() + idx, values.begin() + idx + info.num_buffer);
  return info;
}

void validateRequestedProfileAgainstHardware() {
  const auto requested_num_warp = getenvU64("NUM_WARP");
  const auto requested_num_thread = getenvU64("NUM_THREAD");
  if (!requested_num_warp && !requested_num_thread) {
    return;
  }

  TORCH_CHECK(
      requested_num_warp && requested_num_thread,
      "Ventus profile selection requires both NUM_WARP and NUM_THREAD to be set together");

  const auto detected_num_warp = queryDriverCap(kCapsMaxWarps);
  const auto detected_num_thread = queryDriverCap(kCapsMaxThreads);
  TORCH_CHECK(
      detected_num_warp && detected_num_thread,
      "Ventus runtime could not query hardware caps for backend ",
      canonicalBackendName(),
      " while validating requested profile ",
      profileNameFor(*requested_num_warp, *requested_num_thread));

  TORCH_CHECK(
      *requested_num_warp == *detected_num_warp &&
          *requested_num_thread == *detected_num_thread,
      "Ventus profile mismatch for backend ",
      canonicalBackendName(),
      ": requested ",
      profileNameFor(*requested_num_warp, *requested_num_thread),
      " but hardware reports ",
      profileNameFor(*detected_num_warp, *detected_num_thread),
      " (num_warp=",
      *detected_num_warp,
      ", num_thread=",
      *detected_num_thread,
      ")");
}

void validateAddProfileConsistency(
    const ResolvedKernelArtifacts& resolved_artifacts,
    const ArtifactLaunchInfo& artifact,
    uint64_t launch_wf_size,
    uint64_t launch_wg_size) {
  const auto requested_profile = [&]() -> std::optional<std::string> {
    const auto num_warp = getenvU64("NUM_WARP");
    const auto num_thread = getenvU64("NUM_THREAD");
    if (!num_warp || !num_thread) {
      return std::nullopt;
    }
    return profileNameFor(*num_warp, *num_thread);
  }();
  const auto artifact_profile = profileNameFor(artifact.wg_size, artifact.wf_size);
  const auto launch_profile = profileNameFor(launch_wg_size, launch_wf_size);
  const auto detected_num_warp = queryDriverCap(kCapsMaxWarps);
  const auto detected_num_thread = queryDriverCap(kCapsMaxThreads);

  TORCH_CHECK(
      detected_num_warp && detected_num_thread,
      "Ventus runtime could not query hardware caps for backend ",
      canonicalBackendName(),
      " while validating artifact profile consistency");

  const auto hardware_profile = profileNameFor(*detected_num_warp, *detected_num_thread);

  if (requested_profile && resolved_artifacts.profile_name != kOverrideProfileName) {
    TORCH_CHECK(
        resolved_artifacts.profile_name == *requested_profile,
        "Ventus resolved artifact profile mismatch for backend ",
        resolved_artifacts.backend_name,
        ": requested ",
        *requested_profile,
        " but resolved ",
        resolved_artifacts.profile_name,
        " from ",
        resolved_artifacts.kernel_path);
  }

  if (!isFallbackProfileLabel(resolved_artifacts.profile_name)) {
    TORCH_CHECK(
        resolved_artifacts.profile_name == artifact_profile,
        "Ventus artifact metadata profile mismatch for backend ",
        resolved_artifacts.backend_name,
        ": resolved profile ",
        resolved_artifacts.profile_name,
        " but metadata encodes ",
        artifact_profile);
  }

  TORCH_CHECK(
      artifact_profile == launch_profile,
      "Ventus runtime launch profile mismatch for backend ",
      resolved_artifacts.backend_name,
      ": artifact metadata encodes ",
      artifact_profile,
      " but runtime launch uses ",
      launch_profile);

  TORCH_CHECK(
      launch_profile == hardware_profile,
      "Ventus hardware profile mismatch for backend ",
      resolved_artifacts.backend_name,
      ": runtime launch uses ",
      launch_profile,
      " but hardware reports ",
      hardware_profile);

  if (requested_profile) {
    TORCH_CHECK(
        artifact_profile == *requested_profile,
        "Ventus requested profile mismatch for backend ",
        resolved_artifacts.backend_name,
        ": requested ",
        *requested_profile,
        " but artifact metadata encodes ",
        artifact_profile);
  }
}

std::pair<uint64_t, uint64_t> effectiveVecAddConfig(uint64_t fallback_wf_size, uint64_t fallback_wg_size) {
  uint64_t wf_size = getenvU64("VENTUS_VECADD_WF_SIZE").value_or(
      getenvU64("NUM_THREAD").value_or(
          queryDriverCap(kCapsMaxThreads).value_or(fallback_wf_size)));
  uint64_t wg_size = getenvU64("VENTUS_VECADD_WG_SIZE").value_or(
      getenvU64("NUM_WARP").value_or(
          queryDriverCap(kCapsMaxWarps).value_or(fallback_wg_size)));
  return {wf_size, wg_size};
}

std::pair<uint64_t, uint64_t> effectiveVecAddConfig(const ArtifactLaunchInfo& artifact) {
  return effectiveVecAddConfig(artifact.wf_size, artifact.wg_size);
}

std::pair<uint64_t, uint64_t> effectiveElementwiseConfig() {
  return effectiveVecAddConfig(
      kDefaultElementwiseWfSize, kDefaultElementwiseWgSize);
}

uint64_t effectiveElementwiseLocalThreads() {
  const auto [wf_size, wg_size] = effectiveElementwiseConfig();
  return wf_size * wg_size;
}

int64_t elementwiseAlignmentElems(c10::ScalarType dtype) {
  const int64_t local_threads =
      static_cast<int64_t>(effectiveElementwiseLocalThreads());
  if (dtype == c10::ScalarType::Half || dtype == c10::ScalarType::BFloat16) {
    // FP16/BF16 kernels consume packed pairs, so element alignment doubles.
    return local_threads * 2;
  }
  return local_threads;
}

ResolvedKernelArtifacts prepareKernelArtifactsReadyLocked(const char* op_name) {
  auto& state = driverState();
  auto& slot = state.slot(op_name);
  if (!slot.configured_artifacts) {
    const auto request = buildKernelArtifactRequest(op_name);
    if (std::string(op_name) == "vecadd") {
      slot.configured_artifacts = resolveVecAddArtifacts(request);
    } else {
      slot.configured_artifacts = resolveProfiledArtifactsForRequest(request);
    }
  }
  const auto artifacts = *slot.configured_artifacts;
  if (!slot.uploaded) {
    slot.kernel_path = artifacts.kernel_path;
    slot.metadata_path = artifacts.metadata_path;
    slot.data_path = artifacts.data_path;
    TORCH_CHECK(std::filesystem::exists(slot.kernel_path),
        "Ventus ", op_name, " kernel artifact not found: ", slot.kernel_path);
    TORCH_CHECK(std::filesystem::exists(slot.metadata_path),
        "Ventus ", op_name, " metadata artifact not found: ", slot.metadata_path);
    TORCH_CHECK(std::filesystem::exists(slot.data_path),
        "Ventus ", op_name, " data artifact not found: ", slot.data_path);
    slot.uploaded = true;
  }
  // Always set the kernel filename before launch — spike_device uses a global
  // srcfilename, so every kernel must re-set it even if already uploaded.
  checkDriverCall(
      state.api.vt_upload_kernel_file(state.device, slot.kernel_path.c_str(),
          static_cast<int>(kDefaultKernelId)),
      "vt_upload_kernel_file");
  return artifacts;
}

void launchFlatKernelCommon(
    const ResolvedKernelArtifacts& resolved_artifacts,
    const ArtifactLaunchInfo& artifact,
    const std::vector<uint32_t>& artifact_words,
    const std::vector<uint32_t>& arg_words,
    uint64_t global_threads,
    const char* missing_metadata_msg,
    const char* kernel_name) {
  const auto [wf_size, wg_size] = effectiveVecAddConfig(artifact);
  validateAddProfileConsistency(resolved_artifacts, artifact, wf_size, wg_size);
  const uint64_t local_threads = wf_size * wg_size;

  auto arg_data_ptr = allocateDataPtr(arg_words.size() * sizeof(uint32_t), 0);
  auto metadata_data_ptr =
      allocateDataPtr(bufferSizeForBase(artifact, artifact.metadata_base_address), 0);
  auto pds_data_ptr =
      allocateDataPtr(bufferAllocSizeForBase(artifact, artifact.pds_base_address), 0);
  copyH2D(
      bufferFromDataPtr(arg_data_ptr),
      arg_words.data(),
      arg_words.size() * sizeof(uint32_t));

  auto metadata_words =
      extractMetadataWordsOrThrow(artifact, artifact_words, missing_metadata_msg);
  patchLaunchMetadata(
      metadata_words,
      bufferFromDataPtr(arg_data_ptr).device_address,
      global_threads,
      local_threads);
  copyH2D(
      bufferFromDataPtr(metadata_data_ptr),
      metadata_words.data(),
      metadata_words.size() * sizeof(uint32_t));

  VentusLaunchDesc desc{};
  desc.kernel_id = artifact.kernel_id;
  desc.kernel_size = {
      (global_threads + local_threads - 1) / local_threads,
      1,
      1,
  };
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
    const char* kernel_name) {
  const auto [wf_size, wg_size] = effectiveVecAddConfig(artifact);
  validateAddProfileConsistency(resolved_artifacts, artifact, wf_size, wg_size);
  const uint64_t local_threads = wf_size * wg_size;
  const uint64_t output_numel = std::max<uint64_t>(outer * inner, 1);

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
  TORCH_CHECK(!metadata_words.empty(), missing_metadata_msg);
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
  desc.kernel_name = kernel_name;
  launchKernel(desc);
  wait();
}

void launchSingleWorkgroupPerOutputCommon(
    const ResolvedKernelArtifacts& resolved_artifacts,
    const ArtifactLaunchInfo& artifact,
    const std::vector<uint32_t>& artifact_words,
    const std::vector<uint32_t>& arg_words,
    uint64_t output_numel,
    const char* missing_metadata_msg,
    const char* kernel_name) {
  const auto [wf_size, wg_size] = effectiveVecAddConfig(artifact);
  validateAddProfileConsistency(resolved_artifacts, artifact, wf_size, wg_size);
  const uint64_t local_threads = wf_size * wg_size;

  auto arg_data_ptr = allocateDataPtr(arg_words.size() * sizeof(uint32_t), 0);
  auto metadata_data_ptr =
      allocateDataPtr(bufferSizeForBase(artifact, artifact.metadata_base_address), 0);
  auto pds_data_ptr =
      allocateDataPtr(bufferAllocSizeForBase(artifact, artifact.pds_base_address), 0);
  copyH2D(
      bufferFromDataPtr(arg_data_ptr),
      arg_words.data(),
      arg_words.size() * sizeof(uint32_t));

  auto metadata_words =
      extractMetadataWordsOrThrow(artifact, artifact_words, missing_metadata_msg);
  patchLaunchMetadata(
      metadata_words,
      bufferFromDataPtr(arg_data_ptr).device_address,
      output_numel * local_threads,
      local_threads);
  copyH2D(
      bufferFromDataPtr(metadata_data_ptr),
      metadata_words.data(),
      metadata_words.size() * sizeof(uint32_t));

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
  desc.kernel_name = kernel_name;
  launchKernel(desc);
  wait();
}

void stageArtifactBuffers(
    const ArtifactLaunchInfo& artifact,
    const std::vector<uint32_t>& artifact_words,
    uint64_t metadata_buffer_addr,
    uint64_t arg_buffer_addr,
    uint64_t pds_buffer_addr,
    const std::array<uint64_t, 3>& actual_arg_bases) {
  auto& state = driverState();
  size_t cursor_words = 0;
  for (size_t index = 0; index < artifact.num_buffer; ++index) {
    const uint64_t base = artifact.buffer_bases[index];
    const uint64_t size = artifact.buffer_sizes[index];
    TORCH_CHECK(size % 4 == 0, "Ventus artifact buffer size must be 4-byte aligned");
    const size_t word_count = static_cast<size_t>(size / 4);
    TORCH_CHECK(cursor_words + word_count <= artifact_words.size(), "Ventus artifact data is shorter than metadata describes");
    const uint32_t* src = artifact_words.data() + cursor_words;
    if (base == artifact.metadata_base_address) {
      std::vector<uint32_t> patched(src, src + word_count);
      patched[1] = static_cast<uint32_t>(arg_buffer_addr);
      if (patched.size() > 12) patched[12] = 0;
      if (patched.size() > 13) patched[13] = 0;
      checkDriverCall(state.api.vt_copy_to_dev(state.device, metadata_buffer_addr, patched.data(), size, state.task_id, kDefaultKernelId), "vt_copy_to_dev(metadata)");
    } else if (base == artifact.pds_base_address) {
      // zero-fill PDS; allocation already happened on device, nothing to upload
    } else {
      bool handled = false;
      for (size_t arg_index = 0; arg_index < 3 && arg_index < artifact.num_buffer; ++arg_index) {
        if (base == artifact.buffer_bases[arg_index]) {
          handled = true;
          break;
        }
      }
      (void)handled;
    }
    cursor_words += word_count;
  }
}

void initialize() { (void)driverState(); }

void deleteVentusAllocationContext(void* opaque_ctx) {
  if (!opaque_ctx) {
    return;
  }
  auto* ctx = static_cast<VentusAllocationContext*>(opaque_ctx);
  if (ctx->buffer.device_address != 0 && ctx->buffer.nbytes != 0) {
    auto& state = driverState();
    uint64_t device_address = ctx->buffer.device_address;
    checkDriverCall(
        state.api.vt_one_buf_free(
            state.device,
            static_cast<uint64_t>(ctx->buffer.nbytes),
            &device_address,
            ctx->buffer.task_id,
            ctx->buffer.kernel_id),
        "vt_one_buf_free");
  }
  delete ctx;
}

VentusAllocationContext* contextFromDataPtr(const c10::DataPtr& data_ptr) {
  auto* ctx = data_ptr.cast_context<VentusAllocationContext>(&deleteVentusAllocationContext);
  TORCH_CHECK(ctx, "Expected a Ventus allocation context");
  return ctx;
}

c10::DataPtr allocateDataPtr(size_t nbytes, c10::DeviceIndex device_index) {
  TORCH_CHECK(device_index <= 0, "Ventus runtime currently supports only device index 0, got ", device_index);
  auto& state = driverState();
  auto* ctx = new VentusAllocationContext{VentusBuffer{0, nbytes, device_index, state.task_id, kDefaultKernelId}};
  if (nbytes == 0) {
    return {nullptr, ctx, &deleteVentusAllocationContext, c10::Device(c10::DeviceType::Ventus, device_index)};
  }
  uint64_t device_address = 0;
  checkDriverCall(state.api.vt_buf_alloc(state.device, static_cast<uint64_t>(nbytes), &device_address, kReadWriteBuffer, state.task_id, kDefaultKernelId), "vt_buf_alloc");
  ctx->buffer.device_address = device_address;
  return {reinterpret_cast<void*>(static_cast<uintptr_t>(device_address)), ctx, &deleteVentusAllocationContext, c10::Device(c10::DeviceType::Ventus, device_index)};
}

const VentusBuffer& bufferFromDataPtr(const c10::DataPtr& data_ptr) { return contextFromDataPtr(data_ptr)->buffer; }
const VentusBuffer& bufferFromTensor(const at::Tensor& tensor) {
  TORCH_CHECK(tensor.device().type() == c10::DeviceType::Ventus, "Expected a Ventus tensor");
  return bufferFromDataPtr(tensor.storage().data_ptr());
}

void copyH2D(const VentusBuffer& dst, const void* src, size_t nbytes) {
  // Zero-sized Ventus tensors intentionally carry a null device address.
  if (nbytes == 0) {
    return;
  }
  auto& state = driverState();
  TORCH_CHECK(nbytes <= dst.nbytes, "Requested H2D copy exceeds Ventus buffer size");
  checkDriverCall(state.api.vt_copy_to_dev(state.device, dst.device_address, src, static_cast<uint64_t>(nbytes), dst.task_id, dst.kernel_id), "vt_copy_to_dev");
}

void copyD2H(void* dst, const VentusBuffer& src, size_t nbytes) {
  // Treat empty transfers as a no-op instead of touching the driver.
  if (nbytes == 0) {
    return;
  }
  auto& state = driverState();
  TORCH_CHECK(nbytes <= src.nbytes, "Requested D2H copy exceeds Ventus buffer size");
  checkDriverCall(state.api.vt_copy_from_dev(state.device, src.device_address, dst, static_cast<uint64_t>(nbytes), src.task_id, src.kernel_id), "vt_copy_from_dev");
}

void copyD2D(const VentusBuffer& dst, const VentusBuffer& src, size_t nbytes) {
  if (nbytes == 0) {
    return;
  }
  TORCH_CHECK(nbytes <= dst.nbytes && nbytes <= src.nbytes, "Requested D2D copy exceeds Ventus buffer size");
  std::vector<uint8_t> staging(nbytes);
  copyD2H(staging.data(), src, nbytes);
  copyH2D(dst, staging.data(), nbytes);
}

void uploadKernelFile(const char* filename, int kernel_id) {
  auto& state = driverState();
  checkDriverCall(state.api.vt_upload_kernel_file(state.device, filename, kernel_id), "vt_upload_kernel_file");
}

void launchKernel(const VentusLaunchDesc& desc) {
  auto& state = driverState();
  DriverMetadata metadata{desc.kernel_id, {desc.kernel_size[0], desc.kernel_size[1], desc.kernel_size[2]}, desc.wf_size, desc.wg_size, desc.metadata_base_address, desc.lds_size, desc.pds_size, desc.sgpr_usage, desc.vgpr_usage, desc.pds_base_address, desc.kernel_name};
  {
    std::lock_guard<std::mutex> lock(state.perf_mtx);
    state.active_perf_kernel_name =
        (desc.kernel_name && desc.kernel_name[0] != '\0')
        ? std::optional<std::string>(desc.kernel_name)
        : std::optional<std::string>("unknown_kernel");
  }
  checkDriverCall(state.api.vt_start(state.device, &metadata, state.task_id), "vt_start");
}

void wait(uint64_t timeout_ms) {
  auto& state = driverState();
  if (const char* env = std::getenv("VENTUS_TIMEOUT_MS")) {
    timeout_ms = std::strtoull(env, nullptr, 10);
  }
  checkDriverCall(state.api.vt_ready_wait(state.device, timeout_ms), "vt_ready_wait");
  std::optional<std::string> kernel_name;
  {
    std::lock_guard<std::mutex> lock(state.perf_mtx);
    kernel_name = state.active_perf_kernel_name;
    state.active_perf_kernel_name.reset();
  }
  if (kernel_name) {
    dumpPerfSidecarAfterLaunch(*kernel_name);
  }
}

void setKernelArtifacts(std::string kernel_path, std::string metadata_path, std::string data_path) {
  auto& state = driverState();
  auto& slot = state.slot("vecadd");
  std::lock_guard<std::mutex> lock(slot.mtx);
  slot.configured_artifacts = ResolvedKernelArtifacts{
      "vecadd",
      canonicalBackendName(),
      kOverrideProfileName,
      std::move(kernel_path),
      std::move(metadata_path),
      std::move(data_path),
  };
  slot.kernel_path = slot.configured_artifacts->kernel_path;
  slot.metadata_path = slot.configured_artifacts->metadata_path;
  slot.data_path = slot.configured_artifacts->data_path;
  slot.uploaded = false;
}

} // namespace at::ventus::runtime
