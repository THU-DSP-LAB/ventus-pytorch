#include <ATen/ventus/ventus_runtime_internal.h>
#include <ATen/ventus/VentusRuntime.h>

#include <c10/util/Exception.h>

#include <dlfcn.h>

#include <cstdlib>
#include <filesystem>
#include <string>

namespace at::ventus::runtime {
namespace {

std::string sourceRoot() {
  namespace fs = std::filesystem;
  fs::path p(__FILE__);
  for (int i = 0; i < 6; ++i) {
    p = p.parent_path();
  }
  return p.string();
}

std::string currentBackendName() {
  if (const char* backend = std::getenv("VENTUS_BACKEND")) {
    if (backend[0] != '\0') {
      return backend;
    }
  }
  return "rtlsim";
}

} // namespace

std::string canonicalBackendName() {
  const auto backend = currentBackendName();
  if (backend == "rtl" || backend == "rtlsim" || backend == "gpgpu") {
    return "rtlsim";
  }
  if (backend == "cycle" || backend == "cyclesim" || backend == "systemc" || backend == "simulator") {
    return "cyclesim";
  }
  if (backend == "spike" || backend == "isa") {
    return "spike";
  }
  return backend;
}

std::filesystem::path installedKernelRoot() {
  Dl_info info{};
  if (dladdr(reinterpret_cast<void*>(&initialize), &info) != 0 && info.dli_fname) {
    const auto library_path = std::filesystem::path(info.dli_fname);
    const auto candidate = library_path.parent_path().parent_path() / "share/ventus/kernels";
    if (std::filesystem::exists(candidate)) {
      return candidate;
    }
  }
  if (const char* pytorch_dir = std::getenv("VENTUS_PYTORCH_DIR")) {
    if (pytorch_dir[0] != '\0') {
      return std::filesystem::path(pytorch_dir) / "torch/share/ventus/kernels";
    }
  }
  return std::filesystem::path(sourceRoot()) / "ventus-pytorch/torch/share/ventus/kernels";
}

std::filesystem::path sourceKernelRoot(const char* op_name) {
  return std::filesystem::path(sourceRoot()) /
      "ventus-pytorch/build/ventus-kernels" / op_name;
}

std::string artifactStemForOp(const std::string& op_name) {
  if (op_name == "vecadd") return "vecadd_0";
  if (op_name == "mul") return "vecmul_0";
  if (op_name == "sub") return "vecsub_0";
  if (op_name == "div") return "vecdiv_0";
  if (op_name == "relu") return "vecrelu_0";
  if (op_name == "tanh") return "vectanh_0";
  if (op_name == "neg") return "vecneg_0";
  if (op_name == "sum") return "vecsum_0";
  if (op_name == "mean") return "vecmean_0";
  if (op_name == "cumsum") return "veccumsum_0";
  if (op_name == "eq_scalar") return "veceqscalar_0";
  if (op_name == "ne_scalar") return "vecnescalar_0";
  if (op_name == "ne_tensor") return "vecnetensor_0";
  if (op_name == "bitwise_not_bool") return "vecbitwisenotbool_0";
  if (op_name == "lt_scalar") return "vecltscalar_0";
  if (op_name == "lt_scalar_f32") return "vecltscalarf32_0";
  if (op_name == "rsub_scalar") return "vecrsubscalar_0";
  if (op_name == "bitwise_or_bool") return "vecbitwiseorbool_0";
  if (op_name == "bitwise_and_bool") return "vecbitwiseandbool_0";
  if (op_name == "bitwise_and_i64_bool") return "vecbitwiseandi64bool_0";
  if (op_name == "masked_fill_i64_bool") return "vecmaskedfilli64bool_0";
  if (op_name == "any_bool") return "vecanybool_0";
  if (op_name == "max_i64") return "vecmaxi64_0";
  if (op_name == "argmax_f32") return "vecargmaxf32_0";
  if (op_name == "isin_i64") return "vecisini64_0";
  if (op_name == "pow_scalar_f32") return "vecpowscalarf32_0";
  if (op_name == "addcmul_f32") return "vecaddcmulf32_0";
  if (op_name == "tril_f32") return "vectrilf32_0";
  if (op_name == "where_f32") return "vecwheref32_0";
  if (op_name == "softmax_f32") return "vecsoftmaxf32_0";
  if (op_name == "arange_f32") return "vecarangef32_0";
  if (op_name == "arange_i64") return "vecarangei64_0";
  if (op_name == "index_select_f32") return "vecindexselectf32_0";
  if (op_name == "isneginf_f32") return "vecisneginff32_0";
  if (op_name == "all_bool") return "vecallbool_0";
  if (op_name == "add_i64") return "vecadd_i64_0";
  if (op_name == "sub_i64") return "vecsub_i64_0";
  if (op_name == "mul_i64") return "vecmul_i64_0";
  if (op_name == "gelu_f32") return "vecgelu_f32_0";
  if (op_name == "gelu_f16") return "vecgelu_f16_0";
  if (op_name == "gelu_bf16") return "vecgelu_bf16_0";
  if (op_name == "silu_f32") return "vecsilu_f32_0";
  if (op_name == "silu_f16") return "vecsilu_f16_0";
  if (op_name == "silu_bf16") return "vecsilu_bf16_0";
  if (op_name == "rsqrt_f32") return "vecrsqrt_f32_0";
  if (op_name == "vecadd_f16") return "vecadd_f16_0";
  if (op_name == "vecadd_bf16") return "vecadd_bf16_0";
  if (op_name == "vecdiv_f16") return "vecdiv_f16_0";
  if (op_name == "vecdiv_bf16") return "vecdiv_bf16_0";
  if (op_name == "vecmul_f16") return "vecmul_f16_0";
  if (op_name == "vecmul_bf16") return "vecmul_bf16_0";
  if (op_name == "vecsub_f16") return "vecsub_f16_0";
  if (op_name == "vecsub_bf16") return "vecsub_bf16_0";
  if (op_name == "vecneg_f16") return "vecneg_f16_0";
  if (op_name == "vecneg_bf16") return "vecneg_bf16_0";
  if (op_name == "convert_f32_f16") return "vec_f32_to_f16_0";
  if (op_name == "convert_f16_f32") return "vec_f16_to_f32_0";
  if (op_name == "convert_f32_bf16") return "vec_f32_to_bf16_0";
  if (op_name == "convert_bf16_f32") return "vec_bf16_to_f32_0";
  if (op_name == "layer_norm_f32") return "veclayernormf32_0";
  if (op_name == "layer_norm_f16") return "veclayernormf16_0";
  if (op_name == "softmax_f16") return "vecsoftmax_f16_0";
  if (op_name == "softmax_bf16") return "vecsoftmax_bf16_0";
  if (op_name == "addmm_mma_bf16") return "addmm_mma_bf16_0";
  if (op_name == "gemm_tf32") return "gemm_tf32_0";
  return op_name + "_0";
}

ResolvedKernelArtifacts resolveFlatArtifacts(const std::string& op_name) {
  namespace fs = std::filesystem;
  const fs::path install_root = installedKernelRoot() / op_name;
  const fs::path source_root = sourceKernelRoot(op_name.c_str());
  const auto artifact_stem = artifactStemForOp(op_name);

  for (const auto& dir : {install_root, source_root}) {
    const fs::path kernel = dir / "object.riscv";
    const fs::path metadata = dir / (artifact_stem + ".metadata");
    const fs::path data = dir / (artifact_stem + ".data");
    if (fs::exists(kernel) && fs::exists(metadata) && fs::exists(data)) {
      return {op_name, kernel.string(), metadata.string(), data.string()};
    }
  }

  TORCH_CHECK(
      false,
      "Ventus flat kernel '",
      op_name,
      "' artifacts not found. Checked: ",
      install_root.string(),
      ", ",
      source_root.string());
}

ResolvedKernelArtifacts resolveKernelArtifacts(const char* op_name) {
  TORCH_CHECK(op_name != nullptr && op_name[0] != '\0', "Ventus kernel op name must not be empty");
  return resolveFlatArtifacts(op_name);
}

} // namespace at::ventus::runtime
