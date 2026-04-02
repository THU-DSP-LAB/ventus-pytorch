# Design: Decouple Elementwise Kernels from NUM_WARP / Backend Profile

**Date:** 2026-04-02

## Background

The Ventus PyTorch backend currently organizes pre-compiled kernels under:

```
torch/share/ventus/kernels/{op}/{backend}/{profile}/object.riscv
```

where `{backend}` is `spike`/`rtlsim`/`cyclesim` and `{profile}` is e.g. `8w32t` (8 warps × 32 threads per workgroup).

This causes two problems:

1. **RTL sim PMEM errors**: The `8w32t` profile requires each workgroup to allocate `wf_size × wg_size × pdsSize` bytes of private memory. When RTL sim's hardware caps differ from the compiled profile, PMEM pages go unallocated → reads return all-zero → numeric errors.

2. **Unnecessary redundancy**: For pure elementwise ops, `wg_size` (warps per workgroup) has no algorithmic meaning. Since Ventus SM can run multiple workgroups concurrently, `1w32t × N workgroups` is equivalent in throughput to `8w32t × N/8 workgroups`. Storing identical binaries under `spike/`, `rtlsim/`, `cyclesim/` subdirectories is also redundant — the kernel binary and metadata are identical across backends for these ops.

## Design

### Approach

Recompile all pure elementwise kernels with fixed `wg_size=1, wf_size=32`. Store artifacts in a flat per-op directory (no backend or profile subdirectory). Add a dedicated resolution path in the runtime that bypasses backend/profile lookup for these ops.

### Directory Structure

**Before (elementwise ops):**
```
torch/share/ventus/kernels/{op}/spike/2w32t/object.riscv
torch/share/ventus/kernels/{op}/spike/8w32t/object.riscv
torch/share/ventus/kernels/{op}/rtlsim/2w32t/object.riscv
torch/share/ventus/kernels/{op}/rtlsim/8w32t/object.riscv
torch/share/ventus/kernels/{op}/cyclesim/4w16t/object.riscv
torch/share/ventus/kernels/{op}/cyclesim/4w32t/object.riscv
```

**After (elementwise ops):**
```
torch/share/ventus/kernels/{op}/object.riscv
torch/share/ventus/kernels/{op}/{op}_0.metadata   (wf_size=32, wg_size=1)
torch/share/ventus/kernels/{op}/{op}_0.data
```

Non-elementwise ops (`sum`, `mean`, `cumsum`, `softmax_f32`, `layer_norm_f32`, `addmm`, `gemm_tf32`, `index_select_f32`, `argmax_f32`) retain the existing `{backend}/{profile}/` structure unchanged.

### Affected Elementwise Ops

Pure per-element ops (one thread processes one element, no cross-warp cooperation):

`vecadd`, `mul`, `sub`, `div`, `relu`, `neg`, `tanh`,
`gelu_f32`, `gelu_f16`, `gelu_bf16`,
`silu_f32`, `silu_f16`, `silu_bf16`,
`convert_f32_f16`, `convert_f16_f32`, `convert_f32_bf16`, `convert_bf16_f32`,
`bitwise_and_bool`, `bitwise_or_bool`, `bitwise_not_bool`, `bitwise_and_i64_bool`,
`eq_scalar_i64`, `ne_scalar_i64`, `lt_scalar_i64`, `ne_tensor_i64`,
`add_i64`, `sub_i64`, `mul_i64`, `rsub_scalar_i64`,
`masked_fill_i64_bool`, `where_f32`, `tril_f32`,
`rsqrt_f32`, `pow_scalar_f32`, `isneginf_f32`,
`arange_f32`, `arange_i64`, `isin_i64`, `addcmul_f32`,
`vecadd_f16`, `vecadd_bf16`, `vecmul_f16`, `vecmul_bf16`,
`vecsub_f16`, `vecsub_bf16`, `vecneg_f16`, `vecneg_bf16`

### Runtime Changes

**New resolution function** in `ventus_artifacts.cpp`:

```cpp
ResolvedKernelArtifacts resolveElementwiseArtifacts(const std::string& op_name);
```

Looks up `{install_root}/{op}/object.riscv` directly, no backend/profile path traversal.

**Dispatch** in all elementwise launch sites: replace `effectiveVecAddConfig(artifact)` with fixed `wf_size=32, wg_size=1`. Remove `validateAddProfileConsistency()` calls for elementwise paths.

**Op routing**: `resolveKernelArtifacts()` dispatches elementwise ops to the new path. A static set of op names identifies elementwise ops.

### Kernel Build Changes

Build scripts for elementwise ops compile with fixed `NUM_WARP=1 NUM_THREAD=32`. The metadata generator outputs `wg_size=1, wf_size=32`. Old `spike/`, `rtlsim/`, `cyclesim/` subdirectories under elementwise ops are deleted.

### Non-Goals

- Reductions (`sum`, `mean`, `cumsum`), `softmax`, `layer_norm`, GEMM ops are out of scope.
- No changes to the `cyclesim`/`spike`/`rtlsim` dispatch logic for non-elementwise ops.
- No changes to `validateAddProfileConsistency` for non-elementwise paths.
