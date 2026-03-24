# Ventus Kernel Assets

This directory separates three concerns:

- `src/`: kernel source files that are intended to be the long-term source of truth
- `builders/`: shell entrypoints that compile kernels and stage installable artifacts
- `generators/`: metadata/data generators used by the builders
- `<op>/<backend>/<profile>/`: staged bootstrap artifacts and profile-specific seeds

The intended steady-state flow is:

1. read `VENTUS_BACKEND`, `NUM_WARP`, and `NUM_THREAD`
2. derive a profile name such as `2w32t`
3. run `builders/build-<op>-artifact.sh`
4. compile `src/<op>.cl` into `object.riscv`
5. generate op-specific metadata/data files through `generators/generate-<op>-artifact.py`
6. install artifacts under `torch/share/ventus/kernels/<op>/<backend>/<profile>/`

Checked-in artifacts under `<op>/<backend>/<profile>/` are bootstrap inputs only. The metadata/data generators are now the source of truth for launch descriptors, while object files may still be bootstrapped from checked-in seeds until the full LLVM pipeline is used everywhere.

Runtime is expected to resolve installed artifacts first. Source-tree artifact lookup is now a development-only fallback controlled by `VENTUS_SOURCE_KERNEL_FALLBACK=1`.

Current ops wired into this layout:

- `vecadd` → `aten::add.Tensor`
- `mul` → `aten::mul.Tensor`
- `sub` → `aten::sub.Tensor`
- `div` → `aten::div.Tensor`
- `relu` → `aten::relu`
- `neg` → `aten::neg`
- `sum` → `aten::sum`, `aten::sum.dim_IntList`
- `mean` → `aten::mean`, `aten::mean.dim`
- `cumsum` → `aten::cumsum`, `aten::cumsum.out`
- `eq_scalar` → `aten::eq.Scalar`, `aten::eq.Scalar_out`
- `ne_scalar` → `aten::ne.Scalar`, `aten::ne.Scalar_out`
- `bitwise_not_bool` → `aten::bitwise_not`, `aten::bitwise_not.out` for bool tensors
- `lt_scalar` → `aten::lt.Scalar`
- `rsub_scalar` → `aten::rsub.Scalar`
- `ne_tensor` → `aten::ne.Tensor`
- `bitwise_or_bool` → `aten::bitwise_or.Tensor`
- `bitwise_and_bool` → `aten::bitwise_and.Tensor` for bool tensors
- `bitwise_and_i64_bool` → `aten::bitwise_and.Tensor` for int64 × bool
- `masked_fill_i64_bool` → `aten::masked_fill.Scalar` for int64 tensors
- `addmm` → `aten::addmm.out`
- `addmm_mma` → FP16 MMA-backed `aten::addmm.out`
- `any_bool` → `aten::any`
- `max_i64` → `aten::max`
- `argmax_f32` → `aten::argmax`
- `isin_i64` → `aten::isin.Tensor_Tensor`
