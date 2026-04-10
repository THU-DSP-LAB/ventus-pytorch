static inline uint compute_offset_u32(
    uint linear_index,
    uint ndim,
    uint base_offset,
    uint size0, uint size1, uint size2, uint size3,
    uint size4, uint size5, uint size6, uint size7,
    uint stride0, uint stride1, uint stride2, uint stride3,
    uint stride4, uint stride5, uint stride6, uint stride7) {
  uint sizes[8] = {size0, size1, size2, size3, size4, size5, size6, size7};
  uint strides[8] = {stride0, stride1, stride2, stride3, stride4, stride5, stride6, stride7};
  uint offset = base_offset;
  uint remaining = linear_index;
  for (int dim = (int)ndim - 1; dim >= 0; --dim) {
    uint coord = remaining % sizes[dim];
    remaining /= sizes[dim];
    offset += coord * strides[dim];
  }
  return offset;
}

kernel void
strided_copy_bf16(__global const ushort* src,
                  __global ushort* dst,
                  uint numel,
                  uint ndim,
                  uint src_offset,
                  uint dst_offset,
                  uint size0, uint size1, uint size2, uint size3,
                  uint size4, uint size5, uint size6, uint size7,
                  uint src_stride0, uint src_stride1, uint src_stride2, uint src_stride3,
                  uint src_stride4, uint src_stride5, uint src_stride6, uint src_stride7,
                  uint dst_stride0, uint dst_stride1, uint dst_stride2, uint dst_stride3,
                  uint dst_stride4, uint dst_stride5, uint dst_stride6, uint dst_stride7) {
  uint gid = get_global_id(0);
  if (gid >= numel) {
    return;
  }
  uint src_index = compute_offset_u32(
      gid, ndim, src_offset,
      size0, size1, size2, size3, size4, size5, size6, size7,
      src_stride0, src_stride1, src_stride2, src_stride3,
      src_stride4, src_stride5, src_stride6, src_stride7);
  uint dst_index = compute_offset_u32(
      gid, ndim, dst_offset,
      size0, size1, size2, size3, size4, size5, size6, size7,
      dst_stride0, dst_stride1, dst_stride2, dst_stride3,
      dst_stride4, dst_stride5, dst_stride6, dst_stride7);
  dst[dst_index] = src[src_index];
}
