kernel void
vecneg (__global const float *a,
	__global float *c)
{
  int gid = get_global_id(0);
  c[gid] = -a[gid];
}
