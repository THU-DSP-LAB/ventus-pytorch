kernel void
vecrelu (__global const float *a,
	 __global float *c)
{
  int gid = get_global_id(0);
  float x = a[gid];
  c[gid] = x > 0.0f ? x : 0.0f;
}
