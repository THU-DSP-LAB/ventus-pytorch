__kernel void addmm(
    __global const float* self,
    __global const float* mat1,
    __global const float* mat2,
    __global float* out,
    const int M,
    const int K,
    const int N,
    const float beta,
    const float alpha) {
    int gid = get_global_id(0);
    int total = M * N;
    if (gid >= total) {
        return;
    }

    int row = gid / N;
    int col = gid % N;

    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc += mat1[row * K + k] * mat2[k * N + col];
    }

    out[gid] = beta * self[col] + alpha * acc;
}
