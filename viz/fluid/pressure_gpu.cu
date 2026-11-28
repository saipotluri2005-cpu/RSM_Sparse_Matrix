// pressure_gpu.cu -- gpu_cg as a library for the fluid simulator.
//
// Includes gpu_cg.cu without its main() and wraps solve_on_gpu(): each call
// copies the step's CSR matrix and right-hand side to HBM over NVLink-C2C,
// runs Jacobi-preconditioned CG on the H200 (cuSPARSE SpMV, CUDA graph, scalars
// on the GPU, exactly as in the benchmarks), and copies the pressure back.
// The matrix changes every step (the water moves), so it is uploaded each call;
// at 300k unknowns that is ~25 MB, a few hundredths of a millisecond at ~400 GB/s.
//
// Generated with assistance of claude code
#define GPU_CG_NO_MAIN
#include "../../gpu_cg.cu"

struct GpuPressure
{
    GpuContext g;
    double *h_x = nullptr;   // pinned
    int cap = 0;
};

extern "C" void *gp_create()
{
    CK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
    GpuPressure *p = new GpuPressure;
    CK(cudaGetDevice(&p->g.dev));
    CK(cudaDeviceGetAttribute(&p->g.sms, cudaDevAttrMultiProcessorCount, p->g.dev));
    CK(cudaStreamCreateWithFlags(&p->g.st, cudaStreamNonBlocking));
    CKS(cusparseCreate(&p->g.sp));
    CKS(cusparseSetStream(p->g.sp, p->g.st));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, p->g.dev));
    std::printf("Pressure solver: gpu_cg on %s (%d SMs)\n", prop.name, p->g.sms);
    return p;
}

extern "C" int gp_solve(void *ctx, int n, long long nnz, const int *rp, const int *ci, const double *val,
                        const double *b, double *x, double tol, int max_iters, double *solve_ms)
{
    GpuPressure *p = static_cast<GpuPressure *>(ctx);
    if (n > p->cap)
    {
        if (p->h_x) CK(cudaFreeHost(p->h_x));
        p->cap = n + n / 4;
        CK(cudaMallocHost(&p->h_x, sizeof(double) * (size_t)p->cap));
    }
    DeviceMatrix D;
    D.mode = "hbm";
    D.n = n;
    D.nnz = nnz;
    D.owns_device = true;
    CK(cudaMalloc(&D.rp, sizeof(int) * (size_t)(n + 1)));
    CK(cudaMalloc(&D.ci, sizeof(int) * (size_t)nnz));
    CK(cudaMalloc(&D.val, sizeof(double) * (size_t)nnz));
    double *d_b;
    CK(cudaMalloc(&d_b, sizeof(double) * (size_t)n));
    CK(cudaMemcpyAsync(D.rp, rp, sizeof(int) * (size_t)(n + 1), cudaMemcpyHostToDevice, p->g.st));
    CK(cudaMemcpyAsync(D.ci, ci, sizeof(int) * (size_t)nnz, cudaMemcpyHostToDevice, p->g.st));
    CK(cudaMemcpyAsync(D.val, val, sizeof(double) * (size_t)nnz, cudaMemcpyHostToDevice, p->g.st));
    CK(cudaMemcpyAsync(d_b, b, sizeof(double) * (size_t)n, cudaMemcpyHostToDevice, p->g.st));
    SolveResult R = solve_on_gpu<true>(p->g, D, d_b, p->h_x, max_iters, tol);
    std::memcpy(x, p->h_x, sizeof(double) * (size_t)n);
    CK(cudaFree(d_b));
    free_matrix(D);
    if (solve_ms) *solve_ms = R.solve_ms;
    return R.iterations;
}

extern "C" void gp_destroy(void *ctx)
{
    GpuPressure *p = static_cast<GpuPressure *>(ctx);
    if (p->h_x) CK(cudaFreeHost(p->h_x));
    CKS(cusparseDestroy(p->g.sp));
    CK(cudaStreamDestroy(p->g.st));
    delete p;
}
