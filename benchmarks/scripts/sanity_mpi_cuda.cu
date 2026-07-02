/*
 * sanity_mpi_cuda.cu - Verify MPI + CUDA + cuBLAS link and run together on this cluster.
 *
 * Build:
 *   nvcc -ccbin mpicxx -O2 sanity_mpi_cuda.cu -lcublas -o sanity_mpi_cuda
 * Run:
 *   srun -N3 -n3 --gres=gpu:1 ./sanity_mpi_cuda
 */

#include <mpi.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <unistd.h>

#define CUDA_OK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "[rank %d] CUDA error: %s\n", rank, cudaGetErrorString(e)); \
    MPI_Abort(MPI_COMM_WORLD, 1); } } while(0)

#define CUBLAS_OK(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "[rank %d] cuBLAS error %d\n", rank, (int)s); \
    MPI_Abort(MPI_COMM_WORLD, 1); } } while(0)

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    char hostname[256];
    gethostname(hostname, sizeof(hostname));

    int dev_count = 0;
    CUDA_OK(cudaGetDeviceCount(&dev_count));
    int dev_id = 0;
    CUDA_OK(cudaSetDevice(dev_id));
    cudaDeviceProp prop;
    CUDA_OK(cudaGetDeviceProperties(&prop, dev_id));

    printf("[rank %d/%d on %s] CUDA devices=%d, using \"%s\" (cc %d.%d, %.1f GB)\n",
           rank, size, hostname, dev_count, prop.name,
           prop.major, prop.minor, prop.totalGlobalMem / (1024.0*1024.0*1024.0));
    fflush(stdout);

    const int N = 1024;
    float *d_x, *d_y;
    CUDA_OK(cudaMalloc(&d_x, N*sizeof(float)));
    CUDA_OK(cudaMalloc(&d_y, N*sizeof(float)));

    float *h = (float*)malloc(N*sizeof(float));
    for (int i = 0; i < N; ++i) h[i] = 1.0f + rank;
    CUDA_OK(cudaMemcpy(d_x, h, N*sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_y, h, N*sizeof(float), cudaMemcpyHostToDevice));

    cublasHandle_t handle;
    CUBLAS_OK(cublasCreate(&handle));
    float alpha = 2.0f;
    CUBLAS_OK(cublasSaxpy(handle, N, &alpha, d_x, 1, d_y, 1));

    float local_sum = 0.0f;
    CUBLAS_OK(cublasSasum(handle, N, d_y, 1, &local_sum));
    CUDA_OK(cudaDeviceSynchronize());

    float global_sum = 0.0f;
    MPI_Reduce(&local_sum, &global_sum, 1, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        float expected = 0.0f;
        for (int r = 0; r < size; ++r) expected += 3.0f * (1.0f + r) * N;
        printf("\n[rank 0] global_sum=%.1f, expected=%.1f, %s\n",
               global_sum, expected,
               (fabsf(global_sum - expected) < 1.0f) ? "PASS" : "FAIL");
    }

    CUBLAS_OK(cublasDestroy(handle));
    cudaFree(d_x); cudaFree(d_y); free(h);
    MPI_Finalize();
    return 0;
}
