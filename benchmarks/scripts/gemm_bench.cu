/*
 * gemm_bench.cu - MPI+CUDA GEMM benchmark
 *
 * Modes:
 *   single      - Each rank does its own NxN matmul independently (per-GPU baseline)
 *   distributed - Block-row distribution: each rank computes M_local x N stripe of C,
 *                 no per-step communication during compute. Realistic for our 1 Gbps cluster.
 *
 * Precision:
 *   fp32 - cublasSgemm (no Tensor Cores)
 *   fp16 - cublasGemmEx with CUBLAS_GEMM_DEFAULT_TENSOR_OP, FP16 inputs, FP32 accumulate
 *
 * Build:
 *   nvcc -ccbin mpicxx -O3 -arch=sm_86 gemm_bench.cu -lcublas -o gemm_bench
 */

#include <mpi.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
#include <string>
#include <sstream>
#include <type_traits>
#include <unistd.h>

#define CUDA_OK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "[rank %d] CUDA error %s:%d: %s\n", g_rank, __FILE__, __LINE__, cudaGetErrorString(e)); \
    MPI_Abort(MPI_COMM_WORLD, 1); } } while(0)

#define CUBLAS_OK(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "[rank %d] cuBLAS error %s:%d: status=%d\n", g_rank, __FILE__, __LINE__, (int)s); \
    MPI_Abort(MPI_COMM_WORLD, 1); } } while(0)

static int g_rank = 0, g_size = 1;

struct Config {
    std::string mode = "single";
    std::vector<int> sizes = {1024, 2048, 4096, 8192};
    std::vector<std::string> precisions = {"fp32", "fp16"};
    int reps = 5;
    int warmup = 2;
    std::string out_path = "gemm_results.csv";
};

static std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> v;
    std::string cur;
    for (char c : s) {
        if (c == sep) { if (!cur.empty()) v.push_back(cur); cur.clear(); }
        else cur += c;
    }
    if (!cur.empty()) v.push_back(cur);
    return v;
}

static Config parse_args(int argc, char** argv) {
    Config c;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i+1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(2); }
            return std::string(argv[++i]);
        };
        if      (a == "--mode")       c.mode = next();
        else if (a == "--sizes")      { c.sizes.clear(); for (auto& s : split(next(), ',')) c.sizes.push_back(std::atoi(s.c_str())); }
        else if (a == "--precisions") { c.precisions = split(next(), ','); }
        else if (a == "--reps")       c.reps = std::atoi(next().c_str());
        else if (a == "--warmup")     c.warmup = std::atoi(next().c_str());
        else if (a == "--out")        c.out_path = next();
        else if (a == "--help" || a == "-h") {
            printf("Usage: gemm_bench [--mode single|distributed] [--sizes N1,N2,...] [--precisions fp32,fp16] [--reps R] [--warmup W] [--out file.csv]\n");
            exit(0);
        }
        else { fprintf(stderr, "unknown arg: %s\n", a.c_str()); exit(2); }
    }
    return c;
}

static float run_gemm_fp32(cublasHandle_t handle, int M, int N, int K,
                           float* dA, float* dB, float* dC,
                           cudaEvent_t start, cudaEvent_t stop) {
    const float alpha = 1.0f, beta = 0.0f;
    cudaEventRecord(start);
    CUBLAS_OK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                          N, M, K,
                          &alpha,
                          dB, N,
                          dA, K,
                          &beta,
                          dC, N));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    return ms;
}

static float run_gemm_fp16(cublasHandle_t handle, int M, int N, int K,
                           __half* dA, __half* dB, __half* dC,
                           cudaEvent_t start, cudaEvent_t stop) {
    const float alpha = 1.0f, beta = 0.0f;
    cudaEventRecord(start);
    CUBLAS_OK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                           N, M, K,
                           &alpha,
                           dB, CUDA_R_16F, N,
                           dA, CUDA_R_16F, K,
                           &beta,
                           dC, CUDA_R_16F, N,
                           CUBLAS_COMPUTE_32F,
                           CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    return ms;
}

template<typename T>
static void init_random(T* h, size_t n, unsigned seed) {
    srand(seed);
    for (size_t i = 0; i < n; ++i) {
        float v = (rand() / (float)RAND_MAX) * 2.0f - 1.0f;
        if constexpr (std::is_same<T, __half>::value) h[i] = __float2half(v);
        else                                          h[i] = (T)v;
    }
}

template<typename T, typename Runner>
static void run_size(const Config& cfg, int M_local, int N, const char* precision_str,
                     T* dA, T* dB, T* dC, Runner runner, FILE* csv,
                     cublasHandle_t handle, cudaEvent_t evt_start, cudaEvent_t evt_stop,
                     const char* hostname, double total_flops)
{
    // Warmup
    for (int w = 0; w < cfg.warmup; ++w) {
        (void)runner(handle, M_local, N, N, dA, dB, dC, evt_start, evt_stop);
    }
    // Timed reps
    for (int r = 0; r < cfg.reps; ++r) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        float kernel_ms = runner(handle, M_local, N, N, dA, dB, dC, evt_start, evt_stop);
        cudaDeviceSynchronize();
        double t1 = MPI_Wtime();
        double total_ms = (t1 - t0) * 1000.0;
        double gflops = total_flops / (kernel_ms * 1e6);

        time_t now = time(NULL);
        char ts[32]; strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%S", gmtime(&now));
        fprintf(csv, "%s,%s,%s,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%s\n",
                ts, cfg.mode.c_str(), precision_str,
                N, M_local, g_rank, g_size, r,
                kernel_ms, total_ms, gflops, hostname);
        fflush(csv);

        if (g_rank == 0) {
            printf("[%s N=%d %s] rep=%d kernel=%.3fms total=%.3fms GFLOPS=%.2f\n",
                   cfg.mode.c_str(), N, precision_str, r, kernel_ms, total_ms, gflops);
            fflush(stdout);
        }
    }
}

static void bench_one(const Config& cfg, int N, const std::string& precision, FILE* csv) {
    int M_local;
    if (cfg.mode == "distributed") {
        if (N % g_size != 0) {
            if (g_rank == 0) fprintf(stderr, "WARN: N=%d not divisible by ranks=%d, skipping\n", N, g_size);
            return;
        }
        M_local = N / g_size;
    } else {
        M_local = N;
    }

    char hostname[256]; gethostname(hostname, sizeof(hostname));

    cublasHandle_t handle;
    CUBLAS_OK(cublasCreate(&handle));
    cudaEvent_t evt_start, evt_stop;
    cudaEventCreate(&evt_start);
    cudaEventCreate(&evt_stop);

    size_t bytes_A = (size_t)M_local * N;
    size_t bytes_B = (size_t)N * N;
    size_t bytes_C = (size_t)M_local * N;
    double total_flops = 2.0 * (double)M_local * (double)N * (double)N;

    if (precision == "fp32") {
        float *dA, *dB, *dC;
        CUDA_OK(cudaMalloc(&dA, bytes_A * sizeof(float)));
        CUDA_OK(cudaMalloc(&dB, bytes_B * sizeof(float)));
        CUDA_OK(cudaMalloc(&dC, bytes_C * sizeof(float)));
        std::vector<float> hA(bytes_A), hB(bytes_B);
        init_random(hA.data(), bytes_A, 1000 + g_rank);
        init_random(hB.data(), bytes_B, 2000);
        CUDA_OK(cudaMemcpy(dA, hA.data(), bytes_A * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dB, hB.data(), bytes_B * sizeof(float), cudaMemcpyHostToDevice));
        run_size(cfg, M_local, N, "fp32", dA, dB, dC, run_gemm_fp32, csv,
                 handle, evt_start, evt_stop, hostname, total_flops);
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
    } else if (precision == "fp16") {
        __half *dA, *dB, *dC;
        CUDA_OK(cudaMalloc(&dA, bytes_A * sizeof(__half)));
        CUDA_OK(cudaMalloc(&dB, bytes_B * sizeof(__half)));
        CUDA_OK(cudaMalloc(&dC, bytes_C * sizeof(__half)));
        std::vector<__half> hA(bytes_A), hB(bytes_B);
        init_random(hA.data(), bytes_A, 1000 + g_rank);
        init_random(hB.data(), bytes_B, 2000);
        CUDA_OK(cudaMemcpy(dA, hA.data(), bytes_A * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dB, hB.data(), bytes_B * sizeof(__half), cudaMemcpyHostToDevice));
        run_size(cfg, M_local, N, "fp16", dA, dB, dC, run_gemm_fp16, csv,
                 handle, evt_start, evt_stop, hostname, total_flops);
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
    } else {
        if (g_rank == 0) fprintf(stderr, "ERROR: unknown precision '%s'\n", precision.c_str());
        MPI_Abort(MPI_COMM_WORLD, 3);
    }

    cudaEventDestroy(evt_start);
    cudaEventDestroy(evt_stop);
    cublasDestroy(handle);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &g_size);

    Config cfg = parse_args(argc, argv);

    int dev = 0;
    CUDA_OK(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CUDA_OK(cudaGetDeviceProperties(&prop, dev));

    char hostname[256]; gethostname(hostname, sizeof(hostname));
    if (g_rank == 0) {
        printf("====================================================\n");
        printf(" gemm_bench  mode=%s  ranks=%d  reps=%d  warmup=%d\n", cfg.mode.c_str(), g_size, cfg.reps, cfg.warmup);
        printf("====================================================\n");
        fflush(stdout);
    }
    printf("[rank %d/%d on %s] GPU=%s (cc %d.%d, %.1f GB)\n",
           g_rank, g_size, hostname, prop.name, prop.major, prop.minor,
           prop.totalGlobalMem / (1024.0*1024.0*1024.0));
    fflush(stdout);

    char csv_path[1024];
    snprintf(csv_path, sizeof(csv_path), "%s.rank%d", cfg.out_path.c_str(), g_rank);
    FILE* csv = fopen(csv_path, "w");
    if (!csv) { fprintf(stderr, "[rank %d] cannot open %s\n", g_rank, csv_path); MPI_Abort(MPI_COMM_WORLD, 4); }
    fprintf(csv, "timestamp,mode,precision,N,M_local,rank,ranks,run_id,kernel_ms,total_ms,gflops,host\n");

    for (const auto& p : cfg.precisions) {
        for (int N : cfg.sizes) {
            if (g_rank == 0) { printf("\n--- N=%d  precision=%s ---\n", N, p.c_str()); fflush(stdout); }
            bench_one(cfg, N, p, csv);
        }
    }

    fclose(csv);
    MPI_Barrier(MPI_COMM_WORLD);
    if (g_rank == 0) {
        printf("\n[rank 0] Done. Per-rank CSVs: %s.rank{0..%d}\n", cfg.out_path.c_str(), g_size - 1);
    }
    MPI_Finalize();
    return 0;
}
