/*
 * nbody_bench.cu - MPI+CUDA N-Body benchmark
 * Algorithm: tile-based all-pairs (Nyland/Harris/Prins, GPU Gems 3 Ch. 31)
 *
 * Build: nvcc -ccbin mpicxx -O3 -arch=sm_86 nbody_bench.cu -o nbody_bench
 */
#include <mpi.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
#include <string>
#include <unistd.h>

#define CUDA_OK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "[rank %d] CUDA error %s:%d: %s\n", g_rank, __FILE__, __LINE__, cudaGetErrorString(e)); \
    MPI_Abort(MPI_COMM_WORLD, 1); } } while(0)

static int g_rank = 0, g_size = 1;

#define BLOCK_SIZE 128
#define SOFTENING 1e-9f

__global__ void nbody_force_kernel(
    const float4* __restrict__ all_pos, float4* __restrict__ my_vel, float4* __restrict__ my_pos,
    int N_total, int N_local, int my_offset, float dt)
{
    __shared__ float4 shTile[BLOCK_SIZE];
    int local_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_idx >= N_local) return;
    int global_idx = my_offset + local_idx;
    float4 myPos = all_pos[global_idx];
    float ax = 0.0f, ay = 0.0f, az = 0.0f;
    for (int tile = 0; tile < (N_total + BLOCK_SIZE - 1) / BLOCK_SIZE; ++tile) {
        int load_idx = tile * BLOCK_SIZE + threadIdx.x;
        shTile[threadIdx.x] = (load_idx < N_total) ? all_pos[load_idx] : make_float4(0,0,0,0);
        __syncthreads();
        #pragma unroll 8
        for (int j = 0; j < BLOCK_SIZE; ++j) {
            float4 op = shTile[j];
            float dx = op.x - myPos.x, dy = op.y - myPos.y, dz = op.z - myPos.z;
            float d2 = dx*dx + dy*dy + dz*dz + SOFTENING;
            float invD = rsqrtf(d2);
            float s = op.w * invD * invD * invD;
            ax += dx*s; ay += dy*s; az += dz*s;
        }
        __syncthreads();
    }
    float4 v = my_vel[local_idx];
    v.x += ax*dt; v.y += ay*dt; v.z += az*dt;
    my_vel[local_idx] = v;
    float4 p = myPos;
    p.x += v.x*dt; p.y += v.y*dt; p.z += v.z*dt;
    my_pos[local_idx] = p;
}

struct Config {
    std::string mode = "single";
    std::vector<int> sizes = {16384, 65536, 262144, 1048576};
    int timesteps = 100;
    int reps = 5;
    int warmup = 2;
    float dt = 0.01f;
    std::string out_path = "nbody_results.csv";
};

static std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> v; std::string c;
    for (char ch : s) { if (ch == sep) { if (!c.empty()) v.push_back(c); c.clear(); } else c += ch; }
    if (!c.empty()) v.push_back(c);
    return v;
}

static Config parse_args(int argc, char** argv) {
    Config c;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nxt = [&]() -> std::string { if (i+1>=argc){fprintf(stderr,"missing val for %s\n",a.c_str());exit(2);} return std::string(argv[++i]); };
        if      (a == "--mode") c.mode = nxt();
        else if (a == "--sizes") { c.sizes.clear(); for (auto& s : split(nxt(), ',')) c.sizes.push_back(std::atoi(s.c_str())); }
        else if (a == "--timesteps") c.timesteps = std::atoi(nxt().c_str());
        else if (a == "--reps") c.reps = std::atoi(nxt().c_str());
        else if (a == "--warmup") c.warmup = std::atoi(nxt().c_str());
        else if (a == "--dt") c.dt = (float)std::atof(nxt().c_str());
        else if (a == "--out") c.out_path = nxt();
        else if (a == "--help") { printf("Usage: nbody_bench [--mode single|distributed] [--sizes ...] [--timesteps T] [--reps R] [--warmup W] [--dt 0.01] [--out file]\n"); exit(0); }
        else { fprintf(stderr, "unknown: %s\n", a.c_str()); exit(2); }
    }
    return c;
}

static void init_particles(std::vector<float4>& pos, std::vector<float4>& vel, int N, unsigned seed) {
    srand(seed);
    for (int i = 0; i < N; ++i) {
        float x = (rand()/(float)RAND_MAX - 0.5f) * 2.0f;
        float y = (rand()/(float)RAND_MAX - 0.5f) * 2.0f;
        float z = (rand()/(float)RAND_MAX - 0.5f) * 2.0f;
        pos[i] = make_float4(x, y, z, 1.0f);
        vel[i] = make_float4(0, 0, 0, 0);
    }
}

static void bench_one(const Config& cfg, int N_total, FILE* csv) {
    int N_local, my_offset;
    if (cfg.mode == "distributed") {
        if (N_total % g_size != 0) { if (g_rank == 0) fprintf(stderr, "WARN: N=%d not divisible by ranks=%d\n", N_total, g_size); return; }
        N_local = N_total / g_size;
        my_offset = g_rank * N_local;
    } else {
        N_local = N_total;
        my_offset = 0;
    }
    char hostname[256]; gethostname(hostname, sizeof(hostname));

    float4 *d_all_pos, *d_my_vel, *d_my_pos;
    CUDA_OK(cudaMalloc(&d_all_pos, N_total * sizeof(float4)));
    CUDA_OK(cudaMalloc(&d_my_vel,  N_local * sizeof(float4)));
    CUDA_OK(cudaMalloc(&d_my_pos,  N_local * sizeof(float4)));

    std::vector<float4> h_all_pos(N_total), h_my_vel(N_local);
    if (g_rank == 0) {
        std::vector<float4> h_vel_full(N_total);
        init_particles(h_all_pos, h_vel_full, N_total, 42);
        std::memcpy(h_my_vel.data(), h_vel_full.data() + my_offset, N_local * sizeof(float4));
    }
    if (cfg.mode == "distributed") {
        MPI_Bcast(h_all_pos.data(), N_total * sizeof(float4), MPI_BYTE, 0, MPI_COMM_WORLD);
        if (g_rank != 0) for (auto& v : h_my_vel) v = make_float4(0,0,0,0);
    }
    CUDA_OK(cudaMemcpy(d_all_pos, h_all_pos.data(), N_total * sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_my_vel,  h_my_vel.data(),  N_local * sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_my_pos,  h_all_pos.data() + my_offset, N_local * sizeof(float4), cudaMemcpyHostToDevice));

    int blocks = (N_local + BLOCK_SIZE - 1) / BLOCK_SIZE;
    std::vector<float4> h_local_pos(N_local);

    auto run_one_rep = [&](double* out_compute_ms, double* out_comm_ms) {
        double comm_total = 0.0, compute_total = 0.0;
        for (int step = 0; step < cfg.timesteps; ++step) {
            if (cfg.mode == "distributed") {
                CUDA_OK(cudaMemcpy(h_local_pos.data(), d_my_pos, N_local * sizeof(float4), cudaMemcpyDeviceToHost));
                double c0 = MPI_Wtime();
                MPI_Allgather(h_local_pos.data(), N_local * sizeof(float4), MPI_BYTE,
                              h_all_pos.data(),    N_local * sizeof(float4), MPI_BYTE, MPI_COMM_WORLD);
                double c1 = MPI_Wtime();
                comm_total += (c1 - c0) * 1000.0;
                CUDA_OK(cudaMemcpy(d_all_pos, h_all_pos.data(), N_total * sizeof(float4), cudaMemcpyHostToDevice));
            }
            cudaEvent_t s, e;
            cudaEventCreate(&s); cudaEventCreate(&e);
            cudaEventRecord(s);
            nbody_force_kernel<<<blocks, BLOCK_SIZE>>>(d_all_pos, d_my_vel, d_my_pos, N_total, N_local, my_offset, cfg.dt);
            cudaEventRecord(e);
            cudaEventSynchronize(e);
            float kms = 0; cudaEventElapsedTime(&kms, s, e);
            compute_total += kms;
            cudaEventDestroy(s); cudaEventDestroy(e);
            if (cfg.mode == "single") {
                CUDA_OK(cudaMemcpy(d_all_pos, d_my_pos, N_local * sizeof(float4), cudaMemcpyDeviceToDevice));
            }
        }
        *out_compute_ms = compute_total;
        *out_comm_ms = comm_total;
    };

    for (int w = 0; w < cfg.warmup; ++w) { double a=0,b=0; run_one_rep(&a, &b); }

    for (int r = 0; r < cfg.reps; ++r) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        double cm = 0, mm = 0;
        run_one_rep(&cm, &mm);
        cudaDeviceSynchronize();
        double t1 = MPI_Wtime();
        double total_ms = (t1 - t0) * 1000.0;
        double interactions = (double)N_total * (double)N_total * (double)cfg.timesteps;
        double ips = interactions / (total_ms / 1000.0);
        double comm_frac = (total_ms > 0) ? (mm / total_ms) : 0.0;

        time_t now = time(NULL);
        char ts[32]; strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%S", gmtime(&now));
        fprintf(csv, "%s,%s,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3e,%.4f,%s\n",
                ts, cfg.mode.c_str(), N_total, N_local, g_rank, g_size, cfg.timesteps, r,
                cm, mm, total_ms, ips, comm_frac, hostname);
        fflush(csv);

        if (g_rank == 0) {
            printf("[%s N=%d ts=%d] rep=%d compute=%.1fms comm=%.1fms total=%.1fms interactions/s=%.2e comm_frac=%.1f%%\n",
                   cfg.mode.c_str(), N_total, cfg.timesteps, r, cm, mm, total_ms, ips, comm_frac*100.0);
            fflush(stdout);
        }
    }
    cudaFree(d_all_pos); cudaFree(d_my_vel); cudaFree(d_my_pos);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &g_size);
    Config cfg = parse_args(argc, argv);
    CUDA_OK(cudaSetDevice(0));
    cudaDeviceProp prop; CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    char hostname[256]; gethostname(hostname, sizeof(hostname));
    if (g_rank == 0) {
        printf("====================================================\n");
        printf(" nbody_bench  mode=%s  ranks=%d  reps=%d  warmup=%d  timesteps=%d\n",
               cfg.mode.c_str(), g_size, cfg.reps, cfg.warmup, cfg.timesteps);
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
    fprintf(csv, "timestamp,mode,N_total,N_local,rank,ranks,timesteps,run_id,compute_ms,comm_ms,total_ms,interactions_per_sec,comm_frac,host\n");
    for (int N : cfg.sizes) {
        if (g_rank == 0) { printf("\n--- N=%d ---\n", N); fflush(stdout); }
        bench_one(cfg, N, csv);
    }
    fclose(csv);
    MPI_Barrier(MPI_COMM_WORLD);
    if (g_rank == 0) printf("\n[rank 0] Done. Per-rank CSVs: %s.rank{0..%d}\n", cfg.out_path.c_str(), g_size - 1);
    MPI_Finalize();
    return 0;
}
