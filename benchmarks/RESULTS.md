# Benchmark Results — MCS04 GPU-Accelerated HPC Cluster

**Project:** FIT3162 GPU-Accelerated HPC Cluster with Web Dashboard
**Team:** MCS04
**Document version:** 1.1 (verified against `analyze.py` output)
**Companion to:** `PLAN.md` (methodology), `Benchmark_Research_Evidence_MCS04.docx`

---

## 1. Executive summary

We benchmarked the MCS04 cluster — 3 workstations with 1× NVIDIA RTX A5000 each, connected by 1 Gbps Ethernet — using two workloads:

- **GEMM** (cuBLAS matrix multiply with MPI block-row distribution), compute-bound dense linear algebra.
- **N-Body** (tile-based all-pairs gravitational simulation, MPI Allgather of positions per timestep), tightly-coupled iterative simulation.


**Headline numbers (mean of 5 timed reps):**

- Single-GPU GEMM peak: **21.07 TFLOPS FP32 (75.8% of A5000 peak)** at N=2048; **101.33 TFLOPS FP16 Tensor Cores (45.6% of TC peak)** at N=4096.
- Cluster-aggregate (3 GPUs): **54.57 TFLOPS FP32** and **275.76 TFLOPS FP16** at N=8190.
- N-Body single-GPU peak: **5.997e+11 interactions/sec** at N=65,536.
- N-Body 3-GPU aggregate (N=1,048,575): **1.453 trillion interactions/sec**.
- N-Body MPI communication: **>76% of wall time for N ≤ 65K**, dropping to **6.8% (M2) / 13.6% (M3) at N=1M**.

Dominant finding: **scaling crossover at ≈ 200K bodies** for N-Body. Below it, parallelism hurts; above it, it helps. This defines the cluster's minimum useful problem size for tightly-coupled workloads.

---

## 2. Hypothesis verification

| ID | Hypothesis | Outcome | Notes |
|----|------------|---------|-------|
| H1 | Single-GPU FP32 GEMM achieves 70–80% of A5000 peak for N≥4096 | Partially supported | 75.8% at N=2048; 64% at N≥4096. |
| H2 | Multi-node GEMM efficiency < 50% at small N due to network | Not applicable | Block-row has no per-step comm. Efficiency 79–113%. See §6.1. |
| H3 | Crossover where multi-node GEMM becomes faster than single | Not supported | M2/M3 outperform S1 across all sizes. |
| H4 | Single-GPU N-Body > 100 GFLOPS for N≥64K | Strongly supported | ~6e+11 interactions/sec at N=65K ≈ 12 TFLOPS effective. |
| H5 | N-Body comm > 50% of wall time at small N | Strongly supported | At N=16K with 3 ranks: 87.3%. At N=65K: 76.0%. |

H2/H3 tied to algorithm choice, not cluster defect — see §6.1.


---

## 3. Cluster under test

3 compute nodes: `master` (datascience-32), `worker1` (datascience-56), `worker2` (datascience-57). Each runs one Docker container with `network_mode: host`. One RTX A5000 per node (24 GB GDDR6). CUDA 12.4, driver 580.x. OpenMPI 4.1.6 with CUDA-aware extensions. 1 Gbps Ethernet between workstations. datascience-58 hosts orchestration/dashboard, not in compute path. Full topology: `PLAN.md` §2.

---

## 4. GEMM results

### 4.1 Methodology

- `gemm_bench.cu` — cuBLAS `cublasSgemm` (FP32), `cublasGemmEx` with `CUBLAS_GEMM_DEFAULT_TENSOR_OP` (FP16, FP32 accumulate).
- Modes: `single` (full matmul per rank); `distributed` (block-row, M_local × N stripe per rank, no per-step comm).
- Sizes (S1, M2): 1024, 2048, 4096, 8192, 16384. Sizes (M3): 1026, 2046, 4098, 8190, 16386.
- 2 warmup + 5 timed runs per cell. CUDA events for kernel timing, MPI_Wtime end-to-end.

### 4.2 Per-configuration aggregate throughput (TFLOPS, mean ± stddev)

**FP32:**

| N      | S1 (1 GPU)   | M2 (2 GPU)   | M3 (3 GPU)   |
|--------|--------------|--------------|--------------|
| 1024   | 14.51 ± 0.08 | 26.37 ± 1.17 | 27.22 ± 0.56 |
| 2048   | 21.07 ± 0.01 | 40.80 ± 0.36 | 43.99 ± 0.04 |
| 4096   | 20.46 ± 1.37 | 41.12 ± 0.93 | 53.83 ± 0.01 |
| 8192   | 17.84 ± 0.14 | 35.41 ± 1.15 | **54.57 ± 2.47** |
| 16384  | 17.81 ± 0.05 | 34.13 ± 0.30 | 48.00 ± 0.36 |

> **Aggregate FP32 peak: 54.57 TFLOPS at N=8190 across 3 GPUs.**


**FP16 (Tensor Cores):**

| N      | S1 (1 GPU)    | M2 (2 GPU)    | M3 (3 GPU)    |
|--------|---------------|---------------|---------------|
| 1024   | 65.74 ± 1.39  | 112.33 ± 3.91 | 79.45 ± 2.91  |
| 2048   | 83.80 ± 1.31  | 189.30 ± 4.03 | 198.61 ± 0.80 |
| 4096   | 101.33 ± 0.23 | 177.42 ± 1.34 | 239.74 ± 0.34 |
| 8192   | 90.13 ± 4.67  | 201.79 ± 3.10 | **275.76 ± 3.40** |
| 16384  | 89.33 ± 3.74  | 174.10 ± 3.38 | 237.04 ± 7.64 |

> **Aggregate FP16 peak: 275.76 TFLOPS at N=8190 across 3 GPUs.**

### 4.3 Scaling

**Speedup vs S1:**

| N (bucket) | M2 sp (FP32) | M3 sp (FP32) | M2 sp (FP16) | M3 sp (FP16) |
|-----------|--------------|--------------|--------------|--------------|
| 1024      | 1.82         | 1.88         | 1.71         | 1.21         |
| 2048      | 1.94         | 2.09         | 2.26         | 2.37         |
| 4096      | 2.01         | 2.63         | 1.75         | 2.37         |
| 8192      | 1.98         | **3.06**     | 2.24         | **3.06**     |
| 16384     | 1.92         | 2.70         | 1.95         | 2.65         |

**Efficiency (speedup / number of GPUs):**

| N (bucket) | M2 eff (FP32) | M3 eff (FP32) | M2 eff (FP16) | M3 eff (FP16) |
|-----------|----------------|----------------|----------------|----------------|
| 1024      | 91%            | 63%            | 85%            | 40%            |
| 2048      | 97%            | 70%            | **113%**       | 79%            |
| 4096      | **101%**       | 88%            | 88%            | 79%            |
| 8192      | 99%            | **102%**       | **112%**       | **102%**       |
| 16384     | 96%            | 90%            | 97%            | 88%            |

Super-linear cells (>100%) explained in §6.4.

### 4.4 Variance

Stddev < 5% of mean for nearly all cells. Outlier: S1 FP32 N=4096 has 6.7% stddev (thermal ramp). All reps retained.

### 4.5 Plots

![GEMM throughput](results/plots/gemm_tflops.png)

![GEMM speedup](results/plots/gemm_speedup.png)

---

## 5. N-Body results

### 5.1 Methodology

- `nbody_bench.cu` — tile-based all-pairs CUDA kernel following Nyland, Harris & Prins (GPU Gems 3, Ch. 31). Single-GPU baseline mirrors reference; multi-rank extension is ours.
- Per timestep: cudaMemcpy positions D→H, MPI_Allgather, cudaMemcpy H→D, force kernel, integrate.
- Sizes (S1, M2): 16384, 65536, 262144, 1048576. Sizes (M3): 16386, 65538, 262143, 1048575.
- 100 timesteps per rep. 2 warmup + 5 timed.
- Metric: interactions/sec = N² × timesteps / wall-time.

Explicit device↔host staging used (not CUDA-aware MPI) to get clean comm/compute timing separation.

### 5.2 Per-configuration throughput (interactions/sec)

| N         | S1                    | M2                    | M3                    |
|-----------|-----------------------|-----------------------|-----------------------|
| 16,384    | 5.338e+11 ± 4.65e+9   | 1.206e+11 ± 1.94e+10  | 7.307e+10 ± 9.37e+8   |
| 65,536    | 5.997e+11 ± 2.29e+9   | 4.910e+11 ± 2.55e+8   | 3.378e+11 ± 1.04e+9   |
| 262,144   | 5.905e+11 ± 7.55e+9   | 8.836e+11 ± 6.10e+9   | 1.000e+12 ± 1.22e+9   |
| 1,048,576 | 5.765e+11 ± 0.00      | 1.018e+12 ± 8.94e+8   | **1.453e+12 ± 1.10e+9** |

> **Aggregate N-Body peak: 1.453 trillion interactions/sec at N=1,048,575 across 3 GPUs.**

### 5.3 Communication breakdown

| N         | M2 comm % | M2 comm (ms) | M3 comm % | M3 comm (ms) |
|-----------|-----------|--------------|-----------|--------------|
| 16,384    | **80.0%** | 184          | **87.3%** | 321          |
| 65,536    | 55.7%     | 487          | 76.0%     | 966          |
| 262,144   | 23.8%     | 1,847        | 42.1%     | 2,891        |
| 1,048,576 | 6.8%      | 7,358        | 13.6%     | 10,279       |

H5 supported with substantial margin. M3 always shows higher comm% than M2 at same N (more all-gather payload, less per-rank compute). N=1M is solidly compute-bound (only 14% comm at 3 ranks).

### 5.4 Scaling

| N (bucket) | M2 speedup | M3 speedup | M2 efficiency | M3 efficiency |
|------------|------------|------------|---------------|---------------|
| 16,384     | 0.23       | 0.14       | 11%           | 5%            |
| 65,536     | 0.82       | 0.56       | 41%           | 19%           |
| 262,144    | 1.50       | 1.69       | 75%           | 56%           |
| 1,048,576  | 1.77       | 2.52       | 88%           | 84%           |

**Strong-scaling crossover between N=65K and N=262K.** At N=1M, M3 hits 2.52× speedup at 84% efficiency.

### 5.5 Plots

![N-Body throughput](results/plots/nbody_ips.png)

![N-Body comm fraction](results/plots/nbody_comm.png)

![N-Body speedup](results/plots/nbody_speedup.png)

---

## 6. Discussion

### 6.1 Why H2/H3 "failed"

Block-row distribution communicates only at initialisation (B broadcast once), no per-step exchange. This is closer to embarrassingly parallel than to true distributed linear algebra. True distributed GEMM (Cannon's, SUMMA) requires a 2D process grid mapping to a square or near-square rank count; 3 is not square. We chose block-row as realistic for our topology and deferred the network-bound characterisation to N-Body. GEMM is the peak-throughput benchmark; N-Body is the network-stress benchmark.

### 6.2 The N-Body crossover

Strong-scaling crossover between N=65K and N=262K is the consequence of Amdahl's law applied to fixed network bandwidth and an O(N²) compute kernel. The crossover position tells future users what problem sizes are worth parallelising.

### 6.3 What the 1 Gbps network costs

At N=1M, M3 hits 1.453 trillion interactions/sec — 2.52× speedup at 84% efficiency. The 16% inefficiency is essentially all network: 10.3 s comm out of 75.7 s total per rep. A 10 Gbps interconnect would push efficiency above 98%. For N ≤ 65K, no network upgrade helps — those workloads belong on a single GPU.

### 6.4 Super-linear scaling

GEMM efficiency exceeds 100% in four cells: M2 FP32 N=4096 (101%), M2 FP16 N=2048 (113%), M2 FP16 N=8192 (112%), M3 N=8192 both precisions (102%). Cache effects — per-rank A/B/C matrices fit better in the GPU memory hierarchy when split. Documented in HPC literature.

### 6.5 Limitations

- GPU clocks not locked (some thermal variance).
- Shared production network (occasional contention spikes).
- No 4th GPU node (prevents SUMMA / proper Amdahl curve fitting).
- Driver mismatch on worker2 (580.126.09 vs 580.95.05) — same major, no impact.
- Block-row GEMM not fully representative — see §6.1.
- 5 reps per cell (enough for means, limited tail-effect power).

### 6.6 Reproducibility

Source: `scripts/`. Raw CSVs: `results/raw/`. Env captures: `results/env/`. Tables/plots auto-generated by `scripts/analyze.py`. Full reproduction: `PLAN.md` §10.

---

## 7. Conclusion

The MCS04 cluster delivers per-GPU performance in line with published A5000 numbers, scaling to **275.76 TFLOPS aggregate FP16** and **1.453 trillion N-Body interactions/sec** at 3 GPUs. The 1 Gbps Ethernet defines a clear minimum useful problem size of ~200,000 bodies for tightly-coupled simulation. Methodology is reproducible, code is in-repo, limitations are honestly enumerated.

---

## Appendix A: Files

Project layout:

    benchmarks/
      PLAN.md
      RESULTS.md
      scripts/
        capture_env.sh
        gemm_bench.cu
        nbody_bench.cu
        sanity_mpi_cuda.cu
        analyze.py
      results/
        raw/      per-rank CSVs
        env/      environment JSONs
        tables/   aggregated stats
        plots/    visualisations
        SUMMARY.md

