# GPU-Accelerated HPC Cluster (ClusterCtrl)

A proof-of-concept **multi-node GPU HPC cluster** built from bare-metal Linux
workstations, with a web dashboard, distributed benchmarks, an AI agent and a
RAG chatbot. Final-year capstone project (Monash University, FIT3162) — team of 4.

> **My role (Phang Xue Hang):** cluster build & infrastructure, distributed
> benchmarking and validation (GEMM / N-body / ResNet-18 DDP), and the cluster-state
> evidence in `evidence/`. This repo is published as a portfolio artefact.

## Key results
- **3× NVIDIA RTX A5000** cluster: SLURM + GRES GPU-aware scheduling, MUNGE auth,
  Docker-containerized control plane, **BeeGFS** parallel storage (RAID0 striping).
- GEMM (3 GPUs): **275.76 TFLOPS FP16 / 54.57 TFLOPS FP32**.
- N-body: **2.52× speedup at 84% parallel efficiency**, matching an extended Amdahl
  model (2.52× measured vs 2.58× predicted).
- ResNet-18 DDP profiling identified the **1 Gbps interconnect** (not GPU compute) as
  the binding constraint on distributed training.

## Tech stack
Python (FastAPI) · React/TypeScript · CUDA / OpenMPI (CUDA-aware) · SLURM · BeeGFS ·
Docker · Nginx · ChromaDB + Ollama (RAG chatbot).

## Layout
```
cluster_ui/   ClusterCtrl web app — FastAPI backend, RAG chatbot, nginx, config
benchmarks/   GEMM & N-body (MPI+CUDA) sources, analysis, results (RESULTS.md, SUMMARY.md)
evidence/     Captured cluster-state command output (SLURM, GPU, BeeGFS, network)
```

## Notes
- Secrets are **not** included. Copy `cluster_ui/backend/.env.example` to `.env` and
  supply your own keys. MUNGE/SSH keys, model weights and container images are excluded.
- The frontend `src/` and full deployment are part of the wider team repository; this
  is a curated subset for portfolio purposes.
