# ClusterCtrl — Shared Reference (All Users)

## What is ClusterCtrl

ClusterCtrl is a web dashboard for submitting and monitoring GPU jobs on an HPC cluster managed by Slurm. The cluster name is `fyp_cluster`. Users sign in with a Clerk-managed account and are assigned either a `user` or `admin` role based on their email.

---

## Cluster Configuration

| Property | Value |
|---|---|
| Cluster name | `fyp_cluster` |
| Scheduler | Slurm (with SlurmDB accounting enabled) |
| Partition | `debug` |
| Max job time | 1 hour |
| Max nodes per job | 2 |
| GPU nodes | 3 total (master + 2 workers) |
| GPUs per node | 1 |
| Memory per node | 120 GB |

All jobs run on the `debug` partition. The partition name is hidden from the submission form — it is always `debug` and cannot be changed.

---

## Job Statuses

Every job has one of four statuses:

| Status | Meaning |
|---|---|
| `pending` | Job is queued, waiting for a node to become available |
| `running` | Job is actively executing on a GPU node |
| `completed` | Job finished with exit code 0 |
| `failed` | Job ended abnormally — covers FAILED, TIMEOUT, CANCELLED, OUT_OF_MEMORY, NODE_FAIL, PREEMPTED, and BOOT_FAIL Slurm states |

The progress bar shown per job reflects the status, not actual computation progress: pending = 0%, running = 50%, completed = 100%, failed = 0%.

### Why a job shows `failed`

A job is marked `failed` if any of these Slurm states occur: `FAILED`, `TIMEOUT`, `CANCELLED`, `OUT_OF_MEMORY`, `NODE_FAIL`, `PREEMPTED`, `BOOT_FAIL`. The exit code shown in the job detail (e.g., `1:0`, `0:15`, `cancelled`) gives more context on what went wrong.

---

## Memory Metrics

Three memory fields appear in the job inspector and jobs table:

| Field | Source | Meaning |
|---|---|---|
| Requested memory | Submission form | Memory reserved for the job at submit time (ReqMem in Slurm) |
| Used memory | SlurmDB (sacct MaxRSS) | Peak resident set size actually consumed by the job |
| Memory efficiency | Calculated | Used memory ÷ requested memory × 100% |

**Why memory shows `—`:** MaxRSS is written to SlurmDB only after the job step records are finalized. For very short jobs or immediately after a job ends, used memory may show `—` for a few seconds to minutes. Refresh again later and it will populate.

**Why efficiency matters:** If efficiency is very low (e.g., 5%), you requested far more memory than needed. If it is above 100%, Slurm may have killed the job for exceeding its allocation (OOM).

---

## Job Logs and Output Files

Every job produces two log files written to the shared filesystem:

| File | Contents |
|---|---|
| `/shared/slurm-<job_id>.out` | Standard output (stdout) |
| `/shared/slurm-<job_id>.err` | Standard error (stderr) |

The job working directory is `/shared/jobs/<job_id>/`. This directory contains:
- `command.txt` — the exact command that was submitted
- `stdout.log` — symlink to the stdout file
- `stderr.log` — symlink to the stderr file
- `metadata.env` — job metadata written by the wrapper script on completion
- Any output files your job wrote to the working directory (these appear as **artifacts**)

To view logs, click the **Logs** button next to a job in the Jobs table. The inspector modal shows stdout, stderr, and any detected artifacts.

---

## Artifacts

Artifacts are any files your job writes into `/shared/jobs/<job_id>/` up to a depth of 2 subdirectories. They appear in the job inspector after the job finishes. Click an artifact to preview up to the first 200 KB of its content directly in the browser. Large binary files (model checkpoints, etc.) will need to be accessed on the cluster directly.

---

## Job Cancellation

Running and pending jobs can be cancelled. When cancelled:
- Slurm sends a `scancel` to terminate the job immediately
- The job status changes to `failed` with exit code `cancelled`
- Log files up to the point of cancellation are preserved

A cancelled job cannot be resumed. Submit a new job if you need to re-run.

---

## Slurm Commands Behind the Dashboard

The dashboard calls these Slurm commands internally:

| Command | Used for |
|---|---|
| `sbatch` | Submit a new job |
| `squeue` | Fetch live running and pending jobs |
| `sinfo` | Fetch node status and resource info |
| `sacct` | Fetch completed job history and memory metrics from SlurmDB |
| `scancel` | Cancel a running or pending job |

These run inside the `master` Docker container that hosts the Slurm controller.

### SBATCH directives used by the dashboard

When you submit a job, the backend generates a batch script with these directives:

| Directive | Example value |
|---|---|
| `--job-name` | The name you typed in the form |
| `--nodes` | Number of GPU nodes requested |
| `--ntasks` | Number of tasks |
| `--nodelist` | Specific GPU nodes (admin) or auto-assigned |
| `--output` | `/shared/slurm-%j.out` |
| `--error` | `/shared/slurm-%j.err` |

### srun auto-wrapping

If your command does not start with `srun`, `mpirun`, or `mpiexec`, the backend automatically prepends:

```
srun -N <nodes> -n <ntasks> -w <nodelist> <your command>
```

This ensures the job runs on the allocated GPU node(s). If you use `mpirun` or `srun` directly in your command, it is used as-is.

---

## Runtime Display

The runtime shown in the dashboard is the elapsed wall-clock time from when Slurm started the job to when it finished. For running jobs, the timer updates live every second in the browser. For completed and failed jobs, the runtime comes from SlurmDB (sacct `ElapsedRaw`).

---

## About the HPC Assistant (This Chatbot)

This chatbot is an RAG-based assistant. It searches documentation specific to this cluster to answer questions about the dashboard, job submission, Slurm commands, and cluster configuration. For greetings or general programming questions not related to this cluster, it answers from general knowledge without searching the docs.

History is saved per browser session. Use the **clear** button in the chatbot header to start a fresh conversation.
