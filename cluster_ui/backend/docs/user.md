# ClusterCtrl — User Guide

## Your Role

You are a regular user. You can:
- Submit GPU jobs
- View and cancel your own jobs
- Upload files to the shared filesystem
- View analytics for your own jobs
- Use the HPC Assistant chatbot

You cannot see node status, other users' jobs, or the cluster agent panel. These are admin-only features.

---

## Dashboard Page

When you log in, the Dashboard shows four stat cards:

| Card | What it shows |
|---|---|
| My jobs | Total number of jobs you have submitted (all statuses) |
| Running | Your jobs currently executing |
| Pending | Your jobs waiting in the queue |
| Completed | Your finished jobs (from SlurmDB history) |

Below the cards is a **Recent jobs** table showing your 8 most recent submissions. The data refreshes automatically every 5 seconds — no need to manually reload the page.

---

## Submitting a Job

Go to the **Submit job** tab or click the **+ Submit job** button in the top-right header.

### Form fields

| Field | Required | Description |
|---|---|---|
| Job name | Yes | A short name for your job. Only letters, numbers, `-`, `_`, `.` are kept; other characters are replaced with `_`. |
| GPU nodes | Yes | Number of GPU nodes to request (1–2). You are automatically assigned available nodes — you do not choose which ones. |
| Tasks | Yes | Number of parallel tasks (`--ntasks`). Default is 1. |
| Memory GB | No | Memory to reserve in GB (1–120). Leave blank to use Slurm's default. |
| Command | Yes | The shell command your job should run. |

### Writing the command

Your command runs inside the job's working directory `/shared/jobs/<job_id>/`. You can reference uploaded files by their full path, for example:

```bash
python3 /shared/train.py
```

Or a shell script:

```bash
bash /shared/my_script.sh
```

If your command does not start with `srun`, `mpirun`, or `mpiexec`, the backend wraps it automatically with `srun` to ensure it runs on the GPU node. You do not need to add `srun` yourself.

### After submitting

On success, you will see a confirmation message with the assigned job ID and GPU node(s). The dashboard switches to the **My jobs** tab automatically. Your job starts as `pending` and moves to `running` once Slurm schedules it.

---

## Viewing Your Jobs

The **My jobs** tab shows all jobs you have submitted across all statuses. Each row shows:

- Job ID
- Job name
- Status badge
- GPU nodes assigned
- Runtime (live counter for running jobs)
- Requested memory
- Used memory (MaxRSS from SlurmDB — may show `—` briefly after completion)
- Memory efficiency
- Actions: **Logs** and **Cancel**

### Job inspector (Logs)

Click **Logs** to open the job inspector modal. It shows:
- Runtime, requested memory, used memory, efficiency
- Full stdout output
- Full stderr output
- List of artifacts (files your job wrote to its working directory)

Click any artifact to preview its content (up to 200 KB).

---

## Cancelling a Job

Click **Cancel** next to any running or pending job. The job is immediately terminated and marked as `failed` with exit code `cancelled`. Partial output files are preserved and still viewable via **Logs**.

---

## Uploading Files

Go to the **Files** tab to upload scripts or data files your jobs need.

- Uploaded files land at `/shared/<filename>` on the shared filesystem
- After upload, click **Prefill** to auto-fill the Submit job command with the correct path and interpreter
  - `.py` files → `python3 /shared/<filename>`
  - `.sh` files → `bash /shared/<filename>`
  - Other files → just the path
- Click **Delete** to remove a file from the shared directory

### Referencing uploaded files in your command

Use the full path shown in the Files table. Example: if you uploaded `train.py`, your command should be:

```bash
python3 /shared/train.py
```

---

## Analytics

The **Analytics** tab shows charts and summary stats for your submitted jobs only.

| Metric | Description |
|---|---|
| Jobs | Total jobs submitted by you |
| Success rate | Completed ÷ total jobs × 100% |
| Avg runtime | Average wall-clock time of jobs that have an elapsed time |
| Peak memory | Highest MaxRSS seen across your jobs |

### Charts

| Chart | Description |
|---|---|
| Jobs submitted over time | Daily count of your submissions for the last 14 days |
| Status distribution | Pie chart of your jobs by current status |
| Top runtime jobs | Bar chart of your 10 longest-running jobs (in minutes) |
| Memory used by job | Used vs requested memory for your top 10 jobs by memory |
| Memory efficiency | Used ÷ requested for your top 10 jobs |

**Why charts are empty:** Charts only appear once you have submitted jobs. Memory charts need at least one completed job where MaxRSS was recorded by SlurmDB — this may take a minute after the job ends.

---

## Common Questions

**Why is my job stuck in `pending`?**
All GPU nodes are currently busy. Your job is queued and will start automatically when a node becomes free. The cluster has 3 GPU nodes; if all are allocated, you wait.

**Why does my job show `failed` even though I think it succeeded?**
The `failed` status means Slurm reported a non-zero exit code, a timeout, cancellation, or out-of-memory. Check the **stderr** in the job inspector for the actual error. A job that times out (exceeds 1 hour) also shows as `failed`.

**Why does my job hit the 1-hour limit?**
The `debug` partition has a hard 1-hour wall time. If your job needs longer, break it into checkpointed stages or contact an admin.

**Why does used memory show `—`?**
MaxRSS is written to SlurmDB after job step records are finalized. Wait a minute after your job completes and refresh — it will appear.

**Where are my output files?**
Stdout: `/shared/slurm-<job_id>.out`
Stderr: `/shared/slurm-<job_id>.err`
Working dir: `/shared/jobs/<job_id>/`

**Can I run MPI jobs?**
Yes. Use `mpirun -np <n> ./program` or `srun -N <nodes> -n <ntasks> ./program` as your command. If you use `mpirun` or `srun` directly, the backend will not add an extra wrapper.
