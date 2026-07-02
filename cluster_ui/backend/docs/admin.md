# ClusterCtrl — Admin Guide

## Admin Role

Admins have full visibility and control over the cluster. Compared to regular users, admins can:
- View real-time status of all GPU nodes
- See all jobs submitted by all users
- Cancel any user's job
- Select exact target GPU nodes when submitting
- Access the Cluster Agent panel for health checks and automated action approvals

Admin status is determined by email address. The backend checks the `CLERK_ADMIN_EMAILS` environment variable; any signed-in user whose email is in that list receives the `admin` role.

---

## Dashboard Page (Admin View)

The admin Dashboard shows four stat cards:

| Card | What it shows |
|---|---|
| GPU nodes | Active nodes out of total (e.g., `2/3`) with total GPU resource count |
| Running | All jobs currently running across all users |
| Pending | All jobs waiting in queue across all users |
| Completed | All finished jobs from SlurmDB history |

Below the cards is a **GPU cluster summary** — compact node cards for each GPU node showing status, GPU count, and resource allocation at a glance. Below that is the **Recent jobs** table (last 8 jobs, all users).

An info banner reminds you: you are viewing all jobs across users and can cancel any running job.

---

## Node Status Page

The **Node status** tab is admin-only. It shows a detailed card for each cluster node.

### Node card fields

| Field | Description |
|---|---|
| Node name | Slurm node name (e.g., `worker1`, `master`) |
| Role | `master` or `worker` (detected from node name) |
| Status badge | `idle` / `busy` / `down` |
| State | Raw Slurm state string (e.g., `alloc`, `idle`, `drain`) |
| CPUs | Allocated / total CPUs and percentage |
| CPU load | Current CPU load average |
| Memory | Used / total memory and percentage |
| Address | Node network address |
| GRES | Generic resource string (e.g., `gpu:1`) |

### Status mapping

| Dashboard status | Slurm states that map to it |
|---|---|
| `idle` | `idle` |
| `busy` | `alloc`, `allocated`, `mix`, `mixed`, `comp`, `completing` |
| `down` | Everything else (`drain`, `down`, `fail`, `unknown`, etc.) |

Transient markers (`*`, `~`, `#`, `%`, `$`, `@`) and compound states like `mix+drain` are stripped; classification uses the primary state only.

### Cluster summary stats

| Stat | Value |
|---|---|
| Cluster | `fyp_cluster` |
| Nodes | 3 (master + 2 workers) |
| GPUs | 3 total (1 per node) |
| Memory per node | 120 GB |
| SlurmDB | Enabled |

---

## Viewing All Jobs

The **All jobs** tab shows every job submitted by every user. Each row includes an **Owner** column showing the submitter's email. Admins can open the Logs inspector and cancel any job regardless of who submitted it.

The job table columns for admins:

| Column | Description |
|---|---|
| Job ID | Slurm job ID (prefixed with `#`) |
| Name | Job name |
| Owner | Submitter's email (from Clerk user record) |
| Status | running / pending / completed / failed |
| GPU Nodes | Node(s) where the job ran or is running |
| Runtime | Elapsed wall-clock time (live for running jobs) |
| Req Mem | Memory requested at submit time |
| Used Mem | MaxRSS from SlurmDB |
| Efficiency | Used ÷ requested × 100% |
| Actions | Logs · Cancel |

---

## Submitting a Job (Admin Mode)

Admins see an extra section in the Submit job form: **Admin target GPU nodes**. This lets you select exactly which GPU node(s) to run on, instead of auto-assignment.

### Node picker

Available GPU nodes (non-down, with GPU resources) appear as toggle buttons. Each shows the node name, GPU count, and a status dot (green = idle, amber = busy). Select one or more nodes; the **GPU nodes** count field updates automatically to match your selection.

At least one node must remain selected — deselecting all nodes is prevented.

If you select a busy node, Slurm will queue the job until that specific node is free (it will not fall back to another idle node). Choose an idle node for immediate scheduling.

### Command wrapping (same as users)

If your command does not start with `srun`, `mpirun`, or `mpiexec`, the backend wraps it with:

```
srun -N <nodes> -n <ntasks> -w <nodelist> <your command>
```

---

## Analytics (Admin View)

Admins see analytics for **all users' jobs** combined. The header reads "All job analytics". Charts and summary stats (success rate, avg runtime, peak memory) aggregate across every job in the system.

This is useful for identifying cluster-wide trends: which jobs consume the most memory, which users submit the most jobs, overall success rates.

---

## Cluster Agent Panel

The **Agent** tab is admin-only. The agent monitors cluster health and proposes corrective actions that require your approval before execution.

### Triggering a health check

Click **Check health** to run a cluster health scan. The result summary shows:
- Issues found — number of detected problems
- Actions queued — number of corrective actions proposed
- Alerts sent — number of notifications dispatched

### Pending approvals

Detected issues generate **pending actions** shown as cards in the Pending approvals section. Each card shows:
- **Tool** — the action type (e.g., `restart_node`, `cancel_job`)
- **Timestamp** — when the action was proposed
- **Reasoning** — why the agent proposes this action
- **Arguments** — the parameters for the action (JSON)

### Approving or rejecting

- **Approve** — executes the action immediately. The card updates to show `✓ Executed: <tool>`.
- **Reject** — dismisses the action without executing. The card updates to show `✕ Rejected: <tool>`.

Once approved or rejected, the action cannot be undone from the dashboard. Rejected actions are recorded and the cluster state remains unchanged.

The pending actions list refreshes every 5 seconds automatically.

---

## Common Admin Questions

**How do I find who submitted a specific job?**
Open the **All jobs** tab. The Owner column shows the submitter's email. You can also open the job inspector (Logs) and the work directory path includes the job ID for cross-referencing.

**How do I cancel a stuck job from another user?**
Find the job in **All jobs** and click **Cancel**. This runs `scancel <job_id>` and immediately marks the job as failed.

**A node shows `down` — what do I do?**
Check the raw state shown in the node card. `drain` means an admin manually drained it; `down` or `fail` means Slurm lost contact. Use the Agent panel to trigger a health check — it will propose corrective actions if the issue is detectable.

**How do I add a new admin?**
Add the user's email to the `CLERK_ADMIN_EMAILS` environment variable on the backend and restart the server.

**Why does a node show `busy` even though no jobs are listed as running on it?**
The node status comes from `sinfo` which reflects Slurm's allocation state. There may be a brief lag between a job completing and Slurm releasing the allocation. Refresh after a few seconds.

**How do I update the chatbot's knowledge?**
Add or edit markdown files in `backend/docs/`. Then call `POST /api/chat/ingest` to rebuild the vector store index. The chatbot will use the updated docs immediately after ingestion completes.
