from fastapi import FastAPI, HTTPException, UploadFile, File, Query, Header, Depends, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Optional
import subprocess
import re
import base64
import shlex
import json
import os
import httpx
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
import time
from dotenv import load_dotenv
from clerk_backend_api import Clerk

load_dotenv()

CLERK_SECRET_KEY = os.getenv("CLERK_SECRET_KEY", "")
CLERK_ADMIN_EMAILS = [e.strip() for e in os.getenv("CLERK_ADMIN_EMAILS", "").split(",") if e.strip()]
_clerk = Clerk(bearer_auth=CLERK_SECRET_KEY) if CLERK_SECRET_KEY else None

app = FastAPI(title="Cluster API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
HISTORY_FILE = BASE_DIR / "job_history.json"
HISTORY_LOCK = Lock()


# ── helpers ───────────────────────────────────────────────────────────────────

def run_in_master(cmd: str) -> str:
    result = subprocess.run(
        ["docker", "exec", "master", "bash", "-lc", cmd],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        stdout = (result.stdout or "").strip()
        detail = stderr or stdout or f"Command failed with exit code {result.returncode}"
        raise RuntimeError(detail)
    return result.stdout.strip()


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# ── per-user file isolation ──────────────────────────────────────────────────

USER_FILES_ROOT = "/shared/users"


def user_dir_for(user: dict) -> str:
    """Return the per-user upload directory inside /shared.
    Uses the Clerk user_id so it's stable across email changes."""
    user_id = user["user_id"]
    # Clerk IDs are alphanumeric plus underscores, but sanitize defensively.
    safe_id = re.sub(r"[^A-Za-z0-9_-]+", "_", user_id)
    if not safe_id:
        raise HTTPException(status_code=400, detail="Invalid user id")
    return f"{USER_FILES_ROOT}/{safe_id}"


def ensure_history_file() -> None:
    if not HISTORY_FILE.exists():
        HISTORY_FILE.write_text("{}", encoding="utf-8")


# ── history I/O ──────────────────────────────────────────────────────────────
#
# RACE CONDITION FIX: previously, load_history() and save_history() each acquired
# HISTORY_LOCK independently, so an upsert_history_record() call could be split
# across two lock acquisitions, allowing a concurrent refresh_job_history() to
# load a stale snapshot, do its work, and write a stale result on top of the
# just-inserted record. The unlocked variants below let callers hold the lock
# across the entire read-modify-write sequence (see upsert_history_record).

def _load_history_unlocked() -> Dict[str, dict]:
    """Read history file. Caller MUST already hold HISTORY_LOCK."""
    ensure_history_file()
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8") or "{}")
    except json.JSONDecodeError:
        return {}


def _save_history_unlocked(history: Dict[str, dict]) -> None:
    """Atomic write of history file. Caller MUST already hold HISTORY_LOCK."""
    ensure_history_file()
    temp_path = HISTORY_FILE.with_suffix(".tmp")
    temp_path.write_text(json.dumps(history, indent=2, sort_keys=True), encoding="utf-8")
    temp_path.replace(HISTORY_FILE)


def load_history() -> Dict[str, dict]:
    with HISTORY_LOCK:
        return _load_history_unlocked()


def save_history(history: Dict[str, dict]) -> None:
    with HISTORY_LOCK:
        _save_history_unlocked(history)


def upsert_history_record(job_id: str, updates: dict) -> dict:
    """Atomic insert-or-update of a single job record.
    Holds HISTORY_LOCK across the entire read-modify-write so that a concurrent
    refresh_job_history() cannot overwrite the change with a stale snapshot."""
    with HISTORY_LOCK:
        history = _load_history_unlocked()
        record = history.get(job_id, {})
        record.update(updates)
        record["id"] = job_id
        record["updated_at"] = utc_now()
        history[job_id] = record
        _save_history_unlocked(history)
    return record


def normalize_state(state: str) -> str:
    cleaned = state.strip().upper().replace("+", "")
    if " " in cleaned:
        cleaned = cleaned.split()[0]
    return cleaned


def map_slurm_state(state: str) -> str:
    state = normalize_state(state)
    return {
        "R": "running",
        "RUNNING": "running",
        "CG": "running",
        "COMPLETING": "running",
        "PD": "pending",
        "PENDING": "pending",
        "CF": "pending",
        "CONFIGURING": "pending",
        "S": "pending",
        "SUSPENDED": "pending",
        "CD": "completed",
        "COMPLETED": "completed",
        "F": "failed",
        "FAILED": "failed",
        "TO": "failed",
        "TIMEOUT": "failed",
        "CA": "failed",
        "CANCELLED": "failed",
        "NF": "failed",
        "NODE_FAIL": "failed",
        "OOM": "failed",
        "OUT_OF_MEMORY": "failed",
        "BF": "failed",
        "BOOT_FAIL": "failed",
        "PR": "failed",
        "PREEMPTED": "failed",
    }.get(state, "pending")


def progress_from_state(state: str) -> int:
    state = normalize_state(state)
    return {
        "R": 50,
        "RUNNING": 50,
        "CG": 90,
        "COMPLETING": 90,
        "CD": 100,
        "COMPLETED": 100,
        "PD": 0,
        "PENDING": 0,
        "CF": 10,
        "CONFIGURING": 10,
        "S": 10,
        "SUSPENDED": 10,
        "F": 0,
        "FAILED": 0,
        "TO": 0,
        "TIMEOUT": 0,
        "CA": 0,
        "CANCELLED": 0,
        "NF": 0,
        "NODE_FAIL": 0,
        "OOM": 0,
        "OUT_OF_MEMORY": 0,
        "BF": 0,
        "BOOT_FAIL": 0,
        "PR": 0,
        "PREEMPTED": 0,
    }.get(state, 0)


def parse_job_rows(raw: str) -> list:
    jobs = []
    seen = set()

    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("JOBID"):
            continue

        parts = line.split("|")
        if len(parts) < 7:
            continue

        job_id, name, state, user, nnodes, nodelist, elapsed = parts[:7]
        job_id = job_id.strip()
        if not job_id or "." in job_id or job_id in seen:
            continue

        seen.add(job_id)
        node_display = nodelist.strip()
        if node_display in ("", "(None)", "Unknown"):
            fallback_nodes = nnodes.strip()
            node_display = f"{fallback_nodes} node(s)" if fallback_nodes else "—"

        elapsed = elapsed.strip()
        if elapsed in ("", "0:00", "00:00", "00:00:00"):
            elapsed = "00:00:00"

        jobs.append(
            {
                "id": job_id,
                "name": name.strip() or f"job-{job_id}",
                "status": map_slurm_state(state),
                "user": user.strip() or "unknown",
                "nodes": node_display,
                "runtime": elapsed,
                "progress": progress_from_state(state),
            }
        )

    return jobs


def _fmt_mem(mb: int) -> str:
    if mb >= 1024:
        return f"{mb / 1024:.1f} GB"
    return f"{mb} MB"


def parse_sinfo(raw: str) -> list:
    # Expects columns: %N|%T|%C|%m|%e|%G|%o|%O
    # name | state | cpus(A/I/O/T) | mem_total_mb | mem_free_mb | gres | addr | cpu_load
    nodes = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("NODELIST"):
            continue
        parts = line.split("|")
        if len(parts) < 8:
            continue
        name, state, cpus_aiot, mem_total_s, mem_free_s, gres, addr, cpu_load_s = parts[:8]

        state_raw = state.strip()
        # Strip transient markers (*, ~, #, %, $, @) and split compound states
        # like "mix+drain" or "alloc+" so we classify on the primary state only.
        state_clean = re.sub(r"[*~#%$@]", "", state_raw).lower().split("+")[0].strip()
        if state_clean == "idle":
            status = "idle"
        elif state_clean in ("alloc", "allocated", "mix", "mixed", "comp", "completing"):
            status = "busy"
        else:
            status = "down"

        try:
            alloc_s, _, _, total_s = cpus_aiot.strip().split("/")
            cpu_alloc = int(alloc_s)
            cpu_total = int(total_s)
        except Exception:
            cpu_alloc = 0
            cpu_total = 0

        try:
            mem_total_mb = int(mem_total_s.strip())
        except (ValueError, AttributeError):
            mem_total_mb = 0
        try:
            mem_free_mb = int(mem_free_s.strip())
        except (ValueError, AttributeError):
            mem_free_mb = 0
        mem_used_mb = max(0, mem_total_mb - mem_free_mb)

        try:
            cpu_load = float(cpu_load_s.strip())
        except (ValueError, AttributeError):
            cpu_load = 0.0

        gres_str = gres.strip()
        gpu_count = 0
        m = re.search(r'gpu[^:]*:(\d+)', gres_str, re.IGNORECASE)
        if m:
            try:
                gpu_count = int(m.group(1))
            except ValueError:
                pass

        node_name = name.strip()
        nodes.append({
            "name": node_name,
            "state": state_raw,
            "status": status,
            "role": "master" if "master" in node_name.lower() else "worker",
            "resource_type": "gpu" if gpu_count > 0 else "cpu",
            "gpu_count": gpu_count,
            "gres": gres_str,
            "address": addr.strip(),
            "cpus": str(cpu_total),
            "cpu_total": cpu_total,
            "cpu_alloc": cpu_alloc,
            "cpu_load": cpu_load,
            "memory_total_mb": mem_total_mb,
            "memory_free_mb": mem_free_mb,
            "memory_used_mb": mem_used_mb,
            "memory_total": _fmt_mem(mem_total_mb),
            "memory_free": _fmt_mem(mem_free_mb),
            "memory_used": _fmt_mem(mem_used_mb),
            "partition": "default",
        })
    return nodes


def format_runtime(seconds_text: str) -> str:
    try:
        total_seconds = int(float(seconds_text))
    except (TypeError, ValueError):
        return "00:00:00"
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def read_job_meta_files() -> Dict[str, dict]:
    """Read /shared/jobs/<id>/metadata.env files, written by the sbatch wrapper
    on every dashboard-submitted job (status, exit_code, timestamps, nodes)."""
    try:
        raw = run_in_master(
            r'''for f in /shared/jobs/*/metadata.env; do
  [ -e "$f" ] || continue
  job_id="$(basename "$(dirname "$f")")"
  echo -n "$job_id|"
  tr '\n' ';' < "$f"
  echo
 done'''
        )
    except Exception:
        return {}

    meta_map: Dict[str, dict] = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line or "|" not in line:
            continue
        job_id, payload = line.split("|", 1)
        meta: Dict[str, str] = {}
        for pair in payload.split(";"):
            pair = pair.strip()
            if not pair or "=" not in pair:
                continue
            key, value = pair.split("=", 1)
            meta[key.strip()] = value.strip()
        if meta:
            meta_map[job_id.strip()] = meta
    return meta_map


def read_artifacts(job_id: str) -> List[dict]:
    safe_job_id = re.sub(r"[^0-9]", "", job_id)
    if not safe_job_id:
        return []
    try:
        raw = run_in_master(
            f"find /shared/jobs/{safe_job_id} -maxdepth 2 -type f -printf '%P|%s|%TY-%Tm-%Td %TH:%TM\\n' | sort"
        )
    except Exception:
        return []

    artifacts = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("|")
        if len(parts) < 3:
            continue
        rel_path, size_str, modified = parts[:3]
        try:
            size = int(size_str)
        except ValueError:
            size = 0
        artifacts.append(
            {
                "name": Path(rel_path).name,
                "relative_path": rel_path,
                "path": f"/shared/jobs/{safe_job_id}/{rel_path}",
                "size": size,
                "modified": modified,
            }
        )
    return artifacts


# ── sacct / SlurmDB integration ───────────────────────────────────────────────

_SACCT_FIELDS = (
    "JobIDRaw,JobName,Partition,State,ExitCode,Elapsed,ElapsedRaw,"
    "Start,End,User,NodeList,MaxRSS,AllocCPUS,Submit"
)


def _parse_sacct_mem_mb(value: str) -> Optional[float]:
    """Parse a sacct memory cell (queried with --units=M) into megabytes.
    Handles '1024M', '1.5G', '512K', trailing 'n'/'c' (per-node/per-core), '0', empty."""
    if value is None:
        return None
    s = value.strip()
    if not s or s in ("0", "—", "Unknown"):
        return None
    s = re.sub(r"[NnCc]$", "", s)
    m = re.match(r"^([0-9.]+)\s*([KMGTkmgt]?)", s)
    if not m:
        return None
    try:
        num = float(m.group(1))
    except ValueError:
        return None
    unit = m.group(2).upper()
    factor = {"": 1.0, "K": 1.0 / 1024, "M": 1.0, "G": 1024.0, "T": 1024.0 * 1024}.get(unit, 1.0)
    result = num * factor
    return result if result > 0 else None


def _format_mem_mb(mb: Optional[float]) -> str:
    if mb is None or mb <= 0:
        return "—"
    if mb >= 1024:
        return f"{mb / 1024:.2f} GB"
    if mb >= 1:
        return f"{int(round(mb))} MB"
    return f"{mb:.2f} MB"


def _map_sacct_state(state: str) -> str:
    """Map sacct State strings to the dashboard's 4-status schema."""
    if not state:
        return "failed"
    # "CANCELLED by 0" -> "CANCELLED"
    primary = state.strip().upper().split()[0]
    if primary == "COMPLETED":
        return "completed"
    if primary in ("RUNNING", "RESIZING"):
        return "running"
    if primary in ("PENDING", "REQUEUED", "SUSPENDED", "CONFIGURING"):
        return "pending"
    # FAILED, CANCELLED, TIMEOUT, NODE_FAIL, OUT_OF_MEMORY, BOOT_FAIL, PREEMPTED, DEADLINE, ...
    return "failed"


def fetch_sacct_records(job_ids: List[str]) -> Dict[str, dict]:
    """Query sacct for the given job IDs and return {job_id: enriched_record}.
    Main job rows hold state/runtime/etc; step rows (e.g. '123.batch') hold MaxRSS.
    Step memory wins when larger because step accounting is finer-grained."""
    if not job_ids:
        return {}

    quoted_ids = ",".join(shlex.quote(j) for j in job_ids if j.isdigit())
    if not quoted_ids:
        return {}
    cmd = f"sacct -j {quoted_ids} -P -n --units=M -o {_SACCT_FIELDS}"

    try:
        raw = run_in_master(cmd)
    except Exception:
        return {}

    main_records: Dict[str, dict] = {}
    step_memory: Dict[str, float] = {}

    for line in raw.splitlines():
        line = line.rstrip()
        if not line:
            continue
        parts = line.split("|")
        if len(parts) < 14:
            continue

        (job_id_raw, name, partition, state, exit_code, elapsed, elapsed_raw,
         start, end, user, nodelist, max_rss, alloc_cpus, submit) = parts[:14]

        if "." in job_id_raw:
            # Step record — capture max-of-steps for MaxRSS (used memory).
            parent_id = job_id_raw.split(".", 1)[0]
            rss = _parse_sacct_mem_mb(max_rss)
            if rss is not None:
                step_memory[parent_id] = max(step_memory.get(parent_id, 0.0), rss)
            continue

        try:
            elapsed_seconds = int(elapsed_raw)
        except ValueError:
            elapsed_seconds = 0

        def _norm_ts(value: str) -> str:
            v = value.strip()
            return "" if v in ("", "Unknown", "None") else v

        main_records[job_id_raw] = {
            "job_id": job_id_raw,
            "name": name.strip() or f"job-{job_id_raw}",
            "partition": partition.strip() or "default",
            "slurm_state": state.strip(),
            "status": _map_sacct_state(state),
            "exit_code": exit_code.strip(),
            "runtime": elapsed.strip() or "00:00:00",
            "elapsed_seconds": elapsed_seconds,
            "started_at": _norm_ts(start),
            "finished_at": _norm_ts(end),
            "submitted_at": _norm_ts(submit),
            "slurm_user": user.strip(),
            "nodes": nodelist.strip() or "—",
            "allocated_cpus": alloc_cpus.strip(),
            "used_memory_mb": _parse_sacct_mem_mb(max_rss),
        }

    # Fold step memory into main records: step value wins only when larger.
    for job_id, step_rss in step_memory.items():
        rec = main_records.get(job_id)
        if not rec:
            continue
        existing = rec.get("used_memory_mb") or 0.0
        rec["used_memory_mb"] = max(existing, step_rss)

    # Derived display field
    for rec in main_records.values():
        rec["used_memory"] = _format_mem_mb(rec.get("used_memory_mb"))

    return main_records


def refresh_job_history() -> list:
    """Reconcile the local history with squeue + sacct + on-disk metadata.
    The final save is a MERGE save (re-reads file under lock) to preserve any
    records inserted by submit_job during this function's network work."""
    history = load_history()

    live_jobs: Dict[str, dict] = {}
    try:
        live_raw = run_in_master("squeue -h -o '%i|%j|%T|%u|%D|%R|%M'")
        live_jobs = {job["id"]: job for job in parse_job_rows(live_raw)}
    except Exception:
        live_jobs = {}

    meta_files = read_job_meta_files()

    for job_id, live in live_jobs.items():
        current = history.get(job_id, {})
        history[job_id] = {
            **current,
            **live,
            "stdout_path": current.get("stdout_path", f"/shared/slurm-{job_id}.out"),
            "stderr_path": current.get("stderr_path", f"/shared/slurm-{job_id}.err"),
            "work_dir": current.get("work_dir", f"/shared/jobs/{job_id}"),
            "updated_at": utc_now(),
        }

    # Resolve every non-live job against SlurmDB (sacct) in one batched query.
    # SlurmDB is authoritative for final state, exit code, runtime, and memory metrics.
    orphan_ids = [jid for jid in history.keys() if jid not in live_jobs]
    sacct_data = fetch_sacct_records(orphan_ids)

    for job_id, current in list(history.items()):
        if job_id in live_jobs:
            continue

        sacct_rec = sacct_data.get(job_id)
        meta = meta_files.get(job_id)

        if sacct_rec:
            # SlurmDB wins. Preserve user-facing fields the wrapper might have set
            # (command, work_dir, owner email) and overlay the accounting truth.
            status = sacct_rec["status"]
            preserved_nodes = current.get("nodes") if current.get("nodes") not in (None, "", "—", "auto") else sacct_rec["nodes"]
            current.update(
                {
                    "status": status,
                    "progress": 100 if status == "completed" else 0,
                    "runtime": sacct_rec["runtime"],
                    "elapsed_seconds": sacct_rec["elapsed_seconds"],
                    "exit_code": sacct_rec["exit_code"] or current.get("exit_code", ""),
                    "slurm_state": sacct_rec["slurm_state"],
                    "started_at": sacct_rec["started_at"] or current.get("started_at", ""),
                    "finished_at": sacct_rec["finished_at"] or current.get("finished_at", ""),
                    "submitted_at": sacct_rec["submitted_at"] or current.get("submitted_at", ""),
                    "nodes": preserved_nodes,
                    "user": current.get("user") or sacct_rec["slurm_user"] or "unknown",
                    "slurm_user": sacct_rec["slurm_user"],
                    "partition": sacct_rec["partition"] or current.get("partition", "default"),
                    "allocated_cpus": sacct_rec["allocated_cpus"],
                    "used_memory_mb": sacct_rec.get("used_memory_mb"),
                    "used_memory": sacct_rec["used_memory"],
                    "stdout_path": current.get("stdout_path", f"/shared/slurm-{job_id}.out"),
                    "stderr_path": current.get("stderr_path", f"/shared/slurm-{job_id}.err"),
                    "work_dir": current.get("work_dir", f"/shared/jobs/{job_id}"),
                    "source": "slurmdb",
                    "updated_at": utc_now(),
                }
            )
            history[job_id] = current
        elif meta:
            # Wrapper finalized but sacct doesn't know about it yet (accounting lag,
            # or slurmdbd was briefly down). Trust the wrapper.
            status = meta.get("status", current.get("status", "pending"))
            # If current nodes is still the "auto" placeholder, take it from the
            # wrapper's metadata (the wrapper ran on the actual node and recorded its hostname).
            existing_nodes = current.get("nodes")
            if existing_nodes in (None, "", "—", "auto") and meta.get("nodes"):
                resolved_nodes = meta["nodes"]
            else:
                resolved_nodes = existing_nodes
            current.update(
                {
                    "status": status,
                    "progress": 100 if status == "completed" else 0,
                    "runtime": format_runtime(meta.get("runtime_seconds", "0")),
                    "exit_code": meta.get("exit_code", current.get("exit_code", "")),
                    "started_at": meta.get("started_at", current.get("started_at", "")),
                    "finished_at": meta.get("finished_at", current.get("finished_at", "")),
                    "nodes": resolved_nodes,
                    "stdout_path": current.get("stdout_path", f"/shared/slurm-{job_id}.out"),
                    "stderr_path": current.get("stderr_path", f"/shared/slurm-{job_id}.err"),
                    "work_dir": current.get("work_dir", f"/shared/jobs/{job_id}"),
                    "source": "wrapper",
                    "updated_at": utc_now(),
                }
            )
            history[job_id] = current
        elif current.get("status") in ("running", "pending"):
            # Job left squeue, sacct has nothing on it, and the wrapper never finalized.
            # Possible causes: very recent job (sacct lag of a few seconds), slurmdbd
            # genuinely unreachable, or job purged from accounting retention. Mark as
            # lost so the GUI stops showing it as live — next poll will re-resolve via
            # sacct if/when it shows up.
            current.update(
                {
                    "status": "failed",
                    "progress": 0,
                    "finished_at": current.get("finished_at") or utc_now(),
                    "exit_code": current.get("exit_code") or "lost",
                    "stdout_path": current.get("stdout_path", f"/shared/slurm-{job_id}.out"),
                    "stderr_path": current.get("stderr_path", f"/shared/slurm-{job_id}.err"),
                    "work_dir": current.get("work_dir", f"/shared/jobs/{job_id}"),
                    "source": "lost",
                    "updated_at": utc_now(),
                }
            )
            history[job_id] = current

        history[job_id]["artifacts"] = read_artifacts(job_id)

    # ── CRITICAL: merge-save, not overwrite-save ──────────────────────────────
    # While this function was doing network calls (squeue, sacct, metadata),
    # submit_job may have inserted a brand-new record via upsert_history_record.
    # Re-read the file under lock, merge any concurrent inserts and owner-stamps
    # back into our processed dict, then write atomically. This eliminates the
    # race where a dashboard-submitted job vanished because refresh wrote stale
    # data on top of it.
    with HISTORY_LOCK:
        on_disk = _load_history_unlocked()
        for jid, disk_rec in on_disk.items():
            if jid not in history:
                # New record inserted by submit_job during our processing window
                history[jid] = disk_rec
            else:
                # Preserve owner fields written by concurrent upsert
                for owner_field in ("owner_email", "owner_user_id"):
                    if owner_field in disk_rec and not history[jid].get(owner_field):
                        history[jid][owner_field] = disk_rec[owner_field]
        _save_history_unlocked(history)

    return sorted(history.values(), key=lambda job: int(job["id"]), reverse=True)


def guess_command_hint(shared_path: str, filename: str) -> str:
    quoted_path = shlex.quote(shared_path)
    lower_name = filename.lower()
    if lower_name.endswith(".py"):
        return f"python3 {quoted_path}"
    if lower_name.endswith(".sh"):
        return f"bash {quoted_path}"
    return quoted_path


# ── models ────────────────────────────────────────────────────────────────────

class JobSubmit(BaseModel):
    job_name: str
    partition: Optional[str] = None
    nodes: int = 1
    ntasks: int = 1
    nodelist: List[str] = []
    command: str


# ── auth helpers ──────────────────────────────────────────────────────────────

def _decode_jwt_payload(token: str) -> dict:
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Invalid JWT format")
    payload_b64 = parts[1]
    padding = (4 - len(payload_b64) % 4) % 4
    decoded = base64.urlsafe_b64decode(payload_b64 + "=" * padding)
    return json.loads(decoded)


def get_current_user(authorization: Optional[str] = Header(None)) -> dict:
    """Auth dependency: decode JWT, look up Clerk user, return identity + role."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing authorization token")

    token = authorization.split(" ", 1)[1]
    try:
        claims = _decode_jwt_payload(token)
    except Exception as e:
        raise HTTPException(status_code=401, detail=f"Invalid token: {str(e)}")

    if time.time() > claims.get("exp", 0):
        raise HTTPException(status_code=401, detail="Token expired")

    user_id = claims.get("sub", "")
    if not user_id:
        raise HTTPException(status_code=401, detail="Invalid token claims")

    email = ""
    name = ""
    if _clerk:
        try:
            user_res = _clerk.users.get(user_id=user_id)
            if user_res.email_addresses:
                email = user_res.email_addresses[0].email_address or ""
            name = f"{user_res.first_name or ''} {user_res.last_name or ''}".strip() or email
        except Exception as e:
            raise HTTPException(status_code=401, detail=f"User lookup failed: {str(e)}")

    is_admin = email in CLERK_ADMIN_EMAILS
    return {
        "user_id": user_id,
        "email": email,
        "name": name,
        "is_admin": is_admin,
        "role": "admin" if is_admin else "user",
    }


def assert_can_access_job(job_id: str, user: dict) -> dict:
    """Returns the job record if user is admin or owner; else raises 403/404."""
    record = load_history().get(job_id)
    if not record:
        raise HTTPException(status_code=404, detail="Job not found")
    if user["is_admin"]:
        return record
    if record.get("owner_email") == user["email"] or record.get("owner_user_id") == user["user_id"]:
        return record
    raise HTTPException(status_code=403, detail="You do not own this job")


# ── agent bridge proxy ───────────────────────────────────────────────────────
#
# The LangGraph agent runs on ds-58:8000 with endpoints like /health,
# /trigger-health-check, /pending-actions, /actions/{id}/approve, etc.
# Rather than configure a separate nginx location block, we proxy admin
# requests through this backend (which is already proxied at /api/*).
# Browser → nginx → main.py → ds-58:8000.

AGENT_BRIDGE_URL = os.getenv("AGENT_BRIDGE_URL", "http://118.139.133.89:8000")
AGENT_BRIDGE_TIMEOUT = 30.0


@app.api_route("/api/agent/{path:path}", methods=["GET", "POST", "DELETE", "PUT"])
async def agent_proxy(path: str, request: Request, user: dict = Depends(get_current_user)):
    """Proxy admin requests to the LangGraph agent bridge on ds-58.
    Strips the /api/agent/ prefix and forwards method, query, body unchanged."""
    if not user["is_admin"]:
        raise HTTPException(status_code=403, detail="Agent operations are admin-only")

    target_url = f"{AGENT_BRIDGE_URL}/{path}"
    if request.url.query:
        target_url = f"{target_url}?{request.url.query}"

    body = await request.body()

    headers = {}
    content_type = request.headers.get("content-type")
    if content_type:
        headers["Content-Type"] = content_type

    try:
        async with httpx.AsyncClient(timeout=AGENT_BRIDGE_TIMEOUT) as client:
            upstream = await client.request(
                method=request.method,
                url=target_url,
                content=body if body else None,
                headers=headers,
            )
        return Response(
            content=upstream.content,
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type", "application/json"),
        )
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=f"Agent service unreachable: {str(e)}")


# ── routes ────────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    try:
        run_in_master("sinfo --version")
        ensure_history_file()
        return {"status": "ok", "slurm": "reachable", "history_file": str(HISTORY_FILE)}
    except Exception as e:
        return {"status": "error", "slurm": str(e)}


@app.get("/api/auth/me")
def auth_me(user: dict = Depends(get_current_user)):
    return user


@app.get("/api/nodes")
def get_nodes():
    try:
        raw = run_in_master("sinfo -N -o '%N|%T|%C|%m|%e|%G|%o|%O' --noheader")
        return {"nodes": parse_sinfo(raw)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/jobs")
def get_jobs(user: dict = Depends(get_current_user)):
    try:
        all_jobs = refresh_job_history()
        if user["is_admin"]:
            return {"jobs": all_jobs}
        own_email = user["email"]
        own_id = user["user_id"]
        my_jobs = [
            j for j in all_jobs
            if j.get("owner_email") == own_email or j.get("owner_user_id") == own_id
        ]
        return {"jobs": my_jobs}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/jobs/submit")
def submit_job(job: JobSubmit, user: dict = Depends(get_current_user)):
    if not job.job_name.strip():
        raise HTTPException(status_code=400, detail="Job name is required")
    if not job.command.strip():
        raise HTTPException(status_code=400, detail="Command is required")

    if job.nodelist:
        if not user["is_admin"]:
            raise HTTPException(status_code=403, detail="Selecting target nodes is admin-only")
        effective_nodes = len(job.nodelist)
        nodelist_str = ",".join(job.nodelist)
    else:
        effective_nodes = max(1, job.nodes)
        nodelist_str = ""

    safe_job_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", job.job_name).strip("_") or "job"
    staging_dir = "/shared/.clusterctrl"
    script_path = f"{staging_dir}/{safe_job_name}_{int(datetime.now().timestamp())}.sh"

    launch_cmd = job.command.strip()
    if not re.match(r"^(srun|mpirun|mpiexec)\b", launch_cmd):
        srun_flags = f"-N {effective_nodes} -n {job.ntasks}"
        if nodelist_str:
            srun_flags += f" -w {nodelist_str}"
        launch_cmd = f"srun {srun_flags} {launch_cmd}"

    sbatch_lines = [
        f"#SBATCH --job-name={safe_job_name}",
        f"#SBATCH --nodes={effective_nodes}",
        f"#SBATCH --ntasks={job.ntasks}",
    ]
    if nodelist_str:
        sbatch_lines.append(f"#SBATCH --nodelist={nodelist_str}")
    sbatch_lines.append("#SBATCH --output=/shared/slurm-%j.out")
    sbatch_lines.append("#SBATCH --error=/shared/slurm-%j.err")
    sbatch_block = "\n".join(sbatch_lines)

    script = f'''#!/bin/bash
{sbatch_block}

STARTED_AT=$(date -Iseconds)
WORK_DIR="/shared/jobs/${{SLURM_JOB_ID:-pending}}"
mkdir -p "$(dirname "$WORK_DIR")"

# Wrapper-managed accounting: the wrapper itself writes metadata.env on exit,
# capturing status, exit code, timestamps, runtime, and the node it ran on.
# This means short jobs (< 5s polling window) and direct-execution jobs both
# get their node name and final status without needing SLURM Prolog/Epilog hooks.
finalize() {{
  EXIT_CODE="$1"
  mkdir -p "$WORK_DIR"
  FINISHED_AT=$(date -Iseconds)
  STATUS="failed"
  if [ "$EXIT_CODE" -eq 0 ]; then
    STATUS="completed"
  fi

  if [ -f "/shared/slurm-${{SLURM_JOB_ID}}.out" ]; then
    ln -sfn "/shared/slurm-${{SLURM_JOB_ID}}.out" "$WORK_DIR/stdout.log"
  fi
  if [ -f "/shared/slurm-${{SLURM_JOB_ID}}.err" ]; then
    ln -sfn "/shared/slurm-${{SLURM_JOB_ID}}.err" "$WORK_DIR/stderr.log"
  fi

  cat > "$WORK_DIR/metadata.env" <<EOF
status=$STATUS
exit_code=$EXIT_CODE
started_at=$STARTED_AT
finished_at=$FINISHED_AT
runtime_seconds=$SECONDS
nodes=${{SLURMD_NODENAME:-$(hostname)}}
command_b64=$(printf %s {shlex.quote(base64.b64encode(job.command.encode()).decode())})
stdout_path=/shared/slurm-${{SLURM_JOB_ID}}.out
stderr_path=/shared/slurm-${{SLURM_JOB_ID}}.err
work_dir=$WORK_DIR
EOF
}}

SECONDS=0
set +e
mkdir -p "$WORK_DIR"
printf '%s\n' {shlex.quote(job.command.strip())} > "$WORK_DIR/command.txt"
cd "$WORK_DIR" || exit 1

trap 'finalize "$?"' EXIT
trap 'finalize 143; exit 143' TERM
trap 'finalize 130; exit 130' INT

{launch_cmd}
EXIT_CODE=$?
finalize "$EXIT_CODE"
exit "$EXIT_CODE"
'''

    try:
        escaped_script = shlex.quote(script)
        run_in_master(f"mkdir -p {staging_dir} /shared/jobs && printf %s {escaped_script} > {script_path} && chmod +x {script_path}")
        result = run_in_master(f"sbatch {script_path}")

        match = re.search(r"Submitted batch job (\d+)", result)
        if not match:
            raise HTTPException(status_code=500, detail=f"Unexpected sbatch output: {result}")

        job_id = match.group(1)
        work_dir = f"/shared/jobs/{job_id}"
        run_in_master(
            f"mkdir -p {shlex.quote(work_dir)} && printf %s {shlex.quote(job.command.strip())} > {shlex.quote(work_dir + '/command.txt')}"
        )

        upsert_history_record(
            job_id,
            {
                "name": safe_job_name,
                "status": "pending",
                "user": user["name"] or user["email"] or "user",
                "owner_user_id": user["user_id"],
                "owner_email": user["email"],
                "nodes": nodelist_str or "auto",
                "runtime": "00:00:00",
                "progress": 0,
                "command": job.command.strip(),
                "partition": job.partition or "default",
                "node_count": effective_nodes,
                "ntasks": job.ntasks,
                "stdout_path": f"/shared/slurm-{job_id}.out",
                "stderr_path": f"/shared/slurm-{job_id}.err",
                "work_dir": work_dir,
                "submitted_at": utc_now(),
                "artifacts": [],
            },
        )

        return {"job_id": job_id, "status": "submitted", "message": result}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/jobs/{job_id}/logs")
def get_logs(job_id: str, user: dict = Depends(get_current_user)):
    assert_can_access_job(job_id, user)
    try:
        stdout = run_in_master(f"cat /shared/slurm-{job_id}.out 2>/dev/null || echo 'Log not yet available'")
        stderr = run_in_master(f"cat /shared/slurm-{job_id}.err 2>/dev/null || echo ''")
        history = load_history().get(job_id, {})
        return {
            "job_id": job_id,
            "stdout": stdout,
            "stderr": stderr,
            "work_dir": history.get("work_dir", f"/shared/jobs/{job_id}"),
            "stdout_path": history.get("stdout_path", f"/shared/slurm-{job_id}.out"),
            "stderr_path": history.get("stderr_path", f"/shared/slurm-{job_id}.err"),
            "artifacts": read_artifacts(job_id),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/jobs/{job_id}/artifacts")
def get_artifacts(job_id: str, user: dict = Depends(get_current_user)):
    assert_can_access_job(job_id, user)
    try:
        return {"job_id": job_id, "work_dir": f"/shared/jobs/{job_id}", "artifacts": read_artifacts(job_id)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/jobs/{job_id}/artifact-preview")
def preview_artifact(job_id: str, path: str = Query(...), user: dict = Depends(get_current_user)):
    assert_can_access_job(job_id, user)
    safe_job_id = re.sub(r"[^0-9]", "", job_id)
    rel_path = path.strip().lstrip("/")
    if not safe_job_id or not rel_path or ".." in rel_path:
        raise HTTPException(status_code=400, detail="Invalid path")

    full_path = f"/shared/jobs/{safe_job_id}/{rel_path}"
    try:
        content = run_in_master(f"head -c 200000 {shlex.quote(full_path)}")
        return {"job_id": safe_job_id, "path": full_path, "content": content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str, user: dict = Depends(get_current_user)):
    assert_can_access_job(job_id, user)
    try:
        run_in_master(f"scancel {job_id}")
        upsert_history_record(
            job_id,
            {
                "status": "failed",
                "progress": 0,
                "finished_at": utc_now(),
                "exit_code": "cancelled",
            },
        )
        return {"job_id": job_id, "status": "cancelled"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/upload")
async def upload_file(
    file: UploadFile = File(...),
    user: dict = Depends(get_current_user),
):
    safe_name = Path(file.filename or "upload.bin").name
    file_bytes = await file.read()

    user_dir = user_dir_for(user)
    target_path = f"{user_dir}/{safe_name}"

    try:
        encoded = base64.b64encode(file_bytes).decode()
        cmd = (
            f"mkdir -p {shlex.quote(user_dir)} && "
            f"echo '{encoded}' | base64 -d > {shlex.quote(target_path)} && "
            f"chmod 755 {shlex.quote(target_path)}"
        )
        run_in_master(cmd)
        return {
            "filename": safe_name,
            "path": target_path,
            "size": len(file_bytes),
            "command_hint": guess_command_hint(target_path, safe_name),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/files")
def list_files(user: dict = Depends(get_current_user)):
    user_dir = user_dir_for(user)
    try:
        # Ensure the directory exists even on first visit, then list it.
        raw = run_in_master(
            f"mkdir -p {shlex.quote(user_dir)} && "
            f"find {shlex.quote(user_dir)} -maxdepth 1 -type f "
            f"-printf '%f|%s|%TY-%Tm-%Td %TH:%TM\\n' | sort"
        )
        files = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split("|")
            if len(parts) < 3:
                continue
            name, size_str, modified = parts[:3]
            try:
                size = int(size_str)
            except ValueError:
                size = 0
            files.append(
                {
                    "name": name,
                    "path": f"{user_dir}/{name}",
                    "size": size,
                    "modified": modified,
                }
            )
        return {"files": files}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/files/{filename}")
def delete_file(filename: str, user: dict = Depends(get_current_user)):
    safe_name = Path(filename).name
    user_dir = user_dir_for(user)
    target_path = f"{user_dir}/{safe_name}"
    try:
        run_in_master(f"rm -f {shlex.quote(target_path)}")
        return {"deleted": safe_name}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── chat ──────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str
    session_id: str


@app.post("/api/chat")
def chat(req: ChatRequest):
    from chatbot.rag import answer
    from chatbot.history import save_message, get_history

    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question is required")

    history = get_history(req.session_id)
    prior = [{"role": m["role"], "content": m["content"]} for m in history]

    try:
        result = answer(req.question, prior)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))

    save_message(req.session_id, "user", req.question)
    save_message(req.session_id, "assistant", result)
    return {"answer": result}


@app.get("/api/chat/history")
def chat_history(session_id: str = Query(...)):
    from chatbot.history import get_history
    return {"history": get_history(session_id)}


@app.delete("/api/chat/history")
def chat_clear(session_id: str = Query(...)):
    from chatbot.history import clear_history
    clear_history(session_id)
    return {"cleared": True}


@app.post("/api/chat/ingest")
def chat_ingest():
    from chatbot.ingest import build_index
    from chatbot.rag import reset_index
    try:
        build_index()
        reset_index()
        return {"status": "ok"}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))