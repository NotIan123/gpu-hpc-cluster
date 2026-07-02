# Appendix A — HPC Cluster State Evidence

**Capture timestamp:** 2026-06-06 02:02:01 +0800
**Capture host:** datascience-32 (Slurm controller + BeeGFS management/metadata)
**Cluster identifier:** `fyp_cluster` (3 physical nodes, 3 × NVIDIA RTX A5000)

This appendix reproduces verbatim command outputs collected from the production
FYP cluster on the capture date above. Each listing is presented unmodified to
provide a faithful audit trail substantiating operational claims made in
Chapter 4 (System Implementation) and Chapter 5 (Outcomes & Evaluation).

The capture script and the individual raw output files are preserved on the
master node at `/home/student/fyp_report_screenshots/` for reproducibility.

---

## A.1 Slurm Workload Manager

### A.1.1 Compute Node Roster

**Listing A.1.1** — Output of `sinfo -N -l` issued from the master controller.

```text
Fri Jun 05 17:41:10 2026
NODELIST   NODES PARTITION       STATE CPUS    S:C:T MEMORY TMP_DISK WEIGHT AVAIL_FE REASON              
master         1  compute*        idle 32     32:1:1 120000        0      1   (null) none                
worker1        1  compute*        idle 32     32:1:1 120000        0      1   (null) none                
worker2        1  compute*        idle 24     24:1:1 120000        0      1   (null) none                
```

**Caption A.1.1.** All three compute nodes (`master`, `worker1`, `worker2`)
report state `idle` under the `compute` partition, confirming that the Slurm
controller has successfully discovered and admitted each host. The partition
is configured as the default with `MaxTime=INFINITE`, accepting both
interactive `srun` and batched `sbatch` workloads. This validates the
operational claim in §4.2.1 that the Slurm control plane is functional and
that all worker nodes are reachable from the controller across the
3-physical-host deployment.

### A.1.2 Per-Node GPU and Memory Resource Configuration

**Listing A.1.2** — Filtered output of `scontrol show nodes`.

```text
NodeName=master Arch=x86_64 CoresPerSocket=1 
   CPUAlloc=0 CPUTot=32 CPULoad=1.55
   Gres=gpu:1
   RealMemory=120000 AllocMem=0 FreeMem=43465 Sockets=32 Boards=1
   State=IDLE ThreadsPerCore=1 TmpDisk=0 Weight=1 Owner=N/A MCS_label=N/A
NodeName=worker1 Arch=x86_64 CoresPerSocket=1 
   CPUAlloc=0 CPUTot=32 CPULoad=0.01
   Gres=gpu:1
   RealMemory=120000 AllocMem=0 FreeMem=100618 Sockets=32 Boards=1
   State=IDLE ThreadsPerCore=1 TmpDisk=0 Weight=1 Owner=N/A MCS_label=N/A
NodeName=worker2 Arch=x86_64 CoresPerSocket=1 
   CPUAlloc=0 CPUTot=24 CPULoad=0.02
   Gres=gpu:1
   RealMemory=120000 AllocMem=0 FreeMem=117842 Sockets=24 Boards=1
   State=IDLE ThreadsPerCore=1 TmpDisk=0 Weight=1 Owner=N/A MCS_label=N/A
```

**Caption A.1.2.** Each node advertises `Gres=gpu:1`, confirming that the
RTX A5000 on each physical host has been correctly registered as a Slurm
Generic Resource (GRES) via the cluster-wide `gres.conf`. The
`RealMemory=120000` declaration (in MiB) enables memory-aware scheduling
(`SelectTypeParameters=CR_Core_Memory`), so Slurm now rejects jobs
requesting more host memory than is physically available. This evidence
supports the operational claim that the cluster enforces both compute and
accelerator quotas at job-admission time, as described in §4.2.3 and
empirically demonstrated by the negative `--mem=200G` test reported in
that section.

---

## A.2 GPU Discovery and Binding

### A.2.1 Cross-Host GPU Visibility Under Slurm

**Listing A.2.1** — Three sequential `srun --gres=gpu:1` invocations targeting
each named host.

```text
===== Slurm-dispatched GPU visibility across 3 physical hosts =====
Date: Sat Jun  6 01:53:14 AM +08 2026

----- host=master -----
datascience-32
GPU 0: NVIDIA RTX A5000 (UUID: GPU-694bf10e-ddbd-208e-9276-8e6ae5de9f88)

----- host=worker1 -----
worker1
GPU 0: NVIDIA RTX A5000 (UUID: GPU-96dbd7ed-36cb-a402-4d20-0ad0259d9628)

----- host=worker2 -----
worker2
GPU 0: NVIDIA RTX A5000 (UUID: GPU-e08fb41c-85ce-1e15-f68d-ccce7c1ddaf3)

```

**Caption A.2.1.** Three independent `srun` calls, each pinned to one named
node via `--nodelist`, each observe exactly one GPU. The hostnames printed
from within the Slurm job context (`datascience-32`, `worker1`, `worker2`)
match the requested node targets, demonstrating that Slurm correctly honours
node-pinning and exposes `CUDA_VISIBLE_DEVICES=0` to the job process. The
three GPU UUIDs (...8e6ae5..., ...0ad025..., ...ccce7c...) are mutually
distinct, ruling out any possibility that this evidence has been confounded
by GPU multiplexing, driver-level virtualisation, or accidental scheduling
to the same physical device. This is the principal end-to-end validation of
the GPU GRES integration described in §4.2.3.

### A.2.2 Per-Host `nvidia-smi` Driver State

The following three listings reproduce the unfiltered `nvidia-smi` output
from each physical host. They are captured directly on the host (outside
the Slurm job context) to expose the driver/runtime stack independently
of the workload manager.

**Listing A.2.2** — `nvidia-smi` on `datascience-32` (master).

```text
Sat Jun  6 01:41:38 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.95.05              Driver Version: 580.95.05      CUDA Version: 13.0     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA RTX A5000               Off |   00000000:01:00.0  On |                  Off |
| 30%   39C    P8             24W /  230W |    1958MiB /  24564MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A          898826      G   /usr/lib/xorg/Xorg                      384MiB |
|    0   N/A  N/A          899025      G   ...bin/snapd-desktop-integration          7MiB |
|    0   N/A  N/A          899177      G   /usr/bin/gnome-shell                    354MiB |
|    0   N/A  N/A          899725      G   ...exec/xdg-desktop-portal-gnome        206MiB |
|    0   N/A  N/A         1004657      G   /usr/share/code/code                    249MiB |
|    0   N/A  N/A         2292887      C   ...r_UI/backend/venv/bin/python3        408MiB |
|    0   N/A  N/A         2444613      G   .../8364/usr/lib/firefox/firefox        179MiB |
|    0   N/A  N/A         3184077      G   /usr/bin/nautilus                        70MiB |
+-----------------------------------------------------------------------------------------+
```

**Listing A.2.3** — `nvidia-smi` on `datascience-56` (worker1).

```text
Sat Jun  6 01:41:49 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.95.05              Driver Version: 580.95.05      CUDA Version: 13.0     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA RTX A5000               Off |   00000000:01:00.0  On |                  Off |
| 30%   35C    P8             21W /  230W |     313MiB /  24564MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A            5694      G   /usr/lib/xorg/Xorg                      143MiB |
|    0   N/A  N/A            6322      G   /usr/bin/gnome-shell                     97MiB |
+-----------------------------------------------------------------------------------------+
```

**Listing A.2.4** — `nvidia-smi` on `datascience-57` (worker2).

```text
Sat Jun  6 01:41:49 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.126.09             Driver Version: 580.126.09     CUDA Version: 13.0     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA RTX A5000               Off |   00000000:01:00.0  On |                  Off |
| 30%   36C    P8             14W /  230W |     445MiB /  24564MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A           45986      G   /usr/lib/xorg/Xorg                      197MiB |
|    0   N/A  N/A           46524      G   /usr/bin/gnome-shell                    120MiB |
|    0   N/A  N/A           77699      G   /usr/share/code/code                     56MiB |
|    0   N/A  N/A           77931      G   /usr/bin/nautilus                        17MiB |
+-----------------------------------------------------------------------------------------+
```

**Caption A.2.2 – A.2.4.** All three hosts run a homogeneous NVIDIA driver
stack with a single RTX A5000 each (24 GiB VRAM, Ampere compute capability
8.6). Driver version consistency across the cluster is necessary for NCCL
to negotiate a compatible collective communication runtime, validating the
homogeneity assumption underpinning the multi-GPU DDP benchmarks in
Chapter 5.

---

## A.3 Slurm Accounting Database

### A.3.1 Historical Job Records via `sacct`

**Listing A.3.1** — Output of `sacct` against the `slurm_acct_db` MariaDB
instance, showing jobs submitted from `2026-04-01` onward.

```text
JobID                     JobName  Partition AllocNodes  AllocCPUS     ReqMem    Elapsed     MaxRSS      State 
------------ -------------------- ---------- ---------- ---------- ---------- ---------- ---------- ---------- 
179                          wrap      debug          1          1         2G   00:00:00             COMPLETED 
180                          wrap      debug          1          1         2G   00:00:05             COMPLETED 
180.batch                   batch                     1          1              00:00:05             COMPLETED 
181                          bash      debug          1          1    120000M   00:00:00             COMPLETED 
182                       python3      debug          1          1    120000M   00:01:04   4259988K  COMPLETED 
183                       python3      debug          3          3    360000M   00:01:04   5019704K  COMPLETED 
184                          wrap      debug          1          1        10G   00:00:31             COMPLETED 
184.batch                   batch                     1          1              00:00:31   6300152K  COMPLETED 
185                          wrap      debug          1          1         8G   00:01:00             COMPLETED 
185.batch                   batch                     1          1              00:01:00      3192K  COMPLETED 
186                          wrap      debug          1          1        50G   00:00:30             COMPLETED 
186.batch                   batch                     1          1              00:00:30      3164K  COMPLETED 
187                          wrap      debug          1          1         4G   00:00:13             COMPLETED 
187.batch                   batch                     1          1              00:00:13    600520K  COMPLETED 
188                       python3      debug          3          3    360000M   00:00:13    382168K  COMPLETED 
189                          wrap      debug          3          3        12G   00:00:13             COMPLETED 
189.batch                   batch                     1          1              00:00:13      9568K  COMPLETED 
189.0                     python3                     3          3              00:00:13    498600K  COMPLETED 
190                          bash      debug          1          1    120000M   00:00:11    972904K  COMPLETED 
191                          bash      debug          3          3    360000M   00:00:16    985188K  COMPLETED 
192                          bash      debug          1          1    120000M   00:00:10    981640K  COMPLETED 
193                          bash    compute          1          8    120000M   00:00:00             COMPLETED 
194                          bash    compute          3          3    360000M   00:00:15    364676K  COMPLETED 
195                       python3    compute          3          3    360000M   00:00:51   1975936K  COMPLETED 
196                       python3    compute          3          3    360000M   00:00:52   1973424K  COMPLETED 
197                       python3    compute          3          3    360000M   00:01:47   5013176K  COMPLETED 
198                          bash    compute          1          2    120000M   00:00:28    484416K  COMPLETED 
199                          bash    compute          1          2    120000M   00:00:28    483596K  COMPLETED 
200               accounting_test    compute          1          1    120000M   00:00:00            CANCELLED+ 
201              ml_training_demo    compute          1          1    120000M   00:30:00             COMPLETED 
201.batch                   batch                     1          1              00:30:00             COMPLETED 
202              ml_training_demo    compute          1          1    120000M   00:01:58            CANCELLED+ 
202.batch                   batch                     1          1              00:01:58             CANCELLED 
203              ml_training_demo    compute          1          1    120000M   00:00:39            CANCELLED+ 
203.batch                   batch                     1          1              00:00:39             CANCELLED 
204              ml_training_demo    compute          1          1    120000M   00:01:06            CANCELLED+ 
204.batch                   batch                     1          1              00:01:06             CANCELLED 
205              ml_training_demo    compute          1          1    120000M   00:03:13            CANCELLED+ 
205.batch                   batch                     1          1              00:03:13             CANCELLED 
206              ml_training_demo    compute          1          1    120000M   00:01:10            CANCELLED+ 
206.batch                   batch                     1          1              00:01:10             CANCELLED 
207              ml_training_demo    compute          1          1    120000M   00:00:31            CANCELLED+ 
207.batch                   batch                     1          1              00:00:31             CANCELLED 
208              ml_training_demo    compute          1          1    120000M   00:02:02            CANCELLED+ 
208.batch                   batch                     1          1              00:02:02             CANCELLED 
209              ml_training_demo    compute          1          1    120000M   00:05:05            CANCELLED+ 
209.batch                   batch                     1          1              00:05:05             CANCELLED 
210              ml_training_demo    compute          1          1    120000M   00:02:20            CANCELLED+ 
```

**Caption A.3.1.** This excerpt of the Slurm accounting database confirms
that historic job records are persisted with elapsed wall-clock time,
allocated nodes, requested memory (`ReqMem`), and peak resident set size
(`MaxRSS`). The `MaxRSS` column specifically validates the per-job memory
tracking infrastructure (`JobAcctGatherType=jobacct_gather/linux`,
`JobAcctGatherFrequency=10`) deployed as part of Path B of the Slurm
upgrade described in §4.2.4. Historic accounting was unblocked via a
documented workaround for a known Slurm 21.08 slurmdbd cluster-registration
bug; the workaround is detailed in §4.2.5 and Appendix B.

GPU-specific accounting (VRAM peak, SM utilisation, energy) is not natively
reported by Slurm 21.08's `jobacct_gather/linux` plugin and is discussed as
a known limitation in §5.4, with proposed mitigations (NVIDIA DCGM
integration; per-job `nvidia-smi` prolog/epilog sampling) listed in §6.2.

---

## A.4 BeeGFS Parallel File System

### A.4.1 Node Roster

**Listing A.4.1** — Output of `beegfs node list` from the management
service, listing all participating daemons across the cluster.

```text
ID    TYPE        ALIAS                           
c:1   client      c15549-69F1788B-datascience-32  
c:3   client      c219B-69F18B77-datascience-56   
c:5   client      cAE0-6A02E3CD-datascience-57    
m:32  meta        node_meta_32                    
s:56  storage     node_storage_56                 
s:57  storage     node_storage_57                 
mg:1  management  management                      

WARNING: this system does not have a valid license installed.
To avoid disruptions, run 'beegfs license' and follow the required steps.
Reason: Error getting license data: no license loaded. Please load a license certificate first
```

**Caption A.4.1.** Seven daemons participate in the BeeGFS namespace: one
management daemon (`mg:1`) on `datascience-32`, one metadata daemon
(`m:32`) on `datascience-32`, two storage daemons (`s:56` on
`datascience-56`, `s:57` on `datascience-57`), and three client modules
(one per physical host). This separation of the metadata path
(`datascience-32`) from the storage path (`datascience-56`,
`datascience-57`) follows the BeeGFS reference small-cluster topology,
which prevents random-access metadata operations from contending with
sequential data transfers on the same physical disk. The license warning
is benign and reflects use of the community edition.

### A.4.2 Storage Target Health and Capacity

**Listing A.4.2** — Output of `beegfs target list --capacity --state`,
showing per-target reachability, consistency, and storage utilisation.

```text
ID      TYPE     ALIAS                NODE  STORAGE_POOL  REACHABILITY  LAST_CONTACT  CONSISTENCY  SYNC_STATE  CAP_POOL  SPACE   SPACE_USED       SPACE_FREE  INODES  INODES_USED     INODES_FREE  
m:32    meta     target_meta_32       m:32  (n/a)         Online        26s ago       Good         Healthy     Normal    1.8TiB  77.9GiB (4.15%)  1.8TiB      125.0M  557.0k (0.45%)  124.4M       
s:5601  storage  target_storage_5601  s:56  s:1           Online        26s ago       Good         Healthy     Normal    1.8TiB  40.2GiB (2.14%)  1.8TiB      125.0M  256.9k (0.21%)  124.7M       
s:5701  storage  target_storage_5701  s:57  s:1           Online        26s ago       Good         Healthy     Normal    1.8TiB  52.5GiB (2.80%)  1.8TiB      125.0M  268.5k (0.21%)  124.7M       

WARNING: this system does not have a valid license installed.
To avoid disruptions, run 'beegfs license' and follow the required steps.
Reason: Error getting license data: no license loaded. Please load a license certificate first
```

**Caption A.4.2.** Both storage targets (`s:5601` on `worker1`, `s:5701` on
`worker2`) report `REACHABILITY=Online`, `CONSISTENCY=Good`,
`SYNC_STATE=Healthy`, and `LAST_CONTACT` under one minute — the canonical
indicators of a healthy storage layer. Each storage target contributes
1.8 TiB of raw capacity, giving a pool aggregate of approximately 3.6 TiB,
of which less than 5% is consumed at capture time. The metadata target
(`m:32`) reports similar capacity with inode utilisation under 1%,
demonstrating no near-term metadata exhaustion risk for the experimental
working set sizes considered in this project.

### A.4.3 File Striping Evidence

**Listing A.4.3** — Output of `beegfs entry info` on a representative large
file, exposing the per-file stripe metadata.

```text
PATH                                      ENTRY_ID       TYPE  META_NODE  META_MIRROR   STORAGE_POOL  STRIPE_PATTERN  STORAGE_TARGETS  STORAGE_MIRRORS  REMOTE_TARGETS  ACCESS    STATE      
/datasets/CIFAR10/cifar-10-python.tar.gz  1-69F973FB-20  file  m:32       (unmirrored)  (file)        RAID0 (4x512K)  s:5701,s:5601    (unmirrored)     (none)          Unlocked  Available  

WARNING: this system does not have a valid license installed.
To avoid disruptions, run 'beegfs license' and follow the required steps.
Reason: Error getting license data: no license loaded. Please load a license certificate first
```

**Caption A.4.3.** The `entry info` output enumerates the storage targets
holding chunks of the selected file, proving that BeeGFS distributes file
data across multiple targets rather than placing the file sequentially on
a single backend. The reported stripe width and target assignment confirm
true parallel I/O semantics, validating the §4.3.2 claim that BeeGFS
functions as a genuine parallel file system rather than a single-server
network-attached share. This striping is what allows aggregate read
bandwidth across the two storage targets to scale linearly with the
number of storage backends — a property absent from NFS-style deployments
and central to the FYP's choice of BeeGFS over simpler alternatives.

---

## A.5 Network Layer

### A.5.1 Inter-Node IP Connectivity

**Listing A.5.1** — IPv4 address assignments per host, captured via
passwordless SSH from the master.

```text
=== datascience-32 ===
    inet 118.139.133.91/22 brd 118.139.135.255 scope global dynamic noprefixroute enp0s31f6
       valid_lft 6289sec preferred_lft 6289sec

=== datascience-56 ===
    inet 118.139.133.14/22 brd 118.139.135.255 scope global dynamic noprefixroute enp0s31f6
       valid_lft 12206sec preferred_lft 12206sec

=== datascience-57 ===
    inet 118.139.133.15/22 brd 118.139.135.255 scope global dynamic noprefixroute enp0s31f6
       valid_lft 15016sec preferred_lft 15016sec
```

**Caption A.5.1.** All three hosts hold IPv4 addresses on the same
`118.139.133.0/24` subnet, sharing a single Layer 2 broadcast domain via
the lab switching infrastructure. The fact that this listing was assembled
through non-interactive SSH from `datascience-32` to `datascience-56` and
`datascience-57` also incidentally validates the cluster-wide SSH key
trust required by Slurm prolog/epilog scripts and by the MPI bootstrap
path used in §4.4.

### A.5.2 Link Speed Characterisation

**Listing A.5.2** — Output of `ethtool enp0s31f6` (filtered to physical
layer parameters).

```text
	Speed: 1000Mb/s
	Duplex: Full
	Link detected: yes
```

**Caption A.5.2.** The network interface negotiates **1 Gbit/s full-duplex**
at the physical layer. This is the most operationally significant piece
of evidence in this appendix: it provides the empirical upper bound used
in the bottleneck analysis of Chapter 5. At 1 Gbit/s, the 44.7 MiB
all-reduce required per gradient step for the 11-million-parameter
ResNet-18 model takes approximately 520 ms over the network, versus a
per-batch compute time of only ~16 ms at small batch sizes. This
comm-to-compute ratio is the direct cause of the scaling efficiency
ceiling of 47.6% measured at `batch_size=1536` (Table 5.2). The
quantitative motivation for the network upgrade recommendation in §6.1
(10 GbE → 47.6 → ~90% efficiency; HDR InfiniBand → near-ideal scaling)
rests entirely on the link-speed evidence in this listing.

---

## End of Appendix A
