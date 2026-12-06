# GPU Kernel Workshop (Triton on MI50) — Design

**Date:** 2026-12-05 · **Status:** approved in chat · **Target:** `student-lab/student-gpu-box` pod in LXC 109

## Intent
A hands-on intro to GPU kernel writing for ~30 uni students whose programming
experience is roughly "Python with if/else". They SSH in over Tailscale, run a
matmul on an MI50, then fill in their own GPU kernels. The instructor (Ray) also
needs a guide to learn the material and teach it.

## Goals
- Zero-friction entry: `ssh student@student-gpu` (one shared account, students join the tailnet via invite).
- Students *fill in blanks* in small, heavily commented Python files — never start from empty.
- Visuals that make the execution model visible, directly in the SSH terminal.
- Handles 30 concurrent students; re-runnable stress test to check before the event.
- Instructor guide: concepts in plain language, run-of-show, troubleshooting.

## Non-goals
HIP C++, Jupyter notebooks, grading/autograding, per-student Linux accounts.

## Anti-goals
- Students blocked by tooling (scp, venvs, git, editor setup) instead of learning kernels.
- One student's edits clobbering another's.
- All 30 piling onto one GPU (observed in the 2026-12-05 stress test: everything ran on GPU 3).

## Approaches considered
| Approach | Trade-off | Decision |
|---|---|---|
| **Triton (Python kernels)** | Closest to students' Python; hides some low-level detail | **Chosen** |
| HIP C++ | Real CUDA-style code; compile step + C++ too steep | Rejected |
| Both | More to teach in limited time | Rejected |

Visuals: terminal rendering (`rich`, `plotext`) chosen over matplotlib windows/PNG-only,
because plain SSH can't show windows and scp is a skill hurdle. matplotlib PNGs are also
saved to `plots/` as an optional extra.

Accounts: one shared `student` account (user's call). Collisions avoided by a
login prompt for a name → personal workspace `~/labs/<name>/`.

## Design
### Login flow (`/home/student/.bashrc` hook, interactive shells only)
1. Prompt `Your name? >` (sanitised to `[a-z0-9_-]`, max 20 chars).
2. If `~/labs/<name>` doesn't exist, copy pristine labs from `/opt/gpu-workshop/labs`.
3. `cd ~/labs/<name>`; export `HIP_VISIBLE_DEVICES=<hash(name) mod 4>` and a per-name
   `TRITON_CACHE_DIR=~/labs/<name>/.triton` (avoid cache races).
4. Print a short banner: which GPU, which files, `python3 00_hello_gpu.py` to start.

### Lab files (`/opt/gpu-workshop/labs`)
| File | Teaches | Visual |
|---|---|---|
| `00_hello_gpu.py` | GPU exists; CPU vs GPU matmul timing | bar chart CPU vs GPU |
| `01_vector_add.py` | first kernel: `program_id`, `BLOCK`, offsets, mask | strip of chunks coloured by program; out-of-bounds region shown |
| `02_matmul.py` | tiled matmul, `tl.dot`, K loop, check vs PyTorch | tile grid coloured by program; one tile walking along K |
| `03_race.py` | tile sizes vs performance | live TFLOPS bar chart vs PyTorch |
| `viz.py` | shared drawing helpers (students don't edit) | — |
| `solutions/` | completed versions of 01–03 | — |

TODO blanks are marked `# TODO(n)` with a hint line above. Every script checks
correctness against PyTorch and prints a clear PASS/FAIL + hint on failure.

### Instructor guide (`/opt/gpu-workshop/INSTRUCTOR_GUIDE.md`, also in gemini-ops)
Concepts (GPU vs CPU, programs/blocks, memory, tiling), walkthrough of each lab with
expected output, run-of-show (~2 h), student onboarding (tailnet invite → ssh),
common errors and fixes, pre-flight checklist.

### Ops
- Lab content source of truth: `~/gemini-ops/gpu-workshop/`; delivered into the pod via a
  ConfigMap-free path: copied by entrypoint from a hostPath/volume, or `kubectl cp` +
  entrypoint install step (builder's call; must survive pod restart).
- Install `matplotlib` + `plotext` system-wide in the pod (entrypoint, idempotent).
- `stress_test.sh`: launches N (default 30) simulated logins with distinct names, each
  running the solution scripts; reports pass count, per-GPU spread, and timings.
- Back up manifest + entrypoint to `~/gemini-ops/configs/` before change; one pod restart.

### Security (checked live 2026-12-05 as `student`)
Blocked: router, Proxmox UI, BMC, k8s API, other pods/services, Tailscale IPs, metadata IP.
Open: DNS (CoreDNS) and public internet (pip/GitHub). No sudo; student = uid 1001.
Hardening to apply in this work:
- Add `100.64.0.0/10` (Tailscale CGNAT) and `169.254.0.0/16` to the NetworkPolicy `except` list (currently blocked only incidentally).
- Try removing `privileged: true` (keep `/dev/kfd` + `/dev/dri` mounts, video/render groups); keep it only if GPU access breaks, and record the result. Privileged + any in-pod root escalation = access to host devices; LXC 109 is itself privileged.
- Accepted risk (user's choice of one shared account): students can see/kill each other's processes and read each other's `~/labs/<name>` files.

## Left to the builder
Exact delivery mechanism of lab files into the pod; visual styling; wording of hints.

## Addendum 2026-12-06: Jupyter notebooks via VS Code Remote-SSH (approved)
- Students connect with VS Code **Remote-SSH** to `student@student-gpu` (not "Remote Tunnels"). Flow: open VS Code terminal → existing name prompt creates `~/labs/<name>` → File ▸ Open Folder `~/labs/<name>` → open `0X_*.ipynb`.
- Notebooks `labs/00_hello_gpu.ipynb … 03_race.ipynb` are the primary path; the `.py` labs stay as the terminal-only fallback. Same TODOs/hints/PASS-FAIL; plots are inline matplotlib.
- First cell calls `viz.notebook_setup()` which pins the GPU from the workspace folder name with the same cksum formula as the login hook (VS Code kernels don't inherit the hook's env), sets TRITON_CACHE_DIR, and must run before `import torch`.
- Students work in **pairs** (~15 live kernels). Measured: one kernel with torch on GPU ≈ 1.8 GB RSS; host 62 GB with ~31 GB in use → 30 solo kernels would risk OOM. Guide tells students to restart/shutdown the kernel between labs.
- Pod: add `ipykernel` (+ `nbclient` for automated notebook tests) to the background pip install.
- Re-run stress test with 15 persistent notebook-style kernels; report RAM headroom.
