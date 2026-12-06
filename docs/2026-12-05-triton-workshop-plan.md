# GPU Kernel Workshop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the existing `student-gpu-box` pod into a ready-to-teach Triton workshop for ~30 concurrent students on one shared SSH account.

**Architecture:** Lab content lives in `~/gemini-ops/gpu-workshop/` (source of truth), is shipped into the pod as a ConfigMap `gpu-workshop-labs`, and installed by the existing entrypoint into `/opt/gpu-workshop/`. A `/etc/profile.d/zz-workshop.sh` login hook asks for a name, creates `~/labs/<name>/`, and pins a GPU.

**Tech Stack:** Python 3.12, PyTorch 2.13 (ROCm, gfx906), Triton 3.8, `rich` (installed), `plotext` + `matplotlib` (to install), k3s v1.36.5, bash.

**Spec:** `~/gemini-ops/gpu-workshop/docs/2026-12-05-triton-workshop-design.md`

## Global Constraints
- One shared account `student` (uid 1001, groups video/render); no new Linux users; no sudo.
- Entry: `ssh student@student-gpu` over Tailscale (existing; do not change port/forwarding).
- Students edit only `0X_*.py` in `~/labs/<name>/`; `viz.py` and `solutions/` are provided.
- Every lab prints `PASS` or `FAIL` + one-line hint; never a raw traceback for an unfilled TODO.
- Matrix sizes must keep per-student VRAM < 300 MB (30 students share 4 GPUs with vLLM).
- Back up manifest to `~/gemini-ops/configs/` before any apply. Manifest in LXC: `/root/k8s/shared-gpu-student-box.yaml`.
- kubectl: `sudo pct exec 109 -- /usr/local/bin/kubectl ...`. `~/gemini-ops` is not a git repo → no commits; log in `troubleshooting/` instead.
- Local tool-output files may become root-owned (concurrent Claude sessions); pipe output, avoid temp files.

## Review Focus
1. Student runs a lab before filling TODOs → must print `FAIL: TODO(n) not filled in` hint, not a traceback. (Task 1 test: run each skeleton, grep `FAIL`, assert no `Traceback`.)
2. Name with spaces/caps/emoji/empty → sanitised to `[a-z0-9_-]{1,20}`, empty re-prompts. (Task 2 test.)
3. Non-interactive SSH (`ssh student@… cmd`, scp) must not hang on the name prompt. (Task 2 test: `bash -lc true </dev/null` returns immediately.)
4. Narrow terminal (80 cols) / Windows Terminal → visuals still readable, no wrapping garbage. (Task 1: render at `COLUMNS=80`.)
5. 30 students compile at once → first run takes ~5–8 s; labs print "compiling your kernel…" before the first launch so nobody thinks it hung. (Task 1 test: grep message.)

---

### Task 1: Lab files + visuals

**Files:**
- Create: `~/gemini-ops/gpu-workshop/labs/{viz.py,00_hello_gpu.py,01_vector_add.py,02_matmul.py,03_race.py}`
- Create: `~/gemini-ops/gpu-workshop/labs/solutions/{01_vector_add.py,02_matmul.py,03_race.py}`
- Test: `~/gemini-ops/gpu-workshop/tests/check_labs.sh`

**Interfaces (viz.py):**
- `banner(title: str) -> None`
- `bar_chart(labels: list[str], values: list[float], unit: str, title: str) -> None` (plotext, falls back to rich bars)
- `chunk_strip(n: int, block: int, highlight: int | None = None) -> None` — array split into programs, OOB tail in red
- `tile_grid(M: int, N: int, BM: int, BN: int, focus: tuple[int,int] | None = None) -> None`
- `k_walk(K: int, BK: int, focus: tuple[int,int]) -> None` — animate one tile's K loop (≤ 2 s total)
- `save_png(fig_name: str, kind: str, **data) -> str | None` — matplotlib to `./plots/`, returns path or None if matplotlib missing
- `check(got, want, atol, rtol, hint: str) -> bool` — prints PASS/FAIL+max error+hint
- `todo_guard(fn) ` decorator/ctx: catches NameError/ValueError/CompilationError from unfilled `...`/`None` and prints `FAIL: TODO not filled in — look for TODO(n)`
- `timeit(fn, iters=20) -> float` seconds, with warmup + `torch.cuda.synchronize()`

Lab specifics (sizes are spec-pinned):
- 00: N=2048 fp32 CPU vs GPU matmul, bar chart, prints GPU name + `HIP_VISIBLE_DEVICES`.
- 01: n=10_000 (not a multiple of BLOCK=1024 → mask matters); TODO(1) offsets, TODO(2) mask, TODO(3) grid. Shows `chunk_strip`.
- 02: M=N=K=1024, BM=BN=64, BK=32; TODO(1) row/col offsets, TODO(2) the K loop loads, TODO(3) `tl.dot` accumulate. Shows `tile_grid`, `k_walk`; checks vs `A @ B` atol=1e-2 rtol=1e-2.
- 03: imports kernel from student's `02_matmul.py` (fallback to solution with a notice); tries BM/BN ∈ {16,32,64,128}, BK ∈ {16,32}, S=2048; live bar chart vs PyTorch; TODO: student picks their own config list.

- [ ] **Step 1: Write `tests/check_labs.sh`** — for each lab: copy to temp dir in pod, run skeleton → assert output contains `FAIL` or (lab 00) `PASS`, and no `Traceback`; run solution → assert `PASS`; run with `COLUMNS=80`; assert lab 01–03 print `compiling`.
- [ ] **Step 2: Run it → fails** (no files yet).
- [ ] **Step 3: Write `viz.py`, labs, solutions** to the interfaces above.
- [ ] **Step 4: Run `check_labs.sh` in pod (after Task 2 install or via `kubectl cp` to /tmp) → all PASS.**

### Task 2: Pod integration (ConfigMap, entrypoint, login hook, hardening)

**Files:**
- Backup: `~/gemini-ops/configs/2026-12-05_shared-gpu-student-box.yaml` (copy of live manifest)
- Modify: `/root/k8s/shared-gpu-student-box.yaml` in LXC 109 (entrypoint, volumes, NetworkPolicy)
- Create: `~/gemini-ops/gpu-workshop/pod/zz-workshop.sh`, `~/gemini-ops/gpu-workshop/deploy.sh`

**Interfaces:**
- ConfigMap `gpu-workshop-labs` (ns `student-lab`), keys flattened: `viz.py`, `00_…py`…, `sol__01_vector_add.py` …, `zz-workshop.sh`, `INSTRUCTOR_GUIDE.md`. Mounted read-only at `/workshop-src`.
- Entrypoint additions (idempotent): `pip install plotext matplotlib` (system, quiet, `|| true`); copy `/workshop-src` → `/opt/gpu-workshop/labs` (un-flatten `sol__*` into `solutions/`), install hook to `/etc/profile.d/zz-workshop.sh`, `chmod -R a+rX /opt/gpu-workshop`.
- `zz-workshop.sh`: only if `$USER=student` and `[ -t 0 ]` and `$WORKSHOP_NAME` unset; prompt `Your name? > `; sanitise; `cp -rn /opt/gpu-workshop/labs/. ~/labs/$NAME/`; export `WORKSHOP_NAME`, `HIP_VISIBLE_DEVICES=$(( cksum(name) % 4 ))`, `TRITON_CACHE_DIR=~/labs/$NAME/.triton`, `MPLBACKEND=Agg`; `cd`; print banner.
- `deploy.sh`: recreates the ConfigMap from `labs/`+`pod/`+guide (`kubectl create configmap … --dry-run=client -o yaml | kubectl apply -f -`), then `kubectl rollout restart` + `rollout status`.
- NetworkPolicy `except` adds `100.64.0.0/10`, `169.254.0.0/16`.
- Privileged experiment: set `privileged: false`; if `torch.cuda.device_count()` ≠ 4 as student, revert to `true` and record.

- [ ] **Step 1: Back up live manifest + `kubectl get deploy -o yaml` to `~/gemini-ops/configs/`.**
- [ ] **Step 2: Hook tests (run in pod after deploy):** `printf 'Sarah Lee!\n' | script -qc 'su - student' ` → lands in `~/labs/sarahlee`; `su - student -c true </dev/null` returns < 2 s with no prompt; empty name re-prompts; two names map to GPUs via cksum and `HIP_VISIBLE_DEVICES` is a single digit.
- [ ] **Step 3: Write hook, entrypoint changes, deploy.sh; apply; wait rollout.**
- [ ] **Step 4: Run hook tests + `check_labs.sh` → PASS.** Re-run network probe from the 2026-12-05 session → same blocked/open table, plus `100.64.x` blocked.
- [ ] **Step 5: Privileged experiment; record outcome.**

### Task 3: Stress test

**Files:** Create `~/gemini-ops/gpu-workshop/stress_test.sh`

**Interface:** `stress_test.sh [N=30]` — runs in LXC via kubectl exec; launches N background `su - student` sessions with `WORKSHOP_NAME=stress$i`, each runs solutions 01→02 in a fresh `~/labs/stress$i`; samples `rocm-smi` every 10 s; prints: passes/N, per-GPU count, min/median/max wall time, peak VRAM% per GPU; cleans up `~/labs/stress*`.

- [ ] **Step 1: Run with N=30 → expect 30/30 PASS, each GPU 6–9 students, no GPU >90% VRAM.**
- [ ] **Step 2: Record numbers for the guide.**

### Task 4: Instructor guide

**Files:** Create `~/gemini-ops/gpu-workshop/INSTRUCTOR_GUIDE.md` (also shipped to `/opt/gpu-workshop/` via ConfigMap)

Sections: 1) concepts in plain words (CPU vs GPU, kernel, program/block, memory, why tiling) with ASCII pictures; 2) self-study path for the instructor (do labs in order, what to notice); 3) per-lab teaching notes: goal, each TODO's answer, expected output, common mistakes; 4) ~2 h run-of-show; 5) student onboarding slide text (Tailscale invite → `ssh student@student-gpu` → type name); 6) troubleshooting table; 7) day-before checklist (stress_test.sh, rocm-smi, vLLM asleep).

- [ ] **Step 1: Write guide using real outputs from Tasks 1–3.**
- [ ] **Step 2: Redeploy ConfigMap; confirm `/opt/gpu-workshop/INSTRUCTOR_GUIDE.md` exists in pod.**

### Task 5: Log
- [ ] Write `~/gemini-ops/troubleshooting/2026-12-05_gpu_workshop_triton_labs.md` (what changed, backups, privileged result, stress numbers, root-owned temp-file issue). Update the 2026-11-01 log with a pointer.
