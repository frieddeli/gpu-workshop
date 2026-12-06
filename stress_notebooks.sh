#!/usr/bin/env bash
# stress_notebooks.sh [N=15] -- simulate N student pairs, each with ONE long-lived Jupyter kernel
# (as in VS Code: the kernel stays alive after cells run). Runs on the Proxmox host; drives the pod via
# `pct exec 109 ... kubectl exec`.
# Each student: su - student (real login hook) -> one ipykernel (cwd ~/labs/<name>/solutions) runs every
# code cell of solutions/01_vector_add, 02_matmul, 03_race .ipynb in the SAME kernel, then stays idle
# until ALL students are done, then shuts down.
# Prints: passes/N, per-GPU count, wall min/median/max, peak kernel RSS max/median, peak pod memory
# (cgroup memory.current, plus anon) vs the 48Gi cap, host-LXC free memory, peak VRAM% per GPU.
# Exit 0 only if all N pass and peak pod memory < 80% of 48Gi.
set -euo pipefail

N=${1:-15}
[[ $N =~ ^[0-9]+$ ]] && [ "$N" -ge 1 ] || { echo "usage: $0 [N=15]" >&2; exit 2; }
TIMEOUT=${STRESS_TIMEOUT:-1500}
CAP=51539607552                       # 48Gi pod memory limit
D=/tmp/nbstress-$(date +%s)
SAMPLE_EVERY=10
RC=0

pod() { sudo pct exec 109 -- /usr/local/bin/kubectl exec -i -n student-lab deploy/student-gpu-box -- "$@" 2>&1 | cat; }
lxc() { sudo pct exec 109 -- "$@" 2>&1 | cat; }

cleanup() {
    trap - EXIT INT TERM
    echo "Cleaning up (~/labs/nbstress*, $D) ..." >&2
    # Kill this run's job process groups (setsid leader pid = pgid) and kernels (pids recorded by runners).
    pod bash -c "touch '$D/release'; for f in '$D'/*.pid '$D'/*.kpid; do [ -f \"\$f\" ] && kill -TERM -- -\$(cat \"\$f\") 2>/dev/null; [ -f \"\$f\" ] && kill -TERM \$(cat \"\$f\") 2>/dev/null; done; sleep 2; for f in '$D'/*.pid '$D'/*.kpid; do [ -f \"\$f\" ] && kill -KILL -- -\$(cat \"\$f\") 2>/dev/null; [ -f \"\$f\" ] && kill -KILL \$(cat \"\$f\") 2>/dev/null; done; sleep 1; rm -rf /home/student/labs/nbstress* '$D'" </dev/null >/dev/null || true
    rm -f "${SAMPLES:-}" "${MEMS:-}"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
SAMPLES=$(mktemp); MEMS=$(mktemp)

# Pod cgroup (the one with the 48Gi limit) inside LXC 109.
CG=$(lxc bash -c "for f in \$(find /sys/fs/cgroup/kubepods.slice -name memory.max 2>/dev/null | grep -v cri-containerd); do [ \"\$(cat \$f)\" = $CAP ] && dirname \$f && break; done" </dev/null | head -1)
[ -n "$CG" ] || { echo "cannot find pod cgroup with 48Gi limit" >&2; exit 3; }

echo "== Notebook stress test: N=$N kernels, pod dir $D"
echo "   pod cgroup: $CG"
echo "   non-student GPU processes (pre-run):"
pod rocm-smi --showpids </dev/null | awk '$4+0 > 1000000000 {printf "     pid %s GPU %s VRAM %.1f GB\n",$1,$3,$4/1e9}' | sort -u | head -8

# Runner (python) and job wrapper (bash), installed in the pod.
pod bash -c "mkdir -p '$D' && chmod 777 '$D' && cat > '$D/nb_student.py' && chmod 755 '$D/nb_student.py'" <<'PYRUN' >/dev/null
import json, os, sys, time, signal
from jupyter_client import KernelManager
D, name = sys.argv[1], sys.argv[2]
NBS = ["01_vector_add", "02_matmul", "03_race"]
res = {"name": name, "ok": 0, "gpu": "?", "wall": 0.0, "hwm_kb": 0, "error": ""}
km = KernelManager(kernel_name="python3")
def stop(*a):
    try: km.shutdown_kernel(now=True)
    finally: os._exit(1)
signal.signal(signal.SIGTERM, stop)
t0 = time.time()
try:
    km.start_kernel(cwd=os.path.join(os.getcwd(), "solutions"))
    open(f"{D}/{name}.kpid", "w").write(str(km.provisioner.pid))
    kc = km.client(); kc.start_channels(); kc.wait_for_ready(timeout=120)
    def run(src, **kw):
        mid = kc.execute(src, **kw); err = None
        while True:
            m = kc.get_iopub_msg(timeout=600)
            if m["parent_header"].get("msg_id") != mid: continue
            if m["msg_type"] == "error": err = m["content"]["ename"] + ": " + m["content"]["evalue"]
            if m["msg_type"] == "status" and m["content"]["execution_state"] == "idle": break
        rep = kc.get_shell_msg(timeout=60)
        return err, rep
    for nb in NBS:                              # same kernel for all three notebooks
        cells = json.load(open(f"solutions/{nb}.ipynb"))["cells"]
        bad = None
        for c in cells:
            if c["cell_type"] != "code": continue
            err, _ = run("".join(c["source"]))
            if err: bad = f"{nb}: {err}"; break
        if bad: res["error"] = bad; break
        res["ok"] += 1
    _, rep = run("pass", user_expressions={"g": "__import__('os').environ.get('HIP_VISIBLE_DEVICES')"})
    res["gpu"] = rep["content"]["user_expressions"]["g"]["data"]["text/plain"].strip("'")
    res["wall"] = time.time() - t0
    for l in open(f"/proc/{km.provisioner.pid}/status"):
        if l.startswith("VmHWM:"): res["hwm_kb"] = int(l.split()[1])
except Exception as e:
    res["error"] = res["error"] or repr(e); res["wall"] = time.time() - t0
json.dump(res, open(f"{D}/{name}.json.tmp", "w")); os.rename(f"{D}/{name}.json.tmp", f"{D}/{name}.json")
while not os.path.exists(f"{D}/release"): time.sleep(1)     # kernel stays alive, idle
try: km.shutdown_kernel(now=True)
except Exception: pass
PYRUN
pod bash -c "cat > '$D/job.sh' && chmod 755 '$D/job.sh'" <<'JOB' >/dev/null
#!/bin/bash
D=$1; n=$2
echo $$ >"$D/$n.pid"
su - student --session-command "WORKSHOP_NAME=$n bash -lc 'python3 $D/nb_student.py $D $n'" >"$D/$n.log" 2>&1
[ -f "$D/$n.json" ] || echo "{\"name\":\"$n\",\"ok\":0,\"gpu\":\"?\",\"wall\":0,\"hwm_kb\":0,\"error\":\"runner died: $(tail -c 200 $D/$n.log | tr -d '\"\\\n')\"}" >"$D/$n.json"
JOB

pod bash -c "for i in \$(seq -f %02g 1 $N); do nohup setsid '$D/job.sh' '$D' nbstress\$i >/dev/null 2>&1 </dev/null & done; sleep 1; echo launched \$(ls '$D'/*.pid | wc -l)" </dev/null

sample() {
    pod rocm-smi --showmemuse </dev/null | sed -n 's/^GPU\[\([0-9]\)\].*VRAM%): \([0-9]*\).*/\1 \2/p' >>"$SAMPLES"
    lxc bash -c "echo cur \$(cat $CG/memory.current); echo peak \$(cat $CG/memory.peak 2>/dev/null || echo 0); awk '/^anon |^file |^shmem /{print \$1, \$2}' $CG/memory.stat; free -m | awk '/^Mem/{print \"lxc_avail\", \$7} /^Swap/{print \"swap_used\", \$3}'" </dev/null >>"$MEMS"
    echo "--" >>"$MEMS"
}

start=$(date +%s); done_n=0
while :; do
    sample
    done_n=$(pod bash -c "ls '$D'/*.json 2>/dev/null | wc -l" </dev/null | tr -dc 0-9)
    cur=$(tac "$MEMS" | awk '$1=="cur"{print $2; exit}')
    echo "  t=$(( $(date +%s) - start ))s finished ${done_n:-0}/$N  pod_mem=$(awk -v c="$cur" 'BEGIN{printf "%.1f GiB", c/2^30}')"
    [ "${done_n:-0}" -ge "$N" ] && break
    [ $(( $(date +%s) - start )) -gt "$TIMEOUT" ] && { echo "TIMEOUT after ${TIMEOUT}s" >&2; RC=1; break; }
    sleep "$SAMPLE_EVERY"
done
# All kernels now idle but alive: sample the steady state a few more times before release.
for _ in 1 2 3; do sleep "$SAMPLE_EVERY"; sample; done
RES=$(pod bash -c "cat '$D'/*.json" </dev/null)
sample

echo
echo "================ NOTEBOOK STRESS SUMMARY (N=$N) ================"
set +e
echo "$RES" | python3 -I -c '
import sys, json, re, statistics as st
N, cap, memf, smpf = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
rows = [json.loads(m) for m in re.findall(r"\{.*?\}(?=\s*(?:\{|$))", sys.stdin.read(), re.S)]
ok = [r for r in rows if r["ok"] == 3 and not r["error"]]
bad = [r for r in rows if r not in ok]
print(f"PASS: {len(ok)}/{N}" + ("   FAILED: " + " ".join(r["name"] for r in bad) if bad or len(rows) < N else ""))
g = {}
for r in rows: g[r["gpu"]] = g.get(r["gpu"], 0) + 1
print("Students per GPU: " + "  ".join(f"GPU{k}={v}" for k, v in sorted(g.items())))
w = [r["wall"] for r in ok]
if w: print(f"Wall time (s, 3 notebooks, passing): min={min(w):.1f}  median={st.median(w):.1f}  max={max(w):.1f}")
h = [r["hwm_kb"] / 2**20 for r in rows if r["hwm_kb"]]
if h: print(f"Peak kernel RSS (GiB): max={max(h):.2f}  median={st.median(h):.2f}  sum={sum(h):.1f}")
cur = anon = fil = shm = 0; availmin = 10**9; swap = 0; pk = 0
for blk in open(memf).read().split("--\n"):
    d = dict(l.split() for l in blk.splitlines() if len(l.split()) == 2)
    if "cur" in d:
        cur = max(cur, int(d["cur"])); anon = max(anon, int(d.get("anon", 0))); fil = max(fil, int(d.get("file", 0)))
        shm = max(shm, int(d.get("shmem", 0))); pk = max(pk, int(d.get("peak", 0)))
        availmin = min(availmin, int(d.get("lxc_avail", 10**9))); swap = max(swap, int(d.get("swap_used", 0)))
G = 2**30
print(f"Peak pod memory (memory.current): {cur/G:.1f} GiB of {cap/G:.0f} GiB = {100*cur/cap:.0f}%  (anon {anon/G:.1f}, page-cache {fil/G:.1f}, shmem {shm/G:.1f}; cgroup-lifetime memory.peak {pk/G:.1f}, not this run)")
print(f"Host LXC 109: min available {availmin/1024:.1f} GiB, peak swap used {swap/1024:.1f} GiB")
peak = {}
for l in open(smpf):
    a, b = l.split(); peak[a] = max(peak.get(a, 0), int(b))
print("Peak VRAM% per GPU (incl. other workloads): " + "  ".join(f"GPU{k}={v}%" for k, v in sorted(peak.items())))
verdict = len(ok) == N and cur < 0.8 * cap
print("RESULT: " + ("OK" if verdict else "FAIL") + f" (all pass and peak pod mem < 80% of 48Gi = {0.8*cap/G:.1f} GiB)")
for r in bad: print("  " + r["name"] + ": ok=" + str(r["ok"]) + " " + r["error"][:300])
sys.exit(0 if verdict else 1)
' "$N" "$CAP" "$MEMS" "$SAMPLES"
RC=$?
exit $RC
