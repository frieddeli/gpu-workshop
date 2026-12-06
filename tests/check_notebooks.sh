#!/usr/bin/env bash
# check_notebooks.sh — execute every workshop notebook headlessly inside the student pod.
#
# Usage:  tests/check_notebooks.sh [LABS_DIR]     (default: the repo's labs/)
# Env:    VERBOSE=1                               print every notebook's output
#
# Runs on the Proxmox host; drives the pod via pct exec 109 + kubectl exec.
# Copies LABS_DIR into a temp workspace in the pod and, as user `student`, runs
# each notebook with nbclient (kernel python3, cwd = the notebook's folder,
# MPLBACKEND=Agg like the login hook sets it). Checks:
#   - notebook_setup()  -> "Hi <name> — you're on GPU <n>", n = cksum(name) % 4 as in
#                          the login hook; name from ~/labs/<name> cwd, else $WORKSHOP_NAME,
#                          else a friendly stop; afterwards torch sees exactly 1 GPU;
#                          warns (also on re-run) if torch used the GPU first
#   - solutions + 00    -> no cell errors, PASS, no FAIL, inline PNG pictures
#   - skeletons 01-03   -> FAIL + "TODO(", only friendly WorkshopStop errors, never a
#                          Traceback (01/02 say "compiling"; 03 fails before compiling)
#   - filled-but-wrong  -> 01 over-permissive mask: FAIL "wrote past the end";
#                          02 wrong B address: FAIL; never PASS or a Traceback
#   - 03                -> races the kernel from a finished 02_matmul.ipynb, else the
#                          solution with a Notice; leaves no /tmp/lab02_* dirs
# GPU use is light and sequential (one kernel at a time).
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LABS="${1:-$REPO/labs}"
POD_DIR="/tmp/check_nb.$$"
NAME="nbtest$$"                      # fallback name (cwd not under ~/labs)
HOME_NAME="nbhome$$"                 # name taken from ~/labs/<name> cwd
KX=(sudo pct exec 109 -- /usr/local/bin/kubectl exec -i -n student-lab deploy/student-gpu-box --)

fails=0
ok()  { echo "  ok   $*"; }
bad() { echo "  FAIL $*"; fails=$((fails + 1)); }

cleanup() {
  "${KX[@]}" bash -c "rm -rf $POD_DIR /home/student/labs/$NAME /home/student/labs/$HOME_NAME" </dev/null >/dev/null 2>&1
}
trap cleanup EXIT

[ -d "$LABS" ] || { echo "FAIL: labs dir not found: $LABS"; exit 1; }

# The driver: run one notebook, print all its output text, then a summary line
#   @@ errors=<n> enames=<a,b> images=<n> cells=<n>
read -r -d '' DRIVER <<'PY'
import argparse, json, re, sys
import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

p = argparse.ArgumentParser()
p.add_argument("notebook")
p.add_argument("--allow-errors", action="store_true")
p.add_argument("--cells", type=int, default=0, help="run only the first N cells")
p.add_argument("--torch-first", action="store_true",
               help="put an `import torch` + GPU-use cell first (a student mistake)")
p.add_argument("--import-torch-first", action="store_true",
               help="put a plain `import torch` cell first (GPU not used yet: harmless)")
p.add_argument("--setup-twice", action="store_true",
               help="run the notebook_setup() cell twice (student re-runs it)")
p.add_argument("--device-count", action="store_true",
               help="append a cell printing torch.cuda.device_count()")
p.add_argument("--set", action="append", default=[],
               help="REGEX=>REPLACEMENT applied to code cells")
p.add_argument("--save", default="", help="write the edited notebook here")
a = p.parse_args()

nb = nbformat.read(a.notebook, as_version=4)
if a.cells:
    nb.cells = nb.cells[:a.cells]
for rule in a.set:
    pat, rep = rule.split("=>", 1)
    for c in nb.cells:
        if c.cell_type == "code":
            c.source = re.sub(pat, rep, c.source, flags=re.M)
if a.setup_twice:
    i = next(i for i, c in enumerate(nb.cells)
             if c.cell_type == "code" and "viz.notebook_setup()" in c.source)
    nb.cells.insert(i + 1, nbformat.v4.new_code_cell(nb.cells[i].source))
if a.torch_first:
    nb.cells.insert(0, nbformat.v4.new_code_cell(
        "import torch\ntorch.zeros(1, device='cuda')"))
if a.import_torch_first:
    nb.cells.insert(0, nbformat.v4.new_code_cell("import torch"))
if a.device_count:
    nb.cells.append(nbformat.v4.new_code_cell(
        "import torch\nprint(f'device_count={torch.cuda.device_count()}')"))
if a.save:
    nbformat.write(nb, a.save)
    sys.exit(0)

import os
workdir = os.path.dirname(os.path.abspath(a.notebook))
client = NotebookClient(nb, timeout=600, kernel_name="python3",
                        allow_errors=a.allow_errors,
                        resources={"metadata": {"path": workdir}})
crashed = 0
try:
    client.execute()
except CellExecutionError as err:
    crashed = 1
    print(str(err))

ansi = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
errors, enames, images = 0, [], 0
for i, c in enumerate(nb.cells):
    if c.cell_type != "code":
        continue
    for o in c.get("outputs", []):
        if o.output_type == "stream":
            text = o.text
        elif o.output_type == "error":
            errors += 1
            enames.append(o.ename)
            text = "\n".join(o.traceback) + f"\n[{o.ename}: {o.evalue}]"
        else:
            data = o.get("data", {})
            images += "image/png" in data
            text = data.get("text/plain", "")
        print(f"[cell {i}] " + ansi.sub("", text).rstrip())
print(f"@@ errors={errors + crashed} enames={','.join(enames)} images={images} "
      f"cells={len(nb.cells)}")
PY

echo "== copying $LABS -> pod:$POD_DIR/ws"
tar -C "$LABS" --exclude=plots --exclude=__pycache__ --exclude=.triton --exclude=.ipynb_checkpoints -cf - . \
  | "${KX[@]}" bash -c "mkdir -p $POD_DIR/ws && tar -C $POD_DIR/ws -xf - && chmod -R a+rwX $POD_DIR" \
  || { echo "FAIL: copy into pod failed"; exit 1; }
printf '%s\n' "$DRIVER" | "${KX[@]}" bash -c "cat > $POD_DIR/nbrun.py && chmod a+r $POD_DIR/nbrun.py"

# as_student <shell command>
as_student() { "${KX[@]}" su student -s /bin/bash -c "$1" </dev/null 2>&1; }

if ! as_student "python3 -c 'import nbclient, ipykernel'" >/dev/null; then
  echo "FAIL: nbclient/ipykernel not importable as student in the pod"; exit 1
fi

# run_nb <dir> <notebook> [driver args...]  (env: WS_NAME, set -> WORKSHOP_NAME)
run_nb() {
  local dir="$1" nb="$2"; shift 2
  local env="env -u HIP_VISIBLE_DEVICES -u TRITON_CACHE_DIR -u WORKSHOP_NAME MPLBACKEND=Agg"
  [ -n "${WS_NAME:-}" ] && env="$env WORKSHOP_NAME=$WS_NAME"
  as_student "cd $dir && $env timeout 900 python3 $POD_DIR/nbrun.py $nb $* 2>&1"
}

# hook_gpu <name> -> the GPU the login hook would pick
hook_gpu() { as_student "echo \$(( \$(printf %s '$1' | cksum | cut -d' ' -f1) % 4 ))" | tr -d '\r'; }

summary() { grep '^@@' <<<"$1" | tail -1; }
field()   { summary "$1" | tr ' ' '\n' | sed -n "s/^$2=//p"; }

# check_has / check_no <label> <output> <regex>
check_has() {
  if grep -qE "$3" <<<"$2"; then ok "$1 prints /$3/"; else bad "$1 does not print /$3/"; fi
}
check_no() {
  if grep -qE "$3" <<<"$2"; then bad "$1 prints /$3/"; else ok "$1 has no /$3/"; fi
}
show() { [ -n "${VERBOSE:-}" ] && echo "$1" | sed 's/^/     | /'; return 0; }

echo "== notebook_setup: GPU pinning and name detection"
gpu=$(hook_gpu "$NAME")
out="$(WS_NAME=$NAME run_nb $POD_DIR/ws 00_hello_gpu.ipynb --cells 3)"; show "$out"
check_has "setup via \$WORKSHOP_NAME" "$out" "Hi $NAME — you're on GPU $gpu\$"
[ "$(field "$out" errors)" = 0 ] && ok "setup via \$WORKSHOP_NAME has no errors" || bad "setup via \$WORKSHOP_NAME errors"

# cwd = ~/labs/<name> wins, no WORKSHOP_NAME needed (that's how VS Code starts kernels)
as_student "mkdir -p ~/labs/$HOME_NAME/solutions && cp $POD_DIR/ws/viz.py $POD_DIR/ws/00_hello_gpu.ipynb ~/labs/$HOME_NAME/ && cp $POD_DIR/ws/solutions/02_matmul.ipynb ~/labs/$HOME_NAME/solutions/" >/dev/null
gpu2=$(hook_gpu "$HOME_NAME")
out="$(WS_NAME= run_nb /home/student/labs/$HOME_NAME 00_hello_gpu.ipynb --cells 3)"; show "$out"
check_has "setup from ~/labs/<name> cwd" "$out" "Hi $HOME_NAME — you're on GPU $gpu2\$"
out="$(WS_NAME=someoneelse run_nb /home/student/labs/$HOME_NAME 00_hello_gpu.ipynb --cells 3)"; show "$out"
check_has "cwd name beats \$WORKSHOP_NAME" "$out" "Hi $HOME_NAME — you're on GPU $gpu2\$"

# full lab 00 from the ~/labs/<name> folder: HIP_VISIBLE_DEVICES really reaches torch
out="$(WS_NAME= run_nb /home/student/labs/$HOME_NAME 00_hello_gpu.ipynb)"; show "$out"
check_has "00 (from ~/labs/<name>)" "$out" "PASS"
check_has "00 kernel sees its pinned GPU" "$out" "HIP_VISIBLE_DEVICES = $gpu2 "
check_no  "00 (from ~/labs/<name>)" "$out" "FAIL|Traceback"
[ "$(field "$out" errors)" = 0 ] && ok "00 has no cell errors" || bad "00 has cell errors"
[ "$(field "$out" images)" -ge 1 ] && ok "00 shows an inline picture (MPLBACKEND=Agg set)" || bad "00 shows no inline picture"

# no name anywhere -> friendly stop, no traceback
out="$(WS_NAME= run_nb $POD_DIR/ws 00_hello_gpu.ipynb --cells 3 --allow-errors)"; show "$out"
check_has "setup with no name" "$out" "Open Folder"
check_no  "setup with no name" "$out" "Traceback"
[ "$(field "$out" enames)" = WorkshopStop ] && ok "setup with no name stops with WorkshopStop" || bad "setup with no name: enames=$(field "$out" enames)"

# after setup the kernel sees exactly ONE GPU (HIP_VISIBLE_DEVICES took effect)
out="$(WS_NAME=$NAME run_nb $POD_DIR/ws 00_hello_gpu.ipynb --cells 3 --device-count)"; show "$out"
check_has "after notebook_setup" "$out" "^\[cell [0-9]+\] device_count=1\$"

# GPU already used before setup -> restart warning; re-running setup still warns
WARN="Restart the kernel and run this cell first"
out="$(WS_NAME=$NAME run_nb $POD_DIR/ws 00_hello_gpu.ipynb --cells 3 --torch-first --setup-twice)"; show "$out"
n=$(grep -c "$WARN" <<<"$out")
[ "$n" = 2 ] && ok "GPU used before setup: warns on both setup runs" || bad "GPU used before setup: $n warning(s), want 2"

# plain `import torch` before setup is harmless (GPU not started): no warning, 1 GPU
out="$(WS_NAME=$NAME run_nb $POD_DIR/ws 00_hello_gpu.ipynb --cells 3 --import-torch-first --setup-twice --device-count)"; show "$out"
check_no  "import torch (GPU unused) before setup" "$out" "$WARN"
check_has "import torch (GPU unused) before setup" "$out" "device_count=1\$"

echo "== solutions (must PASS, no errors)"
for nb in solutions/01_vector_add solutions/02_matmul solutions/03_race; do
  out="$(WS_NAME=$NAME run_nb $POD_DIR/ws/solutions "$(basename $nb).ipynb")"; show "$out"
  check_has "$nb" "$out" "PASS"
  check_has "$nb" "$out" "Hi $NAME — you're on GPU $gpu\$"
  check_no  "$nb" "$out" "FAIL|Traceback"
  [ "$(field "$out" errors)" = 0 ] && ok "$nb has no cell errors" || bad "$nb has cell errors: $(summary "$out")"
  [ "$(field "$out" images)" -ge 1 ] && ok "$nb shows inline pictures ($(field "$out" images))" || bad "$nb shows no inline picture"
done

echo "== skeletons (friendly FAIL, never a Traceback)"
for nb in 01_vector_add 02_matmul 03_race; do
  out="$(WS_NAME=$NAME run_nb $POD_DIR/ws "$nb.ipynb" --allow-errors)"; show "$out"
  check_has "$nb (skeleton)" "$out" "FAIL"
  check_has "$nb (skeleton)" "$out" "TODO\("
  check_no  "$nb (skeleton)" "$out" "Traceback|PASS"
  en="$(field "$out" enames)"
  if [ -n "$en" ] && [ -z "$(tr ',' '\n' <<<"$en" | grep -vx WorkshopStop)" ]; then
    ok "$nb (skeleton) stops only with WorkshopStop ($en)"
  else bad "$nb (skeleton) errors: '$en'"; fi
  if [ "$nb" = 03_race ]; then
    check_no "$nb (skeleton) fails before compiling" "$out" "compiling"
  else
    check_has "$nb (skeleton)" "$out" "compiling"
  fi
done

echo "== filled in, but wrong (must FAIL with the right hint, never PASS)"
# Built from the solutions, saved next to them so `sys.path.insert(0, "..")` finds viz.
as_student "cd $POD_DIR/ws/solutions && python3 $POD_DIR/nbrun.py 01_vector_add.ipynb --set '^(\s*)mask = offsets < n  # TODO\(2\)=>\1mask = offsets >= 0  # TODO(2)' --save 01_wrongmask.ipynb && grep -q 'offsets >= 0' 01_wrongmask.ipynb" >/dev/null \
  || bad "could not build 01_wrongmask.ipynb"
out="$(WS_NAME=$NAME run_nb $POD_DIR/ws/solutions 01_wrongmask.ipynb --allow-errors)"; show "$out"
check_has "01 over-permissive mask" "$out" "FAIL"
check_has "01 over-permissive mask" "$out" "wrote past the end"
check_no  "01 over-permissive mask" "$out" "PASS|Traceback"
# B read transposed: same shape, valid addresses, wrong numbers
as_student "cd $POD_DIR/ws/solutions && python3 $POD_DIR/nbrun.py 02_matmul.ipynb --set '^(\s*)b = tl\.load\(.*# TODO\(2\)=>\1b = tl.load(b_ptr + (k0 + ks)[:, None] + cols[None, :] * N)  # TODO(2)' --save 02_wrongb.ipynb && grep -q 'cols\[None, :\] \* N)' 02_wrongb.ipynb" >/dev/null \
  || bad "could not build 02_wrongb.ipynb"
out="$(WS_NAME=$NAME run_nb $POD_DIR/ws/solutions 02_wrongb.ipynb --allow-errors)"; show "$out"
check_has "02 wrong B address" "$out" "FAIL"
check_no  "02 wrong B address" "$out" "PASS|Traceback"

echo "== lab 03 reuses the student's lab 02 notebook"
lab02_before="$(as_student 'ls -d /tmp/lab02_* 2>/dev/null' | sort)"
as_student "cd $POD_DIR && mkdir -p mine/solutions notyet/solutions && for d in mine notyet; do cp ws/viz.py \$d/ && cp ws/solutions/02_matmul.ipynb \$d/solutions/; done \
  && cp ws/solutions/02_matmul.ipynb mine/02_matmul.ipynb && cp ws/02_matmul.ipynb notyet/02_matmul.ipynb" >/dev/null
for d in mine notyet; do
  as_student "cd $POD_DIR && python3 nbrun.py ws/03_race.ipynb --set '^CONFIGS = \.\.\.  # TODO\(1\)=>CONFIGS = [(64, 64, 32)]  # TODO(1)' --save $d/03_race.ipynb && grep -q '(64, 64, 32)]' $d/03_race.ipynb" >/dev/null \
    || bad "could not build $d/03_race.ipynb"
done
out="$(WS_NAME=$NAME run_nb $POD_DIR/mine 03_race.ipynb)"; show "$out"
check_has "03 with finished 02 notebook" "$out" "from 02_matmul.ipynb works - racing YOURS"
check_has "03 with finished 02 notebook" "$out" "PASS"
check_no  "03 with finished 02 notebook" "$out" "Notice|Traceback"
out="$(WS_NAME=$NAME run_nb $POD_DIR/notyet 03_race.ipynb)"; show "$out"
check_has "03 with unfinished 02 notebook" "$out" "Notice: your lab 02 isn't finished"
check_has "03 with unfinished 02 notebook" "$out" "PASS"
check_no  "03 with unfinished 02 notebook" "$out" "Traceback|racing YOURS"
lab02_left="$(comm -13 <(echo "$lab02_before") <(as_student 'ls -d /tmp/lab02_* 2>/dev/null' | sort) | grep . )"
[ -z "$lab02_left" ] && ok "03 leaves no /tmp/lab02_* temp dirs" || bad "03 left temp dirs: $lab02_left"

echo
if [ "$fails" -eq 0 ]; then echo "ALL CHECKS PASSED"; else echo "$fails CHECK(S) FAILED"; fi
exit $(( fails > 0 ))
