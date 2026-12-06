#!/usr/bin/env bash
# deploy.sh — push the workshop labs into the student pod.
#
# Usage:  ./deploy.sh              labs-only: update files in the RUNNING pod (no restart,
#                                  SSH sessions stay connected)
#         ./deploy.sh --refresh-shared
#                                  labs-only, then also copy viz.py and solutions/*
#                                  into EVERY existing ~/labs/<name>/ workspace, and
#                                  add any lab notebook it is missing (the 0X_*
#                                  files students edit are never overwritten)
#         ./deploy.sh --restart    also restart the pod (DISCONNECTS EVERY STUDENT)
#
# Runs on the Proxmox host. Rebuilds ConfigMap `gpu-workshop-labs` (ns student-lab)
# from labs/, labs/solutions/ (keys flattened to sol__<file>), pod/zz-workshop.sh,
# pod/install-workshop.sh and INSTRUCTOR_GUIDE.md (only if it exists), plus a
# DEPLOY_ID stamp. Labs-only mode waits until the pod's ConfigMap mount shows the
# new DEPLOY_ID (kubelet takes up to ~60-90 s) and runs install-workshop.sh in the
# pod. Students' ~/labs/<name> copies are never overwritten, except viz.py and
# solutions/ with --refresh-shared.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NS=student-lab
CM=gpu-workshop-labs
DEPLOY=deploy/student-gpu-box
KUBECTL=/usr/local/bin/kubectl
KC=(sudo pct exec 109 -- "$KUBECTL")
WAIT_SECS=${WAIT_SECS:-240}

restart=0
refresh=0
case "${1:-}" in
  "") ;;
  --restart) restart=1 ;;
  --refresh-shared) refresh=1 ;;
  *) echo "usage: $0 [--restart | --refresh-shared]" >&2; exit 2 ;;
esac

if [ "$restart" = 1 ]; then
  echo "WARNING: --restart restarts the student pod. Every SSH session is DISCONNECTED"
  echo "         and running student programs are killed. Ctrl-C now to abort (10 s)..."
  sleep 10
fi

cd "$REPO"
shopt -s nullglob
files=(labs/viz.py labs/*.ipynb labs/solutions/*.ipynb pod/zz-workshop.sh pod/install-workshop.sh)
shopt -u nullglob
[ -f INSTRUCTOR_GUIDE.md ] && files+=(INSTRUCTOR_GUIDE.md)
id="$(date +%Y%m%d-%H%M%S)-$$"
echo "ConfigMap $CM <- ${#files[@]} files + DEPLOY_ID=$id"

# Ship the files flattened into LXC 109 and build the ConfigMap there.
# replace, not apply: client-side apply keeps a full copy of the object in the
# last-applied-configuration annotation (capped at 256 KiB; the notebooks with
# embedded diagrams are bigger), and server-side apply keeps keys that an older
# deploy added. replace writes exactly these files, so removed files go away.
# create on the very first deploy.
tar -cf - --transform 's|^labs/solutions/|sol__|' --transform 's|^labs/||' \
        --transform 's|^pod/||' "${files[@]}" |
  sudo pct exec 109 -- bash -c "
    set -euo pipefail
    d=\$(mktemp -d); trap 'rm -rf \"\$d\"' EXIT
    tar -xf - -C \"\$d\"
    echo '$id' > \"\$d/DEPLOY_ID\"
    verb=create; $KUBECTL get configmap $CM -n $NS >/dev/null 2>&1 && verb=replace
    $KUBECTL create configmap $CM -n $NS --from-file=\"\$d\" --dry-run=client -o yaml |
      $KUBECTL \$verb -f -
  "

if [ "$restart" = 1 ]; then
  "${KC[@]}" rollout restart -n $NS $DEPLOY </dev/null
  "${KC[@]}" rollout status -n $NS $DEPLOY --timeout=600s </dev/null
  exit 0
fi

echo "Waiting for the pod to see the new ConfigMap (up to ${WAIT_SECS}s)..."
start=$SECONDS
until [ "$("${KC[@]}" exec -n $NS $DEPLOY -- cat /workshop-src/DEPLOY_ID </dev/null 2>/dev/null)" = "$id" ]; do
  if [ $((SECONDS - start)) -ge "$WAIT_SECS" ]; then
    echo "ERROR: pod still has the old files after ${WAIT_SECS}s; nothing installed." >&2
    echo "       Re-run ./deploy.sh, or ./deploy.sh --restart (disconnects everyone)." >&2
    exit 1
  fi
  sleep 5
done
echo "ConfigMap visible in pod after $((SECONDS - start))s; installing..."
"${KC[@]}" exec -n $NS $DEPLOY -- bash /workshop-src/install-workshop.sh </dev/null

if [ "$refresh" = 1 ]; then
  echo "Refreshing viz.py + solutions/ in every student workspace (+ missing lab files; edited ones untouched)..."
  # As user student (files stay student-owned), non-login shell (no name prompt).
  "${KC[@]}" exec -n $NS $DEPLOY -- su student -s /bin/bash -c '
    set -u; src=/opt/gpu-workshop/labs; n=0
    for d in /home/student/labs/*/; do
      [ -f "$d/viz.py" ] || continue   # not a workshop workspace
      # viz.py + solutions/ are overwritten; other lab notebooks are only
      # ADDED if missing (--update=none never overwrites student edits).
      cp -f "$src/viz.py" "$d/viz.py" &&
        cp --update=none "$src"/*.ipynb "$d/" &&
        mkdir -p "$d/solutions" &&
        cp -f "$src"/solutions/* "$d/solutions/" &&
        n=$((n + 1)) || echo "  WARNING: could not refresh $d"
    done
    echo "refreshed $n workspace(s)"' </dev/null
fi
