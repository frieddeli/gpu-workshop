#!/bin/bash
# install-workshop.sh — install the workshop files from the ConfigMap mount into the pod.
# Run as root by the pod entrypoint at start, and by deploy.sh in the running pod
# (no restart). Idempotent. Students' ~/labs/<name> copies are never touched.
#   /workshop-src/sol__X            -> /opt/gpu-workshop/labs/solutions/X
#   /workshop-src/zz-workshop.sh    -> /etc/profile.d/zz-workshop.sh
#   /workshop-src/INSTRUCTOR_GUIDE.md -> /opt/gpu-workshop/INSTRUCTOR_GUIDE.md
#   /workshop-src/<other>           -> /opt/gpu-workshop/labs/<other>
set -euo pipefail
SRC=${1:-/workshop-src}
[ -d "$SRC" ] || { echo "install-workshop: $SRC missing, skipped"; exit 0; }

new=/opt/gpu-workshop.new
rm -rf "$new"
mkdir -p "$new/labs/solutions"
hook=
for f in "$SRC"/*; do
  [ -f "$f" ] || continue
  b=$(basename "$f")
  case "$b" in
    install-workshop.sh|DEPLOY_ID) ;;
    sol__*) cp -L "$f" "$new/labs/solutions/${b#sol__}" ;;
    zz-workshop.sh) hook="$f" ;;
    INSTRUCTOR_GUIDE.md) cp -L "$f" "$new/INSTRUCTOR_GUIDE.md" ;;
    *) cp -L "$f" "$new/labs/$b" ;;
  esac
done
chown -R root:root "$new"
chmod -R a+rX,go-w "$new"
rm -rf /opt/gpu-workshop.old
[ -d /opt/gpu-workshop ] && mv /opt/gpu-workshop /opt/gpu-workshop.old
mv "$new" /opt/gpu-workshop
rm -rf /opt/gpu-workshop.old
[ -f "$SRC/DEPLOY_ID" ] && cp "$SRC/DEPLOY_ID" /opt/gpu-workshop/DEPLOY_ID
# Hook last, after the /opt swap, and atomically: write a non-*.sh temp name in the
# same dir, then rename, so a login never sources a half-written hook.
if [ -n "$hook" ]; then
  install -m 644 "$hook" /etc/profile.d/.zz-workshop.sh.tmp
  mv -f /etc/profile.d/.zz-workshop.sh.tmp /etc/profile.d/zz-workshop.sh
fi
echo "install-workshop: installed $(find /opt/gpu-workshop/labs -type f -name '*.ipynb' | wc -l) notebooks into /opt/gpu-workshop"
