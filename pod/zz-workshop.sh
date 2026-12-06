# /etc/profile.d/zz-workshop.sh — GPU workshop login hook (installed by the pod entrypoint).
# Sourced by login shells, and by interactive non-login bash (e.g. a VS Code
# terminal) via a guarded line the entrypoint adds to /etc/bash.bashrc.
# Safe to source twice: once WORKSHOP_NAME is set it never prompts again.
# Never exits the shell.
#   - only for user `student`
#   - WORKSHOP_NAME already set  -> no prompt, set up workspace/GPU/env, cd
#   - unset and stdin is a TTY   -> ask "Your name? >", then the same setup
#   - unset and no TTY (scp, `ssh host cmd`, `su - student -c ...`) -> do nothing
[ -n "${BASH_VERSION:-}" ] || return 0
[ "$(id -un 2>/dev/null)" = student ] || return 0
# Once per shell: a second source in the same shell does nothing (no second
# banner). Not exported, so child shells (tmux panes) still get the setup.
[ -z "${_WS_HOOK_DONE:-}" ] || return 0

_ws_sanitise() {
    printf '%s' "$1" | tr '[:upper:]' '[:lower:]' | tr -cd 'a-z0-9_-' | cut -c1-20
}

_ws_main() {
    local raw name
    if [ -n "${WORKSHOP_NAME:-}" ]; then
        name=$(_ws_sanitise "$WORKSHOP_NAME")
        [ -n "$name" ] || return 0
    else
        [ -t 0 ] || return 0
        echo
        echo "Welcome to the GPU kernel workshop!"
        while :; do
            printf 'Your name? > '
            IFS= read -r raw || { echo; return 0; }
            name=$(_ws_sanitise "$raw")
            [ -n "$name" ] && break
            echo "  Please type a name (letters, digits, - or _)."
        done
    fi

    local dir="$HOME/labs/$name"
    mkdir -p "$dir"
    # -n: never overwrite a student's edited files on re-login
    cp -rn /opt/gpu-workshop/labs/. "$dir/" 2>/dev/null || true

    export WORKSHOP_NAME="$name"
    export HIP_VISIBLE_DEVICES=$(( $(printf %s "$name" | cksum | cut -d' ' -f1) % 4 ))
    export TRITON_CACHE_DIR="$dir/.triton"
    export MPLBACKEND=Agg
    export OMP_NUM_THREADS=4
    # Everyone is uid 1001, so the default tmux socket (/tmp/tmux-1001) would be
    # ONE server shared by the whole class, and its panes would inherit the first
    # starter's WORKSHOP_NAME. Give each name its own tmux server instead.
    mkdir -p "$dir/.tmux" && chmod 700 "$dir/.tmux"
    export TMUX_TMPDIR="$dir/.tmux"
    cd "$dir" || return 0

    if [ -t 1 ]; then
        echo
        echo "  Hi $name! Your workspace: ~/labs/$name   (your GPU: $HIP_VISIBLE_DEVICES)"
        echo "  Labs: $(cd "$dir" && ls -d [0-9]*.ipynb 2>/dev/null | tr '\n' ' ')"
        echo "  VS Code:   File > Open Folder > ~/labs/$name, then open 00_hello_gpu.ipynb"
        echo "  Stuck? Compare with solutions/  -  log in again with the same name to come back."
        echo
    fi
}

_ws_main && [ -n "${WORKSHOP_NAME:-}" ] && _WS_HOOK_DONE=1
unset -f _ws_main _ws_sanitise
