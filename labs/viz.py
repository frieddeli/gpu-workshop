"""viz.py - drawing and checking helpers shared by all the labs.

You don't need to edit (or even read) this file - the labs just call it.

  banner(title)                    big title at the top of a lab
  bar_chart(labels, values, ...)   horizontal bar chart (plotext, or rich bars)
  live_bar_chart(title, unit)      bar chart that redraws as results come in
  chunk_strip(n, block)            lab 01: how a list is split into programs
  tile_grid(M, N, BM, BN)          lab 02: how a matrix is split into tiles
  k_walk(K, BK, focus)             lab 02: one tile walking along K
  save_png(name, kind, ...)        same pictures as PNG files in ./plots/
  check(got, want, ...)            compare with PyTorch, print PASS / FAIL
  todo_guard                       turns unfilled-TODO crashes into hints
  timeit(fn)                       how long fn takes on the GPU, in seconds

Jupyter notebooks (the .ipynb labs) use these instead:
  notebook_setup()                 FIRST cell, before `import torch`: pins your GPU
  plot_bars / plot_chunks / plot_tiles / plot_k_walk / live_plot_bars
                                   the same pictures, drawn inline
  guard(kernel, ...)               `with viz.guard(...):` turns unfilled-TODO
                                   crashes into a FAIL + hint (no traceback)
  stop(message)                    print FAIL + message and stop the cell
  get_lab02_matmul()               lab 03: your matmul from lab 02 (or the solution)
  who_wrote(n, block)              lab 01: which program wrote which slot
"""
import contextlib
import functools
import math
import os
import re
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.text import Text

try:
    import plotext
    plotext.simple_bar  # classic API (plotext < 6); 6.x changed it all
except (ImportError, AttributeError):  # -> we draw bars with rich instead
    plotext = None

console = Console(highlight=False)
LABS_DIR = Path(__file__).resolve().parent

# One colour per program, repeating. Chosen to be readable on dark and light
# terminals.
COLORS = ["dodger_blue1", "green3", "orange1", "magenta", "cyan", "gold1"]


def _width():
    """Terminal width, capped at 100 (huge pictures are hard to read)."""
    return max(40, min(console.width, 100))


def banner(title: str) -> None:
    console.print(Panel(Text(title, style="bold", justify="center"),
                        border_style="cyan", width=min(_width(), 72)))


def compiling(what: str = "your kernel") -> None:
    """Say we're compiling, so a slow first run doesn't look like a hang."""
    console.print(f"[yellow]compiling {what}…[/] "
                  "(first time takes a few seconds)")


# --------------------------------------------------------------------------
# Bar charts
# --------------------------------------------------------------------------
def _bars(labels, values, unit, title):
    """Build (but don't print) a bar chart that fits the terminal."""
    width = _width()
    if plotext is not None:
        plotext.clear_figure()
        plotext.simple_bar(labels, values, width=width - 2,
                           title=f"{title} [{unit}]")
        return Text.from_ansi(plotext.build())

    # Fallback: simple rich bars, one line per label.
    label_w = max(len(lab) for lab in labels)
    value_w = max(len(f"{val:.2f} {unit}") for val in values)
    bar_w = max(10, width - label_w - value_w - 4)
    biggest = max(max(values), 1e-12)
    out = Text(title, style="bold")
    for i, (lab, val) in enumerate(zip(labels, values)):
        n = round(bar_w * val / biggest)
        out.append(f"\n{lab:>{label_w}} ", style="not bold")
        out.append("█" * n, style=COLORS[i % len(COLORS)])
        out.append(" " * (bar_w - n) + f" {val:.2f} {unit}", style="not bold")
    return out


def bar_chart(labels: list, values: list, unit: str, title: str) -> None:
    console.print(_bars(labels, values, unit, title))


@contextlib.contextmanager
def live_bar_chart(title: str, unit: str):
    """Use as:  with live_bar_chart(...) as update:  update(labels, values)"""
    with Live(Text("waiting for the first result…"), console=console,
              refresh_per_second=4) as live:
        def update(labels, values):
            live.update(_bars(labels, values, unit, title), refresh=True)
        yield update
    if not console.is_terminal:  # in a log/pipe the last line needs ending
        console.print()


# --------------------------------------------------------------------------
# Lab 01: a list split into programs
# --------------------------------------------------------------------------
def chunk_strip(n: int, block: int, highlight: int = None) -> None:
    programs = math.ceil(n / block)
    slots = programs * block                  # what the programs cover
    cells = min(_width() - 2, 80)             # characters in the strip
    per_cell = slots / cells

    strip = Text()
    for c in range(cells):
        first = int(c * per_cell)
        pid = first // block
        if first >= n:
            strip.append("×", style="bold red")          # past the end!
        else:
            ch = "█" if pid % 2 == 0 else "▓"
            style = COLORS[pid % len(COLORS)]
            if pid == highlight:
                style += " reverse"
            strip.append(ch, style=style)

    labels = [" "] * cells                    # program ids above the strip
    for pid in range(programs):
        c = int(pid * block / per_cell)
        for j, ch in enumerate(str(pid)):
            if c + j < cells:
                labels[c + j] = ch

    console.print(f"[bold]Your list: {n:,} numbers, BLOCK = {block}[/] "
                  "(numbers on top = program id)")
    console.print("".join(labels))
    console.print(strip)
    extra = slots - n
    console.print(f"{programs} programs × {block} = {slots:,} slots, but only "
                  f"{n:,} are real numbers.")
    if extra:
        console.print(f"[red]×[/] = the last [red]{extra}[/] slots are past "
                      "the end. The [bold]mask[/] switches them off.")
    if highlight is not None:
        lo, hi = highlight * block, min((highlight + 1) * block, n) - 1
        console.print(f"Program {highlight} handles elements {lo:,} … {hi:,}.")


# --------------------------------------------------------------------------
# Lab 02: a matrix split into tiles, and one tile walking along K
# --------------------------------------------------------------------------
def tile_grid(M: int, N: int, BM: int, BN: int, focus: tuple = None) -> None:
    rows, cols = math.ceil(M / BM), math.ceil(N / BN)
    cell = max(2, min(4, (_width() - 2) // cols))   # characters per tile
    grid = Text()
    for r in range(rows):
        for c in range(cols):
            pid = r * cols + c
            label = str(pid) if len(str(pid)) < cell else "·"
            style = "black on " + COLORS[(r + c) % len(COLORS)]
            if (r, c) == focus:
                label, style = "★", "bold black on white"
            grid.append(label.center(cell), style=style)
        grid.append("\n")
    console.print(f"[bold]C = A @ B is {M}×{N}. Each {BM}×{BN} tile is one "
                  f"program → {rows}×{cols} = {rows * cols} programs.[/]")
    console.print(grid, end="")
    if focus is not None:
        r, c = focus
        console.print(f"★ = program (pid_m={r}, pid_n={c}): rows "
                      f"{r * BM}…{(r + 1) * BM - 1}, columns "
                      f"{c * BN}…{(c + 1) * BN - 1} of C.")


def _k_frame(K, BK, step):
    steps = math.ceil(K / BK)
    cell = max(1, min(2, (_width() - 16) // steps))
    out = Text()
    for name in ("A rows  ", "B cols  "):
        out.append(name)
        for s in range(steps):
            if s < step:
                out.append("█" * cell, style="green3")      # done
            elif s == step:
                out.append("█" * cell, style="bold yellow")  # now
            else:
                out.append("░" * cell, style="grey50")      # to do
        out.append("\n")
    k0 = min(step, steps - 1) * BK
    out.append(f"step {min(step + 1, steps)}/{steps}: acc += "
               f"A[tile rows, {k0}:{k0 + BK}] @ B[{k0}:{k0 + BK}, tile cols]")
    return out


def k_walk(K: int, BK: int, focus: tuple) -> None:
    steps = math.ceil(K / BK)
    console.print(f"[bold]Tile {focus} walks along K = {K} in steps of "
                  f"BK = {BK}:[/]")
    if not console.is_terminal:           # no animation in logs / pipes
        console.print(_k_frame(K, BK, steps - 1))
        return
    delay = min(0.15, 2.0 / steps)        # whole animation stays under 2 s
    with Live(_k_frame(K, BK, 0), console=console) as live:
        for s in range(1, steps):
            time.sleep(delay)
            live.update(_k_frame(K, BK, s), refresh=True)


# --------------------------------------------------------------------------
# PNG pictures (optional extra - needs matplotlib)
# --------------------------------------------------------------------------
def save_png(fig_name: str, kind: str, **data):
    """Save a picture to ./plots/<fig_name>.png. kind: bars | strip | tiles.
    Returns the path, or None if that didn't work (e.g. no matplotlib).
    The PNG is an optional extra, so it must never break a lab."""
    try:
        return _save_png(fig_name, kind, **data)
    except Exception:
        return None


# Picture colours (matplotlib): two blues so neighbouring programs stand
# apart, orange for "the one we follow", red for "past the end".
BLUE, BLUE_LIGHT, ORANGE, RED, GREY = (
    "#257de0", "#9dc8f7", "#f47230", "#ec4647", "#9c9c9c")


def _figure(kind, **data):
    """Draw one picture and return it as a matplotlib Figure.
    kind: bars | strip | tiles | kwalk. Shared by save_png and plot_*."""
    from matplotlib.figure import Figure   # no pyplot: no GUI backend needed
    from matplotlib.patches import Rectangle

    fig = Figure(figsize={"strip": (9, 2.2), "tiles": (6.5, 6.5)}.get(
        kind, (8, 4)))
    ax = fig.add_subplot()
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if kind == "bars":
        labels, values = data["labels"], data["values"]
        colors = data.get("colors") or [BLUE] * len(labels)
        bars = ax.barh(labels, values, color=colors, height=0.6)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in values], padding=4,
                     fontsize=9)
        ax.set_xlabel(data["unit"])
        ax.set_title(data["title"])
        ax.set_xlim(0, max(max(values), 1e-12) * 1.18)
        ax.invert_yaxis()
        fig.set_size_inches(8, 1.2 + 0.45 * len(labels))
    elif kind == "strip":
        n, block = data["n"], data["block"]
        highlight = data.get("highlight")
        for pid in range(math.ceil(n / block)):
            lo = pid * block
            color = ORANGE if pid == highlight else (
                BLUE if pid % 2 == 0 else BLUE_LIGHT)
            ax.barh(0, min(block, n - lo), left=lo, color=color,
                    edgecolor="white", linewidth=2)
            ax.text(lo + block / 2, 0, str(pid), ha="center", va="center")
            if lo + block > n:
                ax.barh(0, lo + block - n, left=n, color="white",
                        edgecolor=RED, hatch="xx", linewidth=1)
                ax.text(n + (lo + block - n) / 2, 0.55, "past the end",
                        ha="center", va="bottom", color=RED, fontsize=9)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("element index   (number = program id, red = "
                      "masked off)")
        ax.set_title(f"{n:,} numbers split into programs of BLOCK = {block}")
    elif kind == "tiles":
        rows = math.ceil(data["M"] / data["BM"])
        cols = math.ceil(data["N"] / data["BN"])
        focus = data.get("focus")
        for r in range(rows):
            for c in range(cols):
                color = ORANGE if (r, c) == focus else (
                    BLUE if (r + c) % 2 == 0 else BLUE_LIGHT)
                ax.add_patch(Rectangle((c, r), 1, 1, facecolor=color,
                                       edgecolor="white", linewidth=1))
                ax.text(c + .5, r + .5, r * cols + c, ha="center",
                        va="center", fontsize=6 if cols > 10 else 9)
        ax.set_xlim(0, cols)
        ax.set_ylim(rows, 0)                 # row 0 at the top, like C
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"C split into {data['BM']}×{data['BN']} tiles → "
                     f"{rows * cols} programs (number = program id)")
        if focus is not None:
            ax.set_xlabel(f"orange = program (pid_m={focus[0]}, "
                          f"pid_n={focus[1]}), the tile we follow")
    elif kind == "kwalk":
        _draw_kwalk(fig, ax, Rectangle, **data)
    else:
        raise ValueError(f"unknown kind {kind!r}")
    fig.tight_layout()
    return fig


def _draw_kwalk(fig, ax, Rectangle, M, N, K, BM, BN, BK, focus):
    """A (M×K), B (K×N), C (M×N) side by side. The followed tile's rows of A
    and columns of B are cut into K/BK steps, shaded light (step 1) to dark
    (last step)."""
    from matplotlib import colormaps
    fig.set_size_inches(10, 3.6)
    ax.remove()
    r, c = focus
    steps = math.ceil(K / BK)
    shade = colormaps["Blues"]
    panels = [("A", M, K), ("B", K, N), ("C", M, N)]
    axes = fig.subplots(1, 3)
    for a, (name, h, w) in zip(axes, panels):
        a.add_patch(Rectangle((0, 0), w, h, facecolor="#f0f0f0",
                              edgecolor=GREY))
        a.set_xlim(0, w)
        a.set_ylim(h, 0)
        a.set_aspect("equal")
        a.set_xticks([])
        a.set_yticks([])
        for side in a.spines.values():
            side.set_visible(False)
        a.set_title(f"{name}  ({h}×{w})")
    for s in range(steps):
        col = shade(0.3 + 0.7 * s / max(1, steps - 1))
        axes[0].add_patch(Rectangle((s * BK, r * BM), BK, BM, facecolor=col,
                                    edgecolor="white", linewidth=0.3))
        axes[1].add_patch(Rectangle((c * BN, s * BK), BN, BK, facecolor=col,
                                    edgecolor="white", linewidth=0.3))
    axes[2].add_patch(Rectangle((c * BN, r * BM), BN, BM, facecolor=ORANGE))
    axes[0].set_xlabel(f"rows {r * BM}…{(r + 1) * BM - 1}, walked in "
                       f"{steps} steps of BK={BK} →", fontsize=8)
    axes[1].set_ylabel(f"↓ {steps} steps of BK={BK}", fontsize=8)
    axes[2].set_xlabel(f"tile (pid_m={r}, pid_n={c}) = sum of all "
                       f"{steps} steps", fontsize=8)
    fig.suptitle(f"One tile of C walks along K: light = step 1, dark = "
                 f"step {steps}")


def _save_png(fig_name, kind, **data):
    fig = _figure(kind, **data)
    Path("plots").mkdir(exist_ok=True)
    path = f"plots/{fig_name}.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    console.print(f"[dim](picture also saved to {path})[/]")
    return path


# --------------------------------------------------------------------------
# Notebook pictures (inline in Jupyter / VS Code)
# --------------------------------------------------------------------------
def _png(fig):
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    return buf.getvalue()


def _show(kind, display_id=None, **data):
    """Show a picture in the notebook. Works whatever MPLBACKEND says,
    because we hand Jupyter finished PNG bytes."""
    from IPython.display import Image, display
    img = Image(data=_png(_figure(kind, **data)))
    if display_id is None:
        display(img)
        return None
    return display(img, display_id=display_id)


def plot_bars(labels, values, unit, title):
    """Notebook: horizontal bar chart (lab 00, lab 03)."""
    _show("bars", labels=list(labels), values=list(values), unit=unit,
          title=title)


def plot_chunks(n, block, highlight=None):
    """Notebook: lab 01's list split into programs (+ what's past the end)."""
    _show("strip", n=n, block=block, highlight=highlight)
    programs = math.ceil(n / block)
    extra = programs * block - n
    print(f"{programs} programs × {block} = {programs * block:,} slots, but "
          f"only {n:,} are real numbers.")
    if extra:
        print(f"The last {extra} slots are past the end: the mask switches "
              "them off.")
    if highlight is not None:
        lo, hi = highlight * block, min((highlight + 1) * block, n) - 1
        print(f"Program {highlight} (orange) handles elements "
              f"{lo:,} … {hi:,}.")


def plot_tiles(M, N, BM, BN, focus=None):
    """Notebook: lab 02's C matrix split into tiles, one per program."""
    _show("tiles", M=M, N=N, BM=BM, BN=BN, focus=focus)


def plot_k_walk(M, N, K, BM, BN, BK, focus):
    """Notebook: which parts of A and B one tile of C reads, step by step."""
    _show("kwalk", M=M, N=N, K=K, BM=BM, BN=BN, BK=BK, focus=focus)


@contextlib.contextmanager
def live_plot_bars(title, unit):
    """Notebook bar chart that redraws as results come in. Use as:
    with live_plot_bars(...) as update:  update(labels, values)"""
    import uuid
    from IPython.display import display
    handle = display(None, display_id=uuid.uuid4().hex)

    def update(labels, values, colors=None):
        from IPython.display import Image
        handle.update(Image(data=_png(_figure(
            "bars", labels=list(labels), values=list(values), unit=unit,
            title=title, colors=colors))))
    yield update


# --------------------------------------------------------------------------
# Checking answers and timing
# --------------------------------------------------------------------------
def check(got, want, atol: float, rtol: float, hint: str) -> bool:
    """Compare your result with PyTorch's. Prints PASS or FAIL + a hint."""
    import torch
    if got is None or tuple(got.shape) != tuple(want.shape):
        shape = None if got is None else tuple(got.shape)
        console.print(f"[bold red]FAIL[/]: result has shape {shape}, "
                      f"expected {tuple(want.shape)}")
        console.print(f"  hint: {hint}")
        return False
    err = (got.float() - want.float()).abs().max().item()
    if torch.allclose(got.float(), want.float(), atol=atol, rtol=rtol):
        console.print(f"[bold green]PASS[/] ✓ matches PyTorch "
                      f"(biggest difference {err:.1e})")
        return True
    console.print(f"[bold red]FAIL[/] ✗ doesn't match PyTorch "
                  f"(biggest difference {err:.1e})")
    console.print(f"  hint: {hint}")
    return False


def timeit(fn, iters: int = 20) -> float:
    """Average seconds per call of fn(). Runs it twice first to warm up
    (compiling, caches), and waits for the GPU to really finish."""
    import torch
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()   # GPU work is async: wait for it to finish
    return (time.perf_counter() - start) / iters


# --------------------------------------------------------------------------
# Friendly errors for unfilled TODOs
# --------------------------------------------------------------------------
_TODO_LINE = re.compile(r"^\s*\w+\s*=\s*(\.\.\.|None)\s*#\s*TODO\((\d+)\)")


def unfilled_todos(path):
    """TODO lines still left as `...` or `None`, as a list of
    (line number, TODO number, code line, hint lines above it)."""
    return _todos_in(Path(path).read_text().splitlines())


def _todos_in(lines, first_lineno=1):
    found = []
    for i, line in enumerate(lines):
        m = _TODO_LINE.match(line)
        if not m:
            continue
        hint, j = [], i - 1
        while j >= 0 and lines[j].strip().startswith("#"):
            hint.insert(0, lines[j].strip())
            j -= 1
        found.append((i + first_lineno, m.group(2), line.strip(), hint))
    return found


def todo_guard(fn):
    """Decorator for a lab's main(): instead of a scary crash, say what
    to fix.

    Set WORKSHOP_DEBUG=1 to see the full Python error instead."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as err:
            if os.environ.get("WORKSHOP_DEBUG"):
                raise
            todos = unfilled_todos(fn.__code__.co_filename)
            if todos:
                nums = ", ".join(dict.fromkeys(f"TODO({t[1]})" for t in todos))
                console.print(f"[bold red]FAIL[/]: TODO not filled in — "
                              f"look for {nums}")
                for lineno, _, code, hint in todos:
                    console.print(Text(f"  line {lineno}: {code}",
                                       style="bold"))
                    for h in hint:
                        console.print(Text("    " + h, style="dim"))
            else:
                msg = str(err).strip().splitlines()[-12:] or ["(no message)"]
                console.print(f"[bold red]FAIL[/]: your code stopped with "
                              f"{type(err).__name__}:")
                for line in msg:
                    console.print(line, markup=False)
                console.print("  [dim]Re-run with WORKSHOP_DEBUG=1 for the "
                              "full error.[/]")
            sys.exit(1)
    return wrapper



# --------------------------------------------------------------------------
# Jupyter notebooks
# --------------------------------------------------------------------------
GPUS = 4  # GPUs in the server; must match the login hook (zz-workshop.sh)


@functools.lru_cache(maxsize=None)
def _who_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def who_kernel(out_ptr, n, BLOCK: tl.constexpr):
        # The same offsets and mask as add_kernel, but each program stores
        # its own pid instead of x + y.
        pid = tl.program_id(0)
        offsets = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n
        pids = tl.zeros((BLOCK,), dtype=tl.float32) + pid
        tl.store(out_ptr + offsets, pids, mask=mask)

    return who_kernel


def who_wrote(n: int = 20, block: int = 8) -> None:
    """Lab 01: run a tiny add_kernel look-alike where every program writes its
    own pid, then print which program filled which slot (read back from the
    GPU). Slots past the end start as NaN; a correct mask leaves them alone."""
    import torch
    import triton
    programs = triton.cdiv(n, block)
    space = torch.full((programs * block,), float("nan"), device="cuda")
    _who_kernel()[(programs,)](space, n, BLOCK=block)
    got = space.cpu().tolist()
    console.print(f"[bold]{n} numbers, BLOCK = {block}: {programs} programs[/]")
    for p in range(programs):
        lo, hi = p * block, p * block + block - 1
        color = COLORS[p % len(COLORS)]
        cells = ["·" if math.isnan(v) else str(int(v))
                 for v in got[lo:hi + 1]]
        line = Text(f"  program {p}  slots {lo:>2}–{hi:<2}  ")
        line.append(" ".join(f"{c:>2}" for c in cells), style=color)
        off = cells.count("·")
        if off:
            line.append(f"  ← mask: {off} past the end", style="red")
        console.print(line)
    console.print("[dim]Each slot shows the pid of the program that wrote it "
                  "(· = nobody wrote it).[/]")


class WorkshopStop(Exception):
    """Stops a notebook cell (and "Run All") with a short, friendly message
    instead of a Python traceback. IPython shows _render_traceback_()'s lines
    in place of the usual traceback."""

    def _render_traceback_(self):
        return [f"\x1b[1;31m⏹ {self}\x1b[0m"]


def stop(message: str):
    """Print FAIL + message, then stop this cell (no traceback)."""
    console.print(f"[bold red]FAIL[/]: {message}")
    raise WorkshopStop("stopped - fix the code and run the cell again")


def cksum(data: bytes) -> int:
    """POSIX `cksum` CRC (same number as `printf %s NAME | cksum`)."""
    crc = 0
    length = len(data)
    tail = []
    while length:                       # the length goes in too, low byte first
        tail.append(length & 0xFF)
        length >>= 8
    for byte in bytes(data) + bytes(tail):
        crc ^= byte << 24
        for _ in range(8):
            crc = ((crc << 1) ^ 0x04C11DB7) if crc & 0x80000000 else crc << 1
            crc &= 0xFFFFFFFF
    return ~crc & 0xFFFFFFFF


def _sanitise(raw: str) -> str:
    """Same rules as the login hook: a-z 0-9 _ - only, max 20 characters."""
    return re.sub(r"[^a-z0-9_-]", "", raw.lower())[:20]


def _workshop_name():
    """Your name = the folder under ~/labs that this notebook runs in
    (VS Code starts the notebook in its own folder). Else $WORKSHOP_NAME."""
    labs = Path.home() / "labs"
    try:
        parts = Path.cwd().resolve().relative_to(labs.resolve()).parts
    except ValueError:
        parts = ()
    if parts and not parts[0].startswith("."):
        return parts[0]
    return _sanitise(os.environ.get("WORKSHOP_NAME", "")) or None


_setup_gpu = None         # GPU chosen by the first notebook_setup() call
_setup_too_late = False   # True once torch used the GPU before setup


def _cuda_initialized():
    """True if torch has already started using the GPU in this kernel."""
    torch = sys.modules.get("torch")
    try:
        return bool(torch is not None and torch.cuda.is_initialized())
    except Exception:
        return False


def notebook_setup():
    """FIRST cell of every notebook, before `import torch`: picks your GPU
    (the same one the terminal gives you) and your compile-cache folder."""
    name = _workshop_name()
    if name is None:
        console.print(
            "[bold red]Can't tell who you are.[/] In VS Code use File ▸ Open "
            "Folder… and open [bold]~/labs/<your name>[/] (type your name in "
            "the VS Code terminal first if that folder doesn't exist yet), "
            "then open this notebook from there.")
        raise WorkshopStop("open the folder ~/labs/<your name>, then run "
                           "this cell again")
    gpu = str(cksum(name.encode()) % GPUS)
    # The GPU choice (HIP_VISIBLE_DEVICES) is read once, when torch first
    # uses the GPU. If that already happened with another setting, this
    # kernel is stuck on the wrong GPU(s) until it restarts. Remember that
    # from the first call, so running this cell again still warns.
    global _setup_gpu, _setup_too_late
    cuda_started = _cuda_initialized()
    if _setup_gpu is None:
        _setup_too_late = (cuda_started and
                           os.environ.get("HIP_VISIBLE_DEVICES") != gpu)
    elif gpu != _setup_gpu and cuda_started:
        _setup_too_late = True
    if _setup_gpu is None or not _setup_too_late:
        _setup_gpu = gpu
    if _setup_too_late:
        console.print("[bold yellow]Restart the kernel and run this cell "
                      "first[/] (Kernel ▸ Restart): the GPU was already in "
                      "use before your GPU was chosen, so you may be on the "
                      "wrong GPU.")
    os.environ["HIP_VISIBLE_DEVICES"] = gpu
    os.environ["TRITON_CACHE_DIR"] = str(Path.home() / "labs" / name /
                                         ".triton")
    os.environ["OMP_NUM_THREADS"] = "4"
    print(f"Hi {name} — you're on GPU {gpu}")


def _source_lines(obj):
    """(source lines, first line number) of a function or Triton kernel."""
    import inspect
    fn = getattr(obj, "fn", obj)        # @triton.jit wraps the function
    try:
        lines, start = inspect.getsourcelines(fn)
    except (OSError, TypeError):
        return [], 1
    return [line.rstrip("\n") for line in lines], max(start, 1)


@contextlib.contextmanager
def guard(*code):
    """Notebook version of todo_guard. Use as:
        with viz.guard(my_kernel, my_wrapper):
            ...launch...
    If anything inside fails, print FAIL + which TODOs in `code` are still
    `...`, then stop the cell without a traceback.
    Run `%env WORKSHOP_DEBUG=1` in a cell to see full Python errors instead."""
    try:
        yield
    except Exception as err:
        if os.environ.get("WORKSHOP_DEBUG"):
            raise
        todos = []
        for obj in code:
            lines, start = _source_lines(obj)
            name = getattr(getattr(obj, "fn", obj), "__name__", "?")
            todos += [(name,) + t for t in _todos_in(lines, start)]
        if todos:
            nums = ", ".join(dict.fromkeys(f"TODO({t[2]})" for t in todos))
            console.print(f"[bold red]FAIL[/]: TODO not filled in — "
                          f"look for {nums}")
            for name, lineno, _, line, hint in todos:
                console.print(Text(f"  in {name}, line {lineno}: {line}",
                                   style="bold"))
                for h in hint:
                    console.print(Text("    " + h, style="dim"))
            msg = "fill in the TODO, run the edited cell, then this one again"
        else:
            last = str(err).strip().splitlines()[-12:] or ["(no message)"]
            console.print(f"[bold red]FAIL[/]: your code stopped with "
                          f"{type(err).__name__}:")
            for line in last:
                console.print(line, markup=False)
            console.print("  [dim]To see the full error: run %env "
                          "WORKSHOP_DEBUG=1 in a cell, then this one again."
                          "[/]")
            msg = "fix the code, run the edited cell, then this one again"
        raise WorkshopStop(msg) from None


# --------------------------------------------------------------------------
# Lab 03 (notebook): reuse the student's matmul from lab 02
# --------------------------------------------------------------------------
_LAB02_DEFS = re.compile(r"^\s*(@triton\.jit|def matmul_kernel\(|def matmul\()",
                         re.M)
_LAB02_HEADER = ("import torch\nimport triton\nimport triton.language as tl\n"
                 "import viz\n"
                 "BM, BN, BK = 64, 64, 32\n\n")


def _load_py(path, module_name="lab02"):
    import importlib.util
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _matmul_from_notebook(path):
    """Copy the code cells that define matmul_kernel / matmul out of a lab 02
    notebook into a small .py file and import it. (Triton reads a kernel's
    source code, so a real file is the robust way to load it.)"""
    import json
    import tempfile
    cells = json.loads(Path(path).read_text())["cells"]
    code = []
    for cell in cells:
        src = cell.get("source", "")
        src = "".join(src) if isinstance(src, list) else src
        if cell.get("cell_type") == "code" and _LAB02_DEFS.search(src):
            # IPython-only lines (%magic, !shell) aren't Python: drop them
            code.append("\n".join(
                line for line in src.splitlines()
                if not line.lstrip().startswith(("%", "!"))))
    if not code:
        raise LookupError("no cell defines matmul_kernel / matmul")
    import shutil
    folder = Path(tempfile.mkdtemp(prefix="lab02_"))
    try:
        py = folder / "lab02_from_notebook.py"
        py.write_text(_LAB02_HEADER + "\n\n".join(code) + "\n")
        return _load_py(py).matmul   # @triton.jit reads the source right here
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _works(matmul):
    import torch
    a = torch.randn(256, 256, device="cuda")
    b = torch.randn(256, 256, device="cuda")
    return torch.allclose(matmul(a, b), a @ b, atol=1e-2, rtol=1e-2)


def get_lab02_matmul(folder=None, use_solution=False):
    """Your matmul from lab 02 if it works, else the solution's.
    Looks at 02_matmul.ipynb, as last SAVED, in the notebook's folder."""
    solution = LABS_DIR / "solutions" / "02_matmul.ipynb"
    if use_solution:
        compiling("the solution kernel from lab 02")
        console.print("[green]Racing the solution kernel.[/]")
        return _matmul_from_notebook(solution)
    folder = Path(folder or Path.cwd())
    problems = []
    for path, load in ((folder / "02_matmul.ipynb", _matmul_from_notebook),):
        if not path.exists():
            continue
        compiling(f"your kernel from {path.name}")
        try:
            matmul = load(path)
            if _works(matmul):
                console.print(f"[green]Your kernel from {path.name} works - "
                              "racing YOURS![/]")
                return matmul
            problems.append(f"{path.name}: it gives wrong answers")
        except Exception as err:
            problems.append(f"{path.name}: it stops with "
                            f"{type(err).__name__}")
    console.print("[yellow]Notice: your lab 02 isn't finished yet "
                  f"({'; '.join(problems) or 'not found'}),\n"
                  "  so this race uses the solution kernel. Finish lab 02 "
                  "(and save it: Ctrl+S) to race your own![/]")
    return _matmul_from_notebook(solution)
