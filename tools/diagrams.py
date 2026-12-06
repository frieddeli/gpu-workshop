#!/usr/bin/env python3
"""Draw the explainer diagrams and embed them in the student notebooks.

Each diagram becomes a markdown cell whose PNG is stored inside the notebook
as a cell attachment, so the notebook stays one self-contained file (no image
folder to ship). Re-running replaces the cells it made before (they carry
metadata {"diagram": <name>}), so the script is safe to run again.

Only labs/*.ipynb get diagrams; labs/solutions/ stay lean because the lab
files ship in a ConfigMap, which has a 1 MiB limit.

Needs matplotlib and pillow (not installed on the Proxmox host, so use a venv):
    python3 -m venv /tmp/v && /tmp/v/bin/pip install matplotlib pillow
    /tmp/v/bin/python tools/diagrams.py            # embed
    /tmp/v/bin/python tools/diagrams.py --png out/  # also write the PNGs
"""
import base64
import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure                     # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image                                     # noqa: E402

# Same colours as labs/viz.py, so the diagrams match the live plots.
BLUE, BLUE_LIGHT, ORANGE, RED, GREY = (
    "#257de0", "#9dc8f7", "#f47230", "#ec4647", "#9c9c9c")
INK, PAPER, GREEN = "#222222", "#f4f4f4", "#2ea44f"
LABS = Path(__file__).resolve().parent.parent / "labs"


def canvas(w, h):
    """A blank figure whose axes use data units = inches, origin bottom-left."""
    fig = Figure(figsize=(w, h), dpi=110)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, fc, ec="white", lw=1.0, text=None, color=INK,
        size=9, round_=False, **kw):
    if round_:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,"
                                    "rounding_size=0.08", fc=fc, ec=ec, lw=lw))
    else:
        ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw))
    if text is not None:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                color=color, fontsize=size, **kw)


def arrow(ax, x0, y0, x1, y1, text=None, color=INK, size=9, dy=0.12):
    ax.annotate("", (x1, y1), (x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, text, ha="center",
                va="bottom", fontsize=size, color=color, family="monospace")


# ---------------------------------------------------------------- lab 00
def cpu_vs_gpu():
    fig, ax = canvas(9, 3.6)
    ax.text(2.2, 3.35, "CPU: a few clever workers", ha="center",
            fontsize=12, weight="bold")
    box(ax, 0.3, 0.55, 3.8, 2.5, PAPER, ec=GREY, round_=True)
    for i in range(8):
        r, c = divmod(i, 4)
        box(ax, 0.55 + c * 0.88, 1.85 - r * 1.05, 0.72, 0.85, BLUE,
            text="core", color="white", size=8, round_=True)
    ax.text(2.2, 0.25, "each core is fast and smart,\nbut there are only a "
            "few dozen", ha="center", va="center", fontsize=9)

    ax.text(6.75, 3.35, "GPU: a stadium of simple workers", ha="center",
            fontsize=12, weight="bold")
    box(ax, 4.75, 0.55, 4.0, 2.5, PAPER, ec=GREY, round_=True)
    for r in range(14):
        for c in range(30):
            box(ax, 4.9 + c * 0.125, 0.7 + r * 0.163, 0.1, 0.13, ORANGE,
                ec="none")
    ax.text(6.75, 0.25, "each core is simple, but there are thousands\n"
            "(MI50: 3,840), all working at the same time", ha="center",
            va="center", fontsize=9)
    return fig, ("Lab 00: a CPU has a few big cores; a GPU has thousands of "
                 "small ones")


def copy_to_gpu():
    fig, ax = canvas(9, 2.6)
    box(ax, 0.3, 0.5, 3.0, 1.6, PAPER, ec=BLUE, lw=2, round_=True)
    ax.text(1.8, 1.85, "CPU side  (computer RAM)", ha="center",
            fontsize=10, weight="bold", color=BLUE)
    box(ax, 0.6, 0.75, 1.1, 0.75, BLUE, text="a", color="white", size=12)
    box(ax, 1.9, 0.75, 1.1, 0.75, BLUE, text="b", color="white", size=12)

    box(ax, 5.7, 0.5, 3.0, 1.6, PAPER, ec=ORANGE, lw=2, round_=True)
    ax.text(7.2, 1.85, "GPU side  (its own 32 GB memory)", ha="center",
            fontsize=10, weight="bold", color=ORANGE)
    box(ax, 6.0, 0.75, 1.1, 0.75, ORANGE, text="a_gpu", color="white")
    box(ax, 7.3, 0.75, 1.1, 0.75, ORANGE, text="b_gpu", color="white")

    arrow(ax, 3.45, 1.45, 5.55, 1.45, '.to("cuda")')
    arrow(ax, 5.55, 0.9, 3.45, 0.9, ".cpu()", dy=-0.42)
    ax.text(4.5, 0.15, "The GPU can only work on numbers in its own memory, "
            "so we copy them over first.", ha="center", fontsize=9)
    return fig, "Lab 00: copying the matrices into the GPU's own memory"


# ---------------------------------------------------------------- lab 01
def loop_vs_programs():
    fig, ax = canvas(9, 3.7)
    n = 20
    ax.text(0.3, 3.4, "CPU loop: one worker, one number at a time",
            fontsize=11, weight="bold")
    for i in range(n):
        box(ax, 0.3 + i * 0.42, 2.55, 0.4, 0.5, BLUE if i < 6 else PAPER,
            ec=GREY, text=str(i), size=7,
            color="white" if i < 6 else INK)
    arrow(ax, 0.35, 2.4, 2.75, 2.4, "for i in range(n): ...", size=8,
          dy=-0.3)
    ax.text(3.0, 2.2, "← still going…", fontsize=8, color=GREY)

    ax.text(0.3, 1.5, "GPU kernel: many programs, all at the same time, "
            "each takes a chunk of BLOCK numbers", fontsize=11, weight="bold")
    for i in range(n):
        p = i // 4
        box(ax, 0.3 + i * 0.42, 0.65, 0.4, 0.5,
            BLUE if p % 2 == 0 else BLUE_LIGHT, ec="white", text=str(i),
            size=7, color="white" if p % 2 == 0 else INK)
    for p in range(5):
        ax.text(0.3 + p * 1.68 + 0.84, 0.35, f"program {p}\n(pid = {p})",
                ha="center", va="center", fontsize=8)
    return fig, ("Lab 01: a loop does one number at a time; a kernel starts "
                 "many programs that each take a chunk")


def offsets_and_mask():
    fig, ax = canvas(9, 3.4)
    ax.text(0.3, 3.1, "Zoom in on the LAST program: pid = 9, BLOCK = 1024, "
            "n = 10,000", fontsize=11, weight="bold")
    # offsets row
    ax.text(0.3, 2.45, "offsets", fontsize=10, family="monospace",
            va="center")
    labels = ["9216", "9217", "9218", "…", "9999", "10000", "…", "10239"]
    keep = [True, True, True, True, True, False, False, False]
    x = 1.6
    for lab, k in zip(labels, keep):
        box(ax, x, 2.2, 0.82, 0.5, BLUE if k else "white",
            ec="white" if k else RED, lw=1.5, text=lab,
            color="white" if k else RED, size=8, family="monospace")
        x += 0.88
    ax.text(1.6, 2.85, "start = pid × BLOCK = 9 × 1024 = 9216", fontsize=8,
            color=GREY)
    # mask row
    ax.text(0.3, 1.45, "mask", fontsize=10, family="monospace", va="center")
    x = 1.6
    for lab, k in zip(labels, keep):
        box(ax, x, 1.2, 0.82, 0.5, GREEN if k else RED,
            text=("…" if lab == "…" else ("True" if k else "False")),
            color="white", size=8, family="monospace")
        x += 0.88
    ax.text(1.6, 0.95, "mask = \"is this offset still inside the list?\"  "
            "(offset < n)", fontsize=8, color=GREY, va="top")
    ax.text(0.3, 0.3, "784 slots are real numbers (green). The last 240 "
            "would be past the end of the list (red):\nthe mask tells "
            "tl.load / tl.store to leave those alone.", fontsize=9,
            va="center")
    return fig, ("Lab 01: offsets are the positions one program handles; the "
                 "mask switches off the ones past the end")


def grid_launch():
    fig, ax = canvas(9, 2.7)
    box(ax, 0.3, 1.0, 2.2, 0.8, PAPER, ec=INK, round_=True,
        text="add_kernel[grid](...)", family="monospace", size=9)
    ax.text(1.4, 0.7, "grid = how many\nprograms to start", ha="center",
            va="top", fontsize=8, color=GREY)
    arrow(ax, 2.6, 1.4, 3.3, 1.4)
    for p in range(10):
        box(ax, 3.4 + p * 0.55, 1.0, 0.5, 0.8,
            BLUE if p % 2 == 0 else BLUE_LIGHT, text=str(p), size=9,
            color="white" if p % 2 == 0 else INK, round_=True)
    ax.text(6.15, 2.05, "10,000 ÷ 1024 = 9.77  →  round UP  →  10 programs",
            ha="center", fontsize=10, weight="bold")
    ax.text(6.15, 0.6, "every program runs the SAME kernel code; only its "
            "pid (0…9) is different.\nRound down to 9 and the last 784 "
            "numbers never get added.", ha="center", va="top", fontsize=8)
    return fig, ("Lab 01: the grid says how many programs to start; round up "
                 "so nothing is left out")


# ---------------------------------------------------------------- lab 02
def dot_product():
    fig, ax = canvas(9, 3.75)
    s = 0.36
    def mat(x0, y0, rows, cols, name, hi_row=None, hi_col=None, hi_cell=None):
        for r in range(rows):
            for c in range(cols):
                fc = PAPER
                if hi_row == r or hi_col == c:
                    fc = BLUE
                if hi_cell == (r, c):
                    fc = ORANGE
                box(ax, x0 + c * s, y0 + (rows - 1 - r) * s, s, s, fc,
                    ec=GREY, lw=0.5)
        ax.text(x0 + cols * s / 2, y0 + rows * s + 0.12, name, ha="center",
                fontsize=11, weight="bold")
    mat(0.4, 0.8, 5, 6, "A", hi_row=1)
    ax.text(2.85, 1.7, "@", fontsize=16, ha="center", va="center")
    mat(3.3, 0.8 - 0.18, 6, 5, "B", hi_col=3)
    ax.text(5.6, 1.7, "=", fontsize=16, ha="center", va="center")
    mat(6.0, 0.8, 5, 5, "C", hi_cell=(1, 3))
    ax.text(4.5, 0.25, "C[1, 3] = row 1 of A  ×  column 3 of B, matched up "
            "number by number, then all added together", ha="center",
            fontsize=9)
    ax.text(0.4, 3.5, "One number of C uses a whole row of A and a whole "
            "column of B", fontsize=11, weight="bold")
    return fig, ("Lab 02: each number in C is a row of A dotted with a "
                 "column of B")


def row_major():
    fig, ax = canvas(9, 3.5)
    ax.text(0.3, 3.2, "Memory is one long line: a matrix is stored row "
            "after row", fontsize=11, weight="bold")
    K = 4
    cols = [BLUE, BLUE_LIGHT, ORANGE]
    for r in range(3):
        for k in range(K):
            fc = cols[r]
            box(ax, 0.5 + k * 0.6, 1.7 - r * 0.55, 0.58, 0.5, fc,
                text=f"[{r},{k}]", size=8,
                color="white" if fc != BLUE_LIGHT else INK)
    ax.text(1.7, 2.35, "A  (3 × K, K = 4)", ha="center", fontsize=10)
    arrow(ax, 3.1, 1.2, 3.7, 1.2)
    for i in range(12):
        r, k = divmod(i, K)
        fc = cols[r]
        box(ax, 3.8 + i * 0.42, 1.0, 0.4, 0.5, fc, text=str(i), size=8,
            color="white" if fc != BLUE_LIGHT else INK)
    ax.text(6.3, 1.7, "address offset from a_ptr", ha="center", fontsize=9,
            color=GREY)
    box(ax, 3.8 + 6 * 0.42, 1.0, 0.4, 0.5, "none", ec=INK, lw=2.2)
    ax.text(6.3, 0.6, "A[1, 2] lives at  1 × K + 2 = 6", ha="center",
            fontsize=10, family="monospace")
    ax.text(4.5, 0.15, "In general:  A[r, k]  is at  a_ptr + r * K + k     "
            "(skip r whole rows, then k more)", ha="center", fontsize=9,
            family="monospace")
    return fig, ("Lab 02: row-major memory, the address of A[r, k] is "
                 "r * K + k")


def broadcast_addresses():
    fig, ax = canvas(9, 3.8)
    ax.set_ylim(0, 3.8)
    ax.text(0.3, 3.5, "How one line of code builds a whole tile of "
            "addresses (the A load, K = 8)", fontsize=11, weight="bold")
    rows, ks, K = [4, 5, 6], [0, 1, 2, 3], 8
    s = 0.5
    # column vector
    ax.text(0.95, 2.95, "rows[:, None] * K", ha="center", fontsize=9,
            family="monospace")
    for i, r in enumerate(rows):
        box(ax, 0.7, 2.2 - i * s, s, s, BLUE, text=str(r * K), color="white",
            size=9)
    ax.text(0.95, 1.12, "rows stood up\nas a column", ha="center",
            va="top", fontsize=8, color=GREY)
    ax.text(1.75, 1.7, "+", fontsize=18, ha="center", va="center")
    # row vector
    ax.text(3.3, 2.95, "(k0 + ks)[None, :]", ha="center", fontsize=9,
            family="monospace")
    for j, k in enumerate(ks):
        box(ax, 2.3 + j * s, 2.2, s, s, ORANGE, text=str(k), color="white",
            size=9)
    ax.text(3.3, 1.95, "ks laid out\nas a row", ha="center", va="top",
            fontsize=8, color=GREY)
    ax.text(4.9, 1.7, "=", fontsize=18, ha="center", va="center")
    # grid
    ax.text(6.55, 2.95, "a 3 × 4 grid of addresses", ha="center",
            fontsize=9)
    for i, r in enumerate(rows):
        for j, k in enumerate(ks):
            box(ax, 5.55 + j * s, 2.2 - i * s, s, s, BLUE_LIGHT,
                text=str(r * K + k), size=9)
    ax.text(6.55, 1.12, "every row number meets every k:\nexactly the "
            "addresses of a 3 × 4 tile of A", ha="center", va="top",
            fontsize=8, color=GREY)
    ax.text(4.5, 0.12, "tl.load(a_ptr + that grid) reads the whole tile in "
            "one go. B's load works the same way, with k going down and "
            "cols going across.", ha="center", fontsize=8)
    return fig, ("Lab 02: [:, None] and [None, :] turn two lists into a grid "
                 "of addresses")


# ---------------------------------------------------------------- lab 03
def tile_tradeoff():
    fig, ax = canvas(9, 3.85)
    panels = [(16, "small tiles (16 × 16)", "tiny programs: each re-reads "
               "A and B\nfrom far memory again and again", GREY),
              (64, "medium tiles (64 × 64)", "enough programs to keep the GPU "
               "busy,\nand each reuses what it loads: often wins", GREEN),
              (128, "big tiles (128 × 128)", "each program needs lots of fast "
               "on-chip\nmemory, so fewer fit on the GPU at once", GREY)]
    ax.text(4.5, 3.62, "the same 256 × 256 corner of C, cut three ways  "
            "(program counts are for the whole 2048 × 2048 race)",
            ha="center", fontsize=9, color=GREY)
    for i, (t, title, note, col) in enumerate(panels):
        x0 = 0.35 + i * 2.95
        ax.text(x0 + 1.15, 3.3, title, ha="center", fontsize=11,
                weight="bold", color=INK if col == GREY else GREEN)
        n = 256 // t
        size = 2.3 / n
        for r in range(n):
            for c in range(n):
                box(ax, x0 + c * size, 0.85 + r * size, size, size,
                    BLUE if (r + c) % 2 == 0 else BLUE_LIGHT, ec="white",
                    lw=0.4)
        ax.text(x0 + 1.15, 0.62, f"{(2048 // t) ** 2:,} programs",
                ha="center", fontsize=9, weight="bold")
        ax.text(x0 + 1.15, 0.38, note, ha="center", va="top", fontsize=8)
    return fig, ("Lab 03: why tile size matters, too small or too big both "
                 "lose")


# ---------------------------------------------------------------- embed
# (notebook, diagram, insert AFTER the first cell whose source starts with
#  this text, intro text for the cell)
PLAN = [
    ("00_hello_gpu.ipynb", copy_to_gpu, "## Two big matrices",
     "What `.to(\"cuda\")` does:"),
    ("00_hello_gpu.ipynb", cpu_vs_gpu, "## The race",
     "Why the GPU should win:"),
    ("01_vector_add.ipynb", loop_vs_programs, "# Lab 01",
     "The big idea, in one picture:"),
    ("01_vector_add.ipynb", offsets_and_mask, "## The kernel (TODO 1 and 2)",
     "What TODO 1 and 2 compute, for the red program in the picture above:"),
    ("01_vector_add.ipynb", grid_launch, "## Starting the programs (TODO 3)",
     "What the grid in TODO 3 means:"),
    ("02_matmul.ipynb", dot_product, "# Lab 02", "What one number of C is:"),
    ("02_matmul.ipynb", row_major, "## The kernel (TODO 1, 2, 3)",
     "First, where a number lives in memory:"),
    ("02_matmul.ipynb", broadcast_addresses, "## The kernel (TODO 1, 2, 3)",
     "Then, how the A load in the kernel reads a whole tile at once "
     "(you write the B load the same way in TODO 2):"),
    ("03_race.ipynb", tile_tradeoff, "# Lab 03",
     "What you are racing:"),
]


def png_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    img = img.quantize(colors=48, method=Image.Quantize.MEDIANCUT)
    out = io.BytesIO()
    img.save(out, format="PNG", optimize=True)
    return out.getvalue()


def main():
    png_dir = None
    if "--png" in sys.argv:
        png_dir = Path(sys.argv[sys.argv.index("--png") + 1])
        png_dir.mkdir(parents=True, exist_ok=True)
    books = {}
    for nb_name, draw, _, _ in PLAN:
        if nb_name not in books:
            nb = json.loads((LABS / nb_name).read_text())
            nb["cells"] = [c for c in nb["cells"]
                           if "diagram" not in c.get("metadata", {})]
            books[nb_name] = nb
    total = 0
    for nb_name, draw, anchor, intro in PLAN:
        nb = books[nb_name]
        fig, alt = draw()
        data = png_b64(fig)
        if png_dir:
            (png_dir / f"{draw.__name__}.png").write_bytes(data)
        total += len(data)
        fname = f"{draw.__name__}.png"
        cell = {
            "cell_type": "markdown",
            "metadata": {"diagram": draw.__name__},
            "attachments": {fname: {"image/png":
                                    base64.b64encode(data).decode()}},
            "source": [f"{intro}\n", "\n", f"![{alt}](attachment:{fname})"],
        }
        if nb.get("nbformat_minor", 0) >= 5:
            cell["id"] = f"diagram-{draw.__name__}".replace("_", "-")
        idx = next(i for i, c in enumerate(nb["cells"])
                   if "".join(c["source"]).startswith(anchor))
        # after the anchor and after any diagram cells already placed there
        idx += 1
        while (idx < len(nb["cells"])
               and "diagram" in nb["cells"][idx].get("metadata", {})):
            idx += 1
        nb["cells"].insert(idx, cell)
        print(f"{nb_name:22s} {draw.__name__:20s} {len(data) / 1024:5.1f} KiB")
    for nb_name, nb in books.items():
        (LABS / nb_name).write_text(json.dumps(nb, indent=1,
                                               ensure_ascii=False) + "\n")
    print(f"total {total / 1024:.0f} KiB of PNG "
          f"(~{total * 4 / 3 / 1024:.0f} KiB in the ConfigMap)")


if __name__ == "__main__":
    main()
