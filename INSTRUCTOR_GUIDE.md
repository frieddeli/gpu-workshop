# GPU Kernel Workshop: Instructor Guide

Triton on 4x AMD Instinct MI50, about 30 students, about 2 hours.

This guide is for you, the instructor. It assumes you know Python and have
**not** written a GPU kernel before. Read it in this order:

1. **Concepts in plain words.** Read this once, slowly.
2. **Self-study path.** Do the labs yourself, the day before or earlier.
3. **Per-lab teaching notes.** Every answer, the expected output, and common mistakes.
4. **Run-of-show.** A 2-hour timetable.
5. **Student onboarding slide text and pairs.** Copy the slide onto a slide.
6. **Troubleshooting table.**
7. **Day-before checklist.**

**How students work (changed 2026-12-06):**

- The **main path is Jupyter notebooks in VS Code**. Students connect with
  VS Code's **Remote-SSH** extension and open `00_hello_gpu.ipynb` to
  `03_race.ipynb`. Pictures show up inside the notebook.
- Students work **in pairs**: one laptop, one notebook open at a time. Section
  5.2 explains why (memory).
- The notebooks are the **only** path. The terminal `.py` labs are gone.
  Someone without VS Code pairs up with a person who has it.
- The notebooks hold small explainer pictures too: CPU vs GPU, copying to the
  GPU, loop vs programs, offsets and mask, the grid launch, the dot product,
  row-major memory, broadcasting addresses and the tile-size tradeoff.

Where the files live:

| What | Where |
|---|---|
| Source of truth (edit here) | Proxmox host: `~/gemini-ops/gpu-workshop/` (`labs/`, `deploy.sh`, `stress_notebooks.sh`) |
| Clean copy inside the student box | `/opt/gpu-workshop/labs/` (this guide is at `/opt/gpu-workshop/INSTRUCTOR_GUIDE.md`) |
| Each student's (or pair's) own copy | `~/labs/<name>/` inside the student box: `0X_*.ipynb`, `viz.py`, `solutions/` |

> Students can read `/opt/gpu-workshop/` too, so they can read this guide.
> That's fine, because the answers are also in `solutions/`. Never put the SSH
> password in this file or on a slide that gets shared afterwards.

All the numbers in this guide come from real runs on this server on
2026-12-05 and 2026-12-06. They are not made up. (Some example outputs were
captured from the former terminal labs; the notebooks print the same lines and
draw the pictures as inline plots instead of text bars.)

---

## 1. Concepts in plain words

### 1.1 CPU vs GPU

A **CPU** is a few very clever workers. A **GPU** is a stadium full of simple
workers who all do the same thing at the same time.

```
 CPU: 16 strong cores (32 threads)      GPU (one MI50): 3,840 small cores
 +----+----+----+----+                  ..................................
 | C  | C  | C  | C  |                  ..................................
 +----+----+----+----+                  ..................................
 | C  | C  | C  | C  |   (16 in all)    ..................................
 +----+----+----+----+                  ..................................
 Good at: one hard job with             Good at: the SAME small job on
 lots of if/else, fast.                 millions of numbers at once.
```

Lab 00 multiplies two 2048x2048 tables of numbers ("matrices") on both. This is
real output from this server:

```
CPU ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇ 1837.70
GPU  2.29
The GPU was 803× faster.
```

(The exact speed-up changes from run to run, usually somewhere between 700x and
900x. The CPU side is held back on purpose: every login gets `OMP_NUM_THREADS=4`
so that 30 students don't fight over the CPU.)

**Why does a matrix multiply suit a GPU?** Each answer number is its own small
sum that doesn't depend on any other answer number. A 2048x2048 multiply has
about 8.6 billion multiply-and-add steps, all independent, so all those GPU
cores can work at the same time.

A few words you will hear:

- **CUDA:** NVIDIA's name for "talk to the GPU". PyTorch uses the word `"cuda"`
  even on AMD GPUs, so `device="cuda"` is correct here. It's just a name.
- **ROCm / HIP:** AMD's version of CUDA. `HIP_VISIBLE_DEVICES` picks which GPU
  you can see.
- **Triton:** a way to write GPU code in Python. You don't need C++.
- **PyTorch:** a Python library for working with big lists and tables of numbers
  ("tensors"). In the labs it is the **answer key**: we compare our result with
  PyTorch's.

### 1.2 What is a kernel?

A **kernel** is a function that runs on the GPU. In Triton it's a normal
Python function with `@triton.jit` on top. `jit` means "compile it to GPU code
the first time it's used". That's why the first run says
`compiling your kernel… (first time takes a few seconds)`.

The big idea is that **you don't write a loop**. On a CPU you'd write:

```python
for i in range(n):
    out[i] = x[i] + y[i]
```

On a GPU you write the code for **one chunk of the work**. The GPU then runs
many copies of it at once, and each copy picks a different chunk.

### 1.3 Programs, the grid, and `pid`

Triton calls each copy a **program**. CUDA calls the same thing a "block" or
"thread block". Every program runs the same code, but each one gets its own
number, the **program id** (`pid = tl.program_id(0)`). The program uses its pid
to work out which chunk is its own.

The **grid** is how many programs you start. You write it in square brackets
when you launch the kernel:

```python
add_kernel[grid](x, y, out, n, BLOCK=BLOCK)   # grid = (10,) -> 10 programs
```

Lab 01 adds two lists of `n = 10,000` numbers, with `BLOCK = 1024` numbers per
program:

```
 the list:  0 ...................................................... 9,999
           +--------+--------+--------+-- ... --+--------+-------+xxx+
           | pid 0  | pid 1  | pid 2  |         | pid 8  | pid 9 |xxx|
           +--------+--------+--------+-- ... --+--------+-------+xxx+
            0..1023  1024..   2048..             8192..   9216..  past
                     2047     3071               9215     9999    the end
```

- Program `pid` starts at `pid * BLOCK`.
- `tl.arange(0, BLOCK)` is the list `[0, 1, 2, ..., 1023]`.
- So program `pid` handles the **offsets** `pid * BLOCK + [0, 1, ..., 1023]`.
  For example, program 2 handles 2048, 2049, ..., 3071.

Inside a program, Triton works on **the whole chunk of 1024 numbers in one go**.
`x + y` adds all 1024 pairs at once. There is still no loop.

### 1.4 The mask: don't walk off the end

10 programs x 1024 = 10,240 slots, but there are only 10,000 real numbers. The
last program (pid 9) covers 9,216 ... 10,239, so its last **240** slots are past
the end of the list (the `xxx` above). Reading or writing there would touch
somebody else's memory.

A **mask** is a list of True/False values, one per slot: `mask = offsets < n`.
`tl.load(..., mask=mask)` and `tl.store(..., mask=mask)` skip the slots marked
False.

```
 program 9 offsets: 9216 9217 ... 9999 | 10000 10001 ... 10239
 mask (offs < n):   True True ... True | False False ... False
                                         ^ switched off
```

The number of programs is `n / BLOCK` **rounded up**:
`triton.cdiv(10000, 1024) = 10`. Plain `10000 // 1024` rounds down to 9, and
the last 784 numbers would never be added.

### 1.5 Memory: far and big, or near and small

```
            GPU chip
  +-------------------------------+
  |  cores   cores   cores  ...   |
  |  [fast on-chip memory, tiny]  |   <- quick to read, but tiny compared to VRAM
  +---------------+---------------+
                  |  a long road (slow compared to the maths)
  +---------------+---------------+
  |   HBM2 "VRAM": 32 GB per MI50  |  <- big, but every trip costs time
  +-------------------------------+
```

- `x_ptr` is a **pointer**: the address where list `x` starts in GPU memory.
  `x_ptr + 5` is the address of `x[5]`, and `x_ptr + offsets` is a whole list
  of addresses.
- `tl.load` brings numbers from big memory onto the chip. `tl.store` writes them
  back.
- The GPU can do maths far faster than it can fetch numbers. So the trick in
  fast kernels is to **fetch each number once and use it many times**. That is
  what tiling does.

### 1.6 Matrix multiply and tiling

`C = A @ B`. Each number `C[r, c]` is row `r` of A "dotted" with column `c` of B:
multiply the pairs and add them all up.

```
        B (K x N)
        . . | . .
        . . | . .                C[r, c] = A[r,0]*B[0,c] + A[r,1]*B[1,c]
        . . | . .                        + ... + A[r,K-1]*B[K-1,c]
        . . | . .
 A (M x K)  col c        C (M x N)
 . . . . .            . . . . .
 - - - - -  row r --> . . X . .   X = C[r, c]
 . . . . .            . . . . .
```

The naive way computes each `C[r, c]` on its own, so it fetches row `r` of A
N times and column `c` of B M times. That is a lot of trips down the long road.

**Tiling:** cut C into square **tiles** (64x64 in lab 02). Each tile is one
program. One program needs a strip of 64 rows of A and a strip of 64 columns of
B. It fetches each number of those strips once, and every fetched number gets
used 64 times.

```
                        B: a BN-wide column strip
                          +----+
                          |    | <- step through K
                          |    |    in chunks of BK
                          +----+
 A: a BM-tall row strip
 +------------------+     +----+
 |  ->  ->  ->  ->  |     | ** |  ** = this program's tile of C (BM x BN)
 +------------------+     +----+
   walk along K in chunks of BK
```

The strips are long (K = 1024 numbers) and won't fit on the chip in one go. So
the program **walks along K** in small steps of `BK = 32`. At each step it
loads a small BMxBK piece of A and a BKxBN piece of B, multiplies them with
`tl.dot`, and adds the result into a running total called `acc`, the
**accumulator**:

```
 acc = 0
 for k0 in 0, 32, 64, ..., 992:            (32 steps)
     a = A[tile rows, k0 : k0+32]          64 x 32 piece
     b = B[k0 : k0+32, tile cols]          32 x 64 piece
     acc = acc + a @ b                     64 x 64
 store acc into C's tile
```

For lab 02 (1024x1024, 64x64 tiles) that is 16 x 16 = **256 programs**, in a
2-D grid: `pid_m` picks the tile row and `pid_n` picks the tile column.

### 1.7 Why does tile size matter? (lab 03)

- **Tiny tiles (16x16):** many small programs. Each fetched number is reused
  only 16 times, so most of the time is spent fetching.
- **Huge tiles (128x128):** lots of reuse, but each program needs so much fast
  on-chip memory that fewer programs fit on the GPU at once. If the tiles are
  too big, the kernel won't even run (lab 03 reports "tiles too big for the
  GPU's fast on-chip memory").
- **Middle sizes usually win.** Real run on an idle MI50, 2048x2048 matmul:

```
PyTorch    ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇ 7.39
16×16×16   ▇▇▇▇▇▇▇ 1.05
16×16×32   ▇▇▇▇▇▇▇ 1.02
32×32×16   ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇ 2.86
32×32×32   ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇ 3.03
64×64×16   ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇ 5.32
64×64×32   ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇ 4.50
128×128×16 ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇ 4.90
128×128×32 ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇ 4.55
PASS race finished. Fastest tile: 64×64×16 at 5.32 TFLOPS = 72% of PyTorch.
```

**TFLOPS** means trillions of maths operations per second. Longer bars are
better. A 2048x2048 multiply is 2 x 2048³ ≈ 17 billion operations (one multiply
plus one add per step).

This is a great talking point: **with the best tile size, a 25-line kernel
written by a beginner gets about 70% of PyTorch's hand-tuned speed** (72% in
the run above; other sizes get much less). PyTorch's library does more
tricks, such as tuned tile shapes and smarter memory layouts.

### 1.8 Words cheat sheet

| Word | One-line meaning |
|---|---|
| kernel | a function that runs on the GPU, many copies at once |
| program (CUDA: block) | one copy of the kernel; it handles one chunk |
| pid / `tl.program_id(0)` | "which copy am I?", a number 0, 1, 2, ... |
| grid | how many programs to start, e.g. `(10,)` or `(16, 16)` |
| BLOCK | how many numbers one program handles |
| offsets | the list of positions this program works on |
| mask | True/False per slot; False = don't touch (past the end) |
| pointer (`x_ptr`) | the memory address where a list starts |
| `tl.load` / `tl.store` | read from / write to GPU memory |
| tile | a small square piece of a matrix |
| accumulator (`acc`) | running total that the K-walk adds into |
| `tl.dot(a, b)` | multiply two small tiles (matrix multiply) |
| compile / jit | turning the Python kernel into GPU code (first run only) |
| VRAM / HBM2 | the GPU's own big memory (32 GB per MI50) |
| TFLOPS | trillions of maths operations per second |
| row-major | a matrix stored row after row: `A[r, k]` is at `r * K + k` |

---

## 2. Self-study path (for you, before the workshop)

Allow about 75 minutes (the labs below add up to about 65, plus connecting
and reading section 1 next to the code). Do it **as a student would**, in VS
Code with the notebooks.

1. Connect like a student (the full steps are on the section 5.3 slide):
   VS Code ▸ Remote-SSH ▸ Connect to Host ▸ `student@student-gpu` ▸ Linux ▸
   password. Then Terminal ▸ New Terminal. At `Your name? >` type `ray-test`,
   not your real first name, so you don't clash with a student.
2. File ▸ Open Folder ▸ `/home/student/labs/ray-test`. Open
   `00_hello_gpu.ipynb`, pick the kernel "Python 3" if asked, and run the first
   cell with Shift+Enter. It prints `Hi ray-test — you're on GPU <n>`.
3. How a notebook works, in one line: edit a cell, press **Shift+Enter** to run
   it, then run the "Run it!" cell again. **Ctrl+S saves.** VS Code doesn't
   save notebooks by itself.
4. When you finish a lab, use **Restart** (top of the notebook) or close the
   notebook, so its kernel stops and gives its memory back. (The notebooks say
   "Kernel ▸ Restart"; in VS Code it's the Restart button on the notebook's
   toolbar.)

### Lab 00 (5 min)

Notebook `00_hello_gpu.ipynb` (Run All is fine).

**Notice:** the CPU bar against the tiny GPU bar, and the "GPU:" line
(`AMD Instinct MI60 / MI50`). `HIP_VISIBLE_DEVICES=<n>` is the one GPU the
login gave you. Run it twice: the second run's numbers change a bit. Timings
always wobble.

### Lab 01 (20 min)

1. Run the unfilled notebook first (Run All). Look at the strip picture and
   the friendly `FAIL: TODO not filled in` message in the "Run it!" cell.
   Students will see exactly this.
2. Fill in TODO(1), (2) and (3) (answers and cell locations in section 3) and
   get `PASS`. Remember to re-run each cell you edit before the "Run it!" cell.
3. Experiments that teach the most:
   - Set `mask = offsets <= n` (off by one). You get
     `FAIL ✗ your kernel wrote past the end of the list!`
   - Set `grid = (n // BLOCK,)` (rounds down). Program 9 never runs, and you get
     `FAIL ✗ doesn't match PyTorch (biggest difference nan)`.
   - Set `N = 10_240` (in the "How the list is split" cell). The red `×` part of the picture disappears, because the list
     now fits exactly.
   - Set `BLOCK = 512`. The picture now shows 20 programs.
4. Put it back the way it was. If you get lost, get a fresh copy:
   `cp /opt/gpu-workshop/labs/01_vector_add.ipynb .`, typed in the
   VS Code terminal inside your folder. Close the notebook first, and note this
   overwrites your version.

### Lab 02 (30 min)

1. Run the unfilled notebook and look at the tile grid ("Idea 1" cell; the
   highlighted tile is program `(pid_m=2, pid_n=5)`) and the K-walk picture
   ("Idea 2" cell).
2. Read the **A load** line carefully. It's the worked example:
   `rows[:, None]` turns the rows into a column, and `(k0 + ks)[None, :]` lays
   the k's out as a row. Python's "broadcasting" then makes a full grid of
   addresses:

   ```
   rows[:, None] * K   +   (k0+ks)[None, :]   =   BM x BK grid of addresses
       [r0*K]              [k0, k0+1, ...]        [r0*K+k0, r0*K+k0+1, ...]
       [r1*K]                                     [r1*K+k0, r1*K+k0+1, ...]
       [ ... ]                                    [  ...                   ]
   ```

3. Fill in the TODOs, get `PASS`, and **save with Ctrl+S** (lab 03 reads the
   saved file).
4. Experiment: write `acc = tl.dot(a, b)` (forgetting to add). You get `FAIL`
   with a difference of about 160, because only the last K-step survives.
   Put it back and save again before lab 03.

### Lab 03 (10 min)

1. Fill in `CONFIGS` with 4+ tile sizes, guess the winner, run it. It takes
   about 10–15 s on a quiet GPU.
2. Notice the first lines: `Your kernel from 02_matmul.ipynb works - racing
   YOURS!`. The notebook takes **your** `matmul_kernel` and `matmul` from
   `02_matmul.ipynb` **as last saved**. If that isn't saved or isn't finished,
   it prints a yellow notice and races the kernel from
   `solutions/02_matmul.ipynb`. This means nobody gets stuck on lab 03.
3. See the saving effect for yourself: break a TODO in 02 but **don't** save,
   then run 03. It still races your last saved (working) version. Students hit
   the same thing the other way round: they finish 02, forget Ctrl+S, and 03
   races the solution.

### Handy instructor tricks

- The finished notebooks are in every student folder:
  `solutions/01_vector_add.ipynb` and so on. To help a pair, open theirs and
  the solution side by side in VS Code (right-click a tab ▸ Split Right) and
  compare the TODO lines. Just looking doesn't start a kernel; if you run the
  solution, restart or close it afterwards to free its memory.
- In a notebook, run `%env WORKSHOP_DEBUG=1` in any cell, then re-run the
  failing cell, to see the full Python error instead of the friendly short
  one.
- Line numbers in the friendly FAIL messages count from the top of the
  **cell**. VS Code hides cell line numbers by default: click in the cell and
  press `L` (or set `notebook.lineNumbers` to `on`).
- `diff` on `.ipynb` files works but is hard to read; use the side-by-side
  view instead.

---

## 3. Per-lab teaching notes

Every student notebook has `# Hint:` comments directly above
each `# TODO(n)`. If a student runs a lab with a TODO still unfilled
(`= ...`), they get a friendly message, not a crash.

In a notebook it appears under the "Run it!" cell. The line number counts from
the top of the cell that holds the TODO:

```
FAIL: TODO not filled in — look for TODO(1), TODO(2), TODO(3)
  in add_kernel, line 11: offsets = ...  # TODO(1)
    # Hint: program pid starts at number pid * BLOCK and handles BLOCK of them.
    #       tl.arange(0, BLOCK) is the list [0, 1, 2, ..., BLOCK-1].
  ...
⏹ fill in the TODO, run the edited cell, then this one again
```

Every lab checks its answer against PyTorch and prints `PASS ✓` or `FAIL ✗`
with a hint.

**Notebook layout.** Every notebook starts with a title, a "Start here" note,
and a **setup cell** (`import viz` / `viz.notebook_setup()`) that must run
first. It picks the pair's GPU from the folder name and prints
`Hi <name> — you're on GPU <n>`. Each TODO lives in its own cell under a
heading that says "(TODO …)". The cell numbers below count every cell from
the top, text cells included. Headings are easier to find, so point people at
those.

**The number one notebook mistake:** editing a cell and then running only the
"Run it!" cell. The edit doesn't count until the edited cell itself is run
(Shift+Enter). The FAIL message reminds them: "run the edited cell, then this
one again". Run All also works.

### Lab 00: Hello, GPU! (`00_hello_gpu.ipynb`), nothing to fill in

**Goal:** "wow" moment. Confirms each pair's login, GPU and Python all work.

**In the notebook:** cell 3 is the setup cell (`Hi <name> — you're on GPU
<n>`). Then "Is there a GPU?" prints the GPU name and `HIP_VISIBLE_DEVICES`,
"Two big matrices" makes the data, "The race" draws the CPU-vs-GPU bar chart
as a picture and prints the speed-up, and "Same answer?" prints `PASS ✓`. The
GPU number from the setup cell and the `HIP_VISIBLE_DEVICES` line should
match.

**Expected output (real notebook run, 2026-12-06).**
The text lines below appear under their cells; the CPU-vs-GPU bar chart is a
plot between them:

```
Hi alex-sam — you’re on GPU 2
GPU: AMD Instinct MI60 / MI50
HIP_VISIBLE_DEVICES = 2 (your GPU number on this server)
(bar chart: CPU vs GPU, milliseconds)
The GPU was 828× faster.
PASS ✓ matches PyTorch (biggest difference 7.2e-04)
```

**Talking points:**

- "MI60 / MI50" is just how the driver names this card.
- `biggest difference 6.4e-04` means the CPU and GPU answers are *almost* the
  same. The GPU adds numbers up in a different order, and computer arithmetic
  rounds slightly differently depending on the order. That's normal. This is
  why every lab compares with a small tolerance.
- With 30 people running it at once, the CPU part takes longer, so the
  speed-up looks even bigger. Every number varies; that's fine.

**Common problems:** `FAIL: no GPU found` should not happen. If it does, see
the troubleshooting table.

### Lab 01: Vector add (`01_vector_add.ipynb`), first kernel

**Goal:** understand pid → offsets → mask → grid. This is the most important
lab: everything later builds on it.

**The three answers (exactly as in `solutions/01_vector_add.ipynb`):**

| TODO | Notebook: where | Answer |
|---|---|---|
| TODO(1) | cell 9, under "The kernel (TODO 1 and 2)", line 11 | `offsets = pid * BLOCK + tl.arange(0, BLOCK)` |
| TODO(2) | cell 9, same cell, line 15 | `mask = offsets < n` |
| TODO(3) | cell 11, under "Starting the programs (TODO 3)", line 13 | `grid = (triton.cdiv(n, BLOCK),)` |

The notebook's "Run it!" cell is cell 13. The picture of the list is in cell 7
("How the list is split"), which is also where `N` and `BLOCK` are set.

How to explain each one:

- **TODO(1):** "Program 2 starts at 2 x 1024 = 2048 and takes 1024 numbers:
  2048, 2049, ..., 3071." Write it on the board for pid 0, 1, 2.
- **TODO(2):** "Keep only the slots that are inside the list." Point at the red
  `×` in their picture.
- **TODO(3):** "How many programs? 10,000 / 1024 = 9.77, so we need 10.
  `triton.cdiv` rounds up." The **trailing comma** matters: `(10,)` is a tuple,
  and `(10)` is just the number 10.

**Expected output (real notebook run of the solution, 2026-12-06).** Under the
"How the list is split" cell there's a plot of the list cut into programs
(program 9 in orange, the red `×` part past the end), then:

```
10 programs × 1024 = 10,240 slots, but only 10,000 are real numbers.
The last 240 slots are past the end: the mask switches them off.
Program 9 (orange) handles elements 9,216 … 9,999.
...
compiling your kernel… (first time takes a few seconds)
PASS ✓ matches PyTorch (biggest difference 0.0e+00)
```

The difference is exactly 0 here because adding two numbers gives the same
result on the CPU and the GPU.

**How the mask is checked:** the answer list has 1024 spare slots after the
end, filled with NaN ("not a number"). If any program writes into them, the lab
says so. The tester checked each mistake below for real:

| Student wrote | What they see | What to say |
|---|---|---|
| `mask = offsets <= n` (or a mask that's always True, like `offsets >= 0`) | `FAIL ✗ your kernel wrote past the end of the list!` / `hint: the mask (TODO 2) must switch off every offset >= n.` | "Is offset 10,000 a real number? The list goes 0 ... 9,999." |
| `grid = (n // BLOCK,)` | `FAIL ✗ doesn't match PyTorch (biggest difference nan)` | "That's 9 programs. Who adds numbers 9,216 to 9,999?" |
| `grid = triton.cdiv(n, BLOCK)` (no tuple) | `FAIL: your code stopped with TypeError:` / `object of type 'int' has no len()` | "The grid must be a tuple: add `( ... ,)`." |
| `offsets = pid + tl.arange(0, BLOCK)` (forgot `* BLOCK`) | `FAIL ✗ doesn't match PyTorch (biggest difference nan)` | "Program 1 should start at 1024, not at 1." |
| a typo such as `tl.arang` | `FAIL: your code stopped with CompilationError:` and the source line with a `^` under the mistake, then `AttributeError("module 'triton.language' has no attribute 'arang'")` | "Look at the `^` and the last line." |

`nan` in "biggest difference nan" means some answer slots were never written:
a program is missing or reading the wrong place.

### Lab 02: Tiled matrix multiply (`02_matmul.ipynb`)

**Goal:** 2-D grid of programs, tiles, the K-walk, and the accumulator.

**The answers (exactly as in `solutions/02_matmul.ipynb`):**

All four TODOs are in **one cell**: cell 12, under "The kernel (TODO 1, 2, 3)".

| TODO | Notebook: line in cell 12 | Answer |
|---|---|---|
| TODO(1) | 12 | `rows = pid_m * BM + tl.arange(0, BM)` |
| TODO(1) | 14 | `cols = pid_n * BN + tl.arange(0, BN)` |
| TODO(2) | 29 | `b = tl.load(b_ptr + (k0 + ks)[:, None] * N + cols[None, :])` |
| TODO(3) | 33 | `acc = acc + tl.dot(a, b)` |

Other notebook cells: "Sizes" (cell 6), "Idea 1: cut C into tiles" (cell 8,
tile picture), "Idea 2: walk along K" (cell 10, K-walk picture), "The wrapper
(nothing to fill in)" (cell 14), "Run it!" (cell 16). When it passes, the
last cell says **Save (Ctrl+S)**: lab 03 reads this notebook from disk.

How to explain each one:

- **TODO(1):** "Exactly lab 01's offsets, done twice: once for rows, once for
  columns." There is no mask because the sizes divide evenly into tiles (the
  `matmul()` function checks this).
- **TODO(2):** copy the A line and change it. The A load right above it is
  `a_ptr + rows[:, None] * K + (k0 + ks)[None, :]`. For B, **the k's go down**
  (`[:, None]`), **the cols go across** (`[None, :]`), and a row of B is N
  long, so multiply by N. The hint says `B[k, c] lives at b_ptr + k * N + c`.
- **TODO(3):** "acc is a running total. Each step ADDS one more piece." This is
  the accumulator idea from the K-walk picture.

**Expected output (real notebook run of the solution, 2026-12-06).** The tile
grid (program `(pid_m=2, pid_n=5)` in orange) and the K-walk are plots with no
text under them. The "Run it!" cell prints:

```
compiling your kernel… (first time takes a few seconds)
PASS ✓ matches PyTorch (biggest difference 3.8e-04)
```

**Common mistakes (each one tested for real):**

| Student wrote | What they see | What to say |
|---|---|---|
| `acc = tl.dot(a, b)` (no `acc +`) | `FAIL ✗ doesn't match PyTorch (biggest difference 1.6e+02)` | "Each step throws away the previous ones. Only the last 32 k's survive." |
| B with rows and columns swapped: `cols[:, None] * N + (k0 + ks)[None, :]` | `FAIL: your code stopped with CompilationError:` ... `^` under `tl.dot` ... `input and other must have equal reduction dimensions` | "Your B tile came out 64x32; `tl.dot` needs 32x64. k's go **down**." |
| B with `* K` instead of `* N` | **PASS**, because N = K = 1024 in this lab | "It works here by luck. A row of B is N long, so for non-square matrices `* K` is wrong." Only worth raising with fast students. |
| `rows`/`cols` without `pid_m * BM` / `pid_n * BN` | `FAIL ✗ doesn't match PyTorch` | "Every program is computing tile (0, 0)." |
| a typo inside the kernel | `CompilationError` with a `^` under the bad spot | "Look at the `^`." |

Lab 03 reuses this lab's kernel:

`03_race.ipynb` reads `02_matmul.ipynb` **as last saved** and
takes only the cells that define `@triton.jit` / `def matmul_kernel(` /
`def matmul(`. So students must keep those `def` lines as they are, and
**save** (Ctrl+S). It doesn't run their other cells.

### Lab 03: The tile-size race (`03_race.ipynb`)

**Goal:** see that tile size changes speed a lot, and compare with PyTorch.

**The answer:** TODO(1) is in cell 6 under "Pick your racers (TODO 1)", line 4
of that cell. It takes any list of `(BM, BN, BK)` tuples,
where BM and BN are 16, 32, 64 or 128, and BK is 16 or 32. The solution
(`solutions/03_race.ipynb`) races all eight square sizes:

```python
CONFIGS = [  # TODO(1)
    (16, 16, 16), (16, 16, 32),
    (32, 32, 16), (32, 32, 32),
    (64, 64, 16), (64, 64, 32),
    (128, 128, 16), (128, 128, 32),
]
```

Non-square choices like `(32, 64, 32)` also work. Before they run it, ask
everyone to **guess the winner**.

**Expected output:** see the race chart in section 1.7 (solution run, idle GPU:
`Fastest tile: 64×64×16 at 5.32 TFLOPS = 72% of PyTorch`). A student who
finished lab 02 sees `Your kernel works - racing YOURS!` first. Real output for
a student whose own kernel raced one size (the bars are a plot that updates as
each size finishes: PyTorch 7.39, 64×64×32 4.51 TFLOPS). The solution notebook
(2026-12-06) instead prints `compiling the solution kernel from lab 02…`,
`Racing the solution kernel.` and `Fastest tile: 64×64×16 at 5.33 TFLOPS = 71%
of PyTorch.`:

```
compiling your kernel from 02_matmul.ipynb… (first time takes a few seconds)
Your kernel works - racing YOURS!
PASS race finished. Fastest tile: 64×64×32 at 4.51 TFLOPS = 61% of PyTorch.
```

In the notebook the bars grow live as each size finishes.

**Things students will see, and what they mean:**

| They see | Meaning |
|---|---|
| `Notice: your lab 02 isn't finished yet (02_matmul.ipynb: it stops with CompilationError; ...), so this race uses the solution kernel. Finish lab 02 (and save it: Ctrl+S) to race your own!` | Lab 02 isn't done, **or it is done but wasn't saved**. The race still runs, using the solution kernel. Ask: "Did you press Ctrl+S in 02?" Then save, and re-run the race cell. |
| `TODO(1) not filled in — put your tile sizes in CONFIGS` | `CONFIGS = ...` is still unfilled (or they edited the CONFIGS cell but didn't run it). |
| `FAIL: add at least one (BM, BN, BK) to CONFIGS (TODO 1).` | They wrote `CONFIGS = []`. |
| `• 128×128×32: tiles too big for the GPU's fast on-chip memory` | That size doesn't fit on the chip. It's a teaching moment, not a bug. (On this server all eight sizes in the solution ran, but other shapes may hit this.) |
| `• 48×48×16: failed (AssertionError)` | The tile size doesn't divide 2048 evenly (our kernel has no mask, so `matmul()` refuses it). Stick to 16, 32, 64, 128. |
| Their numbers differ from their neighbour's | Several students share each GPU, so timings wobble. That's why PyTorch is measured twice and its best speed is kept. |

**Timing:** about 10–15 s on a quiet GPU with eight sizes, because each new
size is compiled and then timed 20 times. Under full load it was measured
with the former terminal labs (2026-12-05): 30 simulated students all started
at the same moment, and each ran lab 01 and then the lab 03 solution (all
eight sizes) back to back. All 30 passed. Each student's **labs 01 + 03
together** took 62.2–68.2 s (median 67.3 s), and GPU memory peaked at 29–36%.
So even if the whole class runs lab 03 at once, expect roughly a minute, not
more. Staggering isn't needed; telling the class "it
takes about a minute, watch the bars grow" is enough.

---

## 4. Run-of-show (about 2 hours)

Before the day, send the Tailscale invite and ask students to install
**Tailscale, VS Code and the three VS Code extensions** ("Remote - SSH",
"Python", "Jupyter") and accept the invite **before** they arrive (section 5).
Ask them to update VS Code to the latest version too (see "Before the class
arrives" below for why). This saves 10+ minutes.

**Before the class arrives (T-10 min): connect once yourself.** The first
VS Code connection to the box downloads the VS Code server into the shared
home folder (`/home/student/.vscode-server`). The first person to connect
waits about a minute; everyone after that is faster, because the server is
already there. So, 10 minutes before the start, connect from your laptop
(section 7, step 7), open a notebook so the Python and Jupyter extensions
install on the remote side, and run its first cell. If you can't, stagger
the first connections: let one pair connect first, then the rest. (Someone
with an older or newer VS Code than yours triggers another download for
their version, so they wait the extra minute themselves.)

**Core vs stretch.** Everything up to the break (connect, lab 00, lab 01) is
the **core**: if that's all the class does, the workshop has done its job.
Lab 02 is **stretch**. Lab 03 runs even if lab 02 isn't finished, because it
falls back to the solution kernel, so everyone can join the race at the end.

**Pairs.** Students sit in pairs, one laptop per pair, from the start
(section 5.2). At the break they swap who types.

| Time | Min | What | Notes |
|---|---|---|---|
| -0:10 | — | **You connect once** with VS Code (see above) to pre-install the VS Code server and extensions. | Then close the notebook (Restart or close) so it doesn't hold memory. |
| 0:00 | 20 | **Arrive, pair up and connect.** Slide from section 5 on screen. Each pair connects with VS Code Remote-SSH, opens a VS Code terminal, types both names (e.g. `alex-sam`), opens the folder, opens `00_hello_gpu.ipynb` and runs the first cell. | Walk the room. Most problems are Tailscale or VS Code (section 6). Allow time for VS Code's first connection. Anyone without VS Code sits with a partner who has it. Pairs who are in early run lab 00 straight away. |
| 0:20 | 7 | **Talk 1: CPU vs GPU** (section 1.1). | "A few clever workers vs a stadium of simple ones." |
| 0:27 | 6 | **Lab 00** `00_hello_gpu.ipynb` (Run All is fine). Ask for speed-ups and write a few on the board. | Everyone gets a PASS, which proves their setup works. Help anyone still not connected. Remind: **Restart or close the notebook when done** with each lab. |
| 0:33 | 12 | **Talk 2: kernels, programs, pid, mask, grid** (sections 1.2–1.4). Draw the list-of-chunks picture. Ask: "Program 3 starts where?" | Show notebook basics: Shift+Enter runs a cell; **after editing a cell, run it, then run "Run it!"**; Ctrl+S saves. |
| 0:45 | 30 | **Lab 01 (core).** First run it unfilled to see the friendly FAIL, then fill in TODO 1–3. After about 15 min, do TODO(1) together on the screen. | First runs compile; with the whole class this takes several seconds (they'll see "compiling your kernel…"). Fast finishers: try `BLOCK = 512`, `N = 10_240`. |
| 1:15 | 5 | **Break. Pairs swap driver and navigator.** | **Cut-line.** If many are still stuck on lab 01, use the break to help them: open `solutions/01_vector_add.ipynb` next to theirs. Ask everyone to restart or close the lab 00 and 01 notebooks. |
| 1:20 | 12 | **Talk 3: matrices and tiles** (sections 1.5–1.6). Draw the tile picture and the K-walk. Show the "A load" line and explain `[:, None]` / `[None, :]`. | This is the hardest idea. Go slowly. |
| 1:32 | 15 | **Lab 02 (stretch).** | Tell the class up front that it's fine not to finish. Near the end, point people at `solutions/02_matmul.ipynb`. **"PASS? Press Ctrl+S"**: lab 03 reads the saved file. |
| 1:47 | 8 | **Lab 03 race (everyone).** Everyone writes down a guess first, then fills in `CONFIGS` (copy the hint's example if short on time) and runs it. | Measured with 30 at once: about a minute (section 3). If a pair sees the yellow "isn't finished yet" notice after finishing 02, they forgot Ctrl+S. Compare winners across the room. Ask "why is the middle size fastest?" |
| 1:55 | 5 | **Wrap-up.** "With the best tile size, your GPU code got roughly 70% of PyTorch's tuned speed." Next steps: the Triton tutorials (triton-lang.org), and fused softmax as a next kernel to try. | Remind them that the box is shared and is going away, so they should copy anything they want to keep: in VS Code, right-click a file in the Explorer ▸ Download (or `scp`, section 5). Close all notebooks. |

**If you're running late at the break:** shorten Talk 3 to the tile picture
only, skip lab 02 hands-on, and go straight to the lab 03 race. It still shows
the tiling idea, using the solution kernel. If you are very late, run lab 03
as a demo on your own screen.

**Historical numbers, measured with the former terminal labs (2026-12-05):** 30
simulated students on 4 GPUs (6/8/9/7 per GPU). In both runs all 30 started
at the same moment, each ran two solution files back to back, and the time
below is per student for the **pair**, including first-time compiles. They are
kept here as a guide to GPU load; the current load test is
`./stress_notebooks.sh` (below):

| Pair of labs | Pass | Time per student (min / median / max) | Peak GPU memory |
|---|---|---|---|
| lab 01 + lab 02 | 30/30 | 66.0 / 66.3 / 67.1 s | 27–33% |
| lab 01 + lab 03 (all 8 sizes) | 30/30 | 62.2 / 67.3 / 68.2 s | 29–36% |

For comparison, 3 students running labs 01 + 02 took about 18 s each. Lab 03 does far more GPU work
than lab 02 but took about the same time, so most of the slowdown is probably
30 people starting Python and compiling kernels at the same moment. In real life students press Enter at different times, so it should
usually be quicker. Lab 00 wasn't stress-tested.

Those runs used the terminal labs, where each program exits when it's
done. Notebook kernels **stay alive** (and keep their memory) until they are
restarted or closed, so memory is the thing to watch. The current load check
is `./stress_notebooks.sh` (15 pairs, each with one live kernel; section 7,
step 5). Measured 2026-12-06: **15/15 pass, ~29 s per
pair, peak pod memory 26.9 of 48 GiB (56%)**, about 2.1 GB per live kernel.
That leaves room for 15 pairs; around 20 solo students is the safe ceiling.
Re-run it the day before and compare.

---

### 4.1 The 75-minute version (what the slides follow)

The deck is timed for 75 minutes. Lab 01 stays hands-on, lab 02 becomes a demo you do on the projector, and there is no break. Lab 03 still works for every pair, because it races `solutions/02_matmul` when their lab 02 isn't filled in.

| Time | Min | What | Notes |
|---|---|---|---|
| 0:00 | 10 | Connect, pair up, run lab 00 | Only works if students set up VS Code and Tailscale **beforehand** (section 5.1) and you connected once at T-10. |
| 0:10 | 5 | Talk 1: CPU vs GPU | |
| 0:15 | 10 | Talk 2: kernels, pid, mask, grid | |
| 0:25 | 22 | **Lab 01 (core)** | Do TODO(1) together at the 10-minute mark. At the end: Ctrl+S, close notebooks, swap driver and navigator. |
| 0:47 | 10 | Talk 3 plus **lab 02 live demo** | Fill in TODO 1–3 of `02_matmul.ipynb` out loud on the projector, then run it to PASS. |
| 0:57 | 8 | Lab 03: the race | |
| 1:05 | 3 | Wrap-up | "Finish lab 02 while the server is up." |
| 1:08 | 7 | Buffer | A room of 30 always uses it. |

If you get the full 2 hours, use the table above and add a 5-minute break slide after lab 01 ("Swap seats": save, restart the notebooks, navigator drives). The slide deck itself is kept outside this repo.

## 5. Student onboarding: slide text and pairs

### 5.1 Before the workshop (send this with the invite)

```
================ GPU KERNEL WORKSHOP: BEFORE YOU COME ================

Please do these at home, it saves a lot of time on the day:

1. Install VS Code (code.visualstudio.com), or update it to the
   latest version if you already have it.
2. In VS Code, open Extensions (the four-squares icon on the left) and
   install these three:
       Remote - SSH      (by Microsoft)
       Python            (by Microsoft)
       Jupyter           (by Microsoft)
   (Use "Remote - SSH", NOT "Remote - Tunnels".)
3. Install Tailscale (tailscale.com/download) and sign in.
   Open the invite link from the instructor and ACCEPT it.
   You should now see a machine called  student-gpu  in your Tailscale app.

You'll work in pairs on one laptop, so if your partner has this set up,
that's enough for both of you.
======================================================================
```

### 5.2 Why pairs, and how

**Why.** Every open notebook runs its own Python process (a "kernel") on the
student box. With PyTorch on the GPU, one kernel uses about **1.8 GB of RAM**,
and it keeps that memory until the notebook is restarted or closed. The
student box has a hard memory limit of **48 GiB**. Thirty people each with a
live kernel would need about 54 GB for the kernels alone, plus each VS Code
connection's own server. That is past the limit. When the box runs out of
memory, Linux kills programs to free some: kernels die for many people at
once, and if it hits the wrong process the whole box restarts and everyone is
disconnected. With **15 pairs** (about 15 kernels, around 27 GB) there is room
to spare.

**How.**

- Two people, one laptop, one VS Code connection, one folder. The folder name
  uses both names, e.g. `alex-sam`.
- **Driver** types. **Navigator** reads the hints, spots mistakes and asks
  "why?". Both should be able to explain each answer.
- **Swap at the break**: the other person drives for lab 02 and lab 03. The
  folder stays the same, so they don't lose anything. (If they swap laptops,
  the new driver connects and opens the same folder `~/labs/alex-sam`. At the
  `Your name?` prompt they type the same pair name.)
- Keep **one notebook running at a time**. When you finish a lab: Restart the
  kernel (the notebooks say "Kernel ▸ Restart") or close the notebook.
- An odd number of people: one group of three is fine.

### 5.3 On the day: slide text

Copy this onto a slide. Say the password out loud or write it on the
whiteboard. **Don't put it in this file or on a shared slide.**

```
================ GPU KERNEL WORKSHOP: GET CONNECTED ================

Work in PAIRS: one laptop, both names. Swap who types at the break.

1. Tailscale is running and shows  student-gpu  (see the invite).

2. In VS Code:  press F1 (or Ctrl+Shift+P), type
       Remote-SSH: Connect to Host
   and enter:   student@student-gpu
   - Platform? -> Linux
   - Password: the one the instructor gives out.
   - The first connection takes about a minute (it sets VS Code up
     on the server). Wait for "SSH: student-gpu" in the bottom-left.
   - "Could not resolve hostname"? Use the 100.x.y.z address shown
     next to student-gpu in your Tailscale app: student@100.x.y.z

3. Terminal ▸ New Terminal.  It asks  "Your name? >"
   Type BOTH your names, e.g.  alex-sam
   - Pick something unique. Two pairs with the same name share
     ONE folder and overwrite each other's work!

4. File ▸ Open Folder…  ->  /home/student/labs/alex-sam  (your name)
   (Enter the password again if asked.)

5. Open  00_hello_gpu.ipynb.  If it asks for a kernel, pick "Python 3".
   Click the first cell, press Shift+Enter.
   It says:  Hi alex-sam — you're on GPU 2   <- your GPU

   - Shift+Enter runs a cell. After you edit a cell, run IT, then
     run the "Run it!" cell again.
   - SAVE with Ctrl+S. VS Code does NOT save notebooks by itself,
     and lab 03 uses your SAVED lab 02.
   - Done with a lab? Restart the kernel or close the notebook,
     to free memory for everyone.
   - Stuck? Look in solutions/  or ask!

No VS Code? Sit with a partner who has it and work as a pair.

House rules: everyone shares one account, so you CAN see other
people's folders. Please don't open, change or delete anyone else's work.
====================================================================
```

Extra things to say out loud:

- Use **Remote - SSH**, not "Remote - Tunnels" (the names look alike).
  Tunnels is a different feature and won't connect to this box.
- Same name = same folder. If a pair gets disconnected, they reconnect, open a
  terminal, type the **same** name, and open the same folder. Their files are
  still there. (If they have already opened the folder, VS Code reopens it by
  itself, and the terminal prompt is only needed to create a new folder.)
- The login greeting lists the notebooks and says "VS Code: File > Open
  Folder > ~/labs/<name>, then open 00_hello_gpu.ipynb". It's a reminder of
  step 4 and 5 on the slide.
- The pictures show up inside the notebook and are saved in it. To copy a file
  to your laptop: right-click it in the Explorer ▸ Download.
- Names are cleaned up: capitals become lowercase, spaces and symbols are
  removed, and names are cut to 20 characters. `Alex & Sam!` becomes
  `alexsam`. Keep pair names short, e.g. `alex-sam`.
- Typing Ctrl-C at the name prompt doesn't cancel cleanly. Type `exit` (or
  close that terminal) and open a new one.
- You can install Python packages with
  `pip install --user --break-system-packages <package>` (the box has
  internet), but there's no `sudo`, and you can't reach anything else on the
  instructor's network.

---

## 6. Troubleshooting table

**Diagnosis tip for any error a student shows you:** read the **last line**
of the message first, then the **line number** it mentions. With the friendly
messages, the `^` points at the exact spot.

**VS Code and notebooks**

| Symptom | Likely cause | Fix |
|---|---|---|
| VS Code stuck on "Setting up SSH host" / "Connecting…", or "Could not establish connection" | Tailscale isn't connected on the laptop, or the first-time VS Code server download is still running (about a minute), or many people are connecting at the same moment. | Check the laptop's Tailscale app shows "Connected" and lists `student-gpu`. Wait a minute, then retry (F1 ▸ "Remote-SSH: Connect to Host"). Name doesn't resolve: use `student@100.x.y.z`. Try `ssh student@student-gpu` in a plain terminal: if that fails too, it's Tailscale or the password, not VS Code (rows below). |
| They connected with "Remote - Tunnels" or it asks them to sign in with GitHub / Microsoft | Wrong extension. | Use **Remote - SSH** (F1 ▸ "Remote-SSH: Connect to Host"). |
| The VS Code terminal shows no `Your name? >` prompt, so there's no `~/labs/<name>` folder | Rare since 2026-12-06: the pod now runs the name prompt in VS Code terminals too (via `/etc/bash.bashrc`). If it still doesn't appear, the terminal isn't bash, or a name was already set in that shell. | In that terminal type `bash -l`. It asks `Your name? >` and makes the folder. Then File ▸ Open Folder. Note: **every new terminal asks for the name again**; type the same name to get the same folder. |
| "Select Kernel" / "No kernel" at the top right, or Shift+Enter asks to pick an environment | The kernel isn't chosen yet, or the Jupyter / Python extensions aren't installed **on the remote side**. | Click "Select Kernel" ▸ "Jupyter Kernel…" (or "Python Environments") ▸ **Python 3**. If there's no such choice, open Extensions and check "Python" and "Jupyter" show "Install in SSH: student-gpu"; click it, then reload the window. |
| The setup cell says `Can't tell who you are. In VS Code use File ▸ Open Folder… and open ~/labs/<your name>` | They opened the wrong folder (e.g. `/home/student`, or a notebook from `/opt/gpu-workshop`), so the name can't be worked out. | File ▸ Open Folder ▸ `/home/student/labs/<their name>`, open the notebook from **there**, run the first cell again. No folder yet? Open a terminal and type the name first. |
| `Restart the kernel and run this cell first (Kernel ▸ Restart): torch was imported before your GPU was chosen` | They ran other cells before the setup cell, so they may be on the wrong GPU. | Restart the kernel (Restart button on the notebook toolbar), then run cell 1 (the setup cell) first, then the rest. |
| `FAIL: TODO not filled in` even though they filled it in | They edited the cell but didn't run it, so the old version is still the one in use. | Run the edited cell (Shift+Enter), then the "Run it!" cell. Or Run All. |
| Lab 03 races the solution (yellow `Notice: your lab 02 isn't finished yet`) but their lab 02 passed | They didn't **save** `02_matmul.ipynb`. VS Code doesn't save by itself, and lab 03 reads the saved file. Or they renamed a `def` line in 02. | Open 02, Ctrl+S (the tab's dot disappears when it's saved), then re-run the race cell in 03. |
| Kernels die for **many** people at once ("The kernel died" / "Kernel crashed"), or VS Code disconnects for everyone | The box is out of memory (48 GiB limit): too many notebooks open at the same time. | Ask everyone to restart or close notebooks they're not using (one notebook per pair). On the host check memory: `sudo pct exec 109 -- /usr/local/bin/kubectl top pod -n student-lab` (compare with 48Gi). If the pod restarted, people wait 1–2 minutes and reconnect; their files are safe. |
| One pair's kernel died, nobody else's | Their own code crashed the kernel, or a GPU error. | Restart the kernel, run the setup cell, then the rest. |
| A cell has been running forever (`[*]`) | A long compile, or a stuck kernel. | Wait a little (first compile can take several seconds with the whole class). Then click Interrupt (the square), or Restart. |
| VS Code shows `[IPKernelApp]` or other warnings in the output | Harmless log lines. | Ignore. |

**SSH, login and the labs**

| Symptom | Likely cause | Fix |
|---|---|---|
| `ssh: Could not resolve hostname student-gpu` | MagicDNS names don't always work for machines **shared** from another tailnet. | Use the 100.x address shown for `student-gpu` in their Tailscale app: `ssh student@100.x.y.z` (in VS Code: `student@100.x.y.z`). |
| `ssh` hangs, or `Connection timed out` | Tailscale isn't running or connected on the laptop, they haven't accepted the invite, or the `student-gpu` node is offline. | Check that the laptop's Tailscale app shows "Connected" and lists `student-gpu`. If **nobody** can connect, check the node on the host (section 7, step 1). |
| `Permission denied, please try again.` | Wrong password. Nothing shows while typing, which confuses people. | Retype slowly. The user is `student` and the host is `student-gpu`. |
| **Everyone** suddenly gets `Permission denied`, or nobody gets the `Your name? >` prompt any more | Someone changed the shared password or the login shell of `student`. (`passwd`, `chsh` and `chfn` are made non-setuid at pod start-up so students can't, but check anyway.) | On the host, open a root shell in the pod: `sudo pct exec 109 -- /usr/local/bin/kubectl exec -it -n student-lab deploy/student-gpu-box -- bash`. Then run `chpasswd` and type `student:<the class password>` yourself, Enter, Ctrl-D (don't put the password in a script or chat). Also run `usermod -s /bin/bash student`. Then `exit`. |
| `WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!` | Their laptop remembers an old key for this name or IP. The box's own SSH keys are fixed and stay the same across restarts, so this normally only happens if the name was used by another machine before. | `ssh-keygen -R student-gpu` (or `-R 100.x.y.z`), then connect again. |
| No `Your name? >` prompt, or they landed in `/home/student` | They ran `ssh student@student-gpu <command>`, or the prompt was interrupted with Ctrl-C. | `exit` and run plain `ssh student@student-gpu` again. |
| `Please type a name (letters, digits, - or _).` | The name was empty or only symbols. | Type a name with letters. |
| Two students' files keep changing | They typed the same name, so they share one folder. | One of them logs in again with a different, full name. Their earlier work stays in the old folder; copy files over with `cp ../<oldname>/01_vector_add.ipynb .`. |
| `FAIL: TODO not filled in — look for TODO(n)` | A blank is still `...`. | Fill it in. The hint is printed under it. |
| `FAIL: your code stopped with TypeError: object of type 'int' has no len()` | The grid isn't a tuple. | `grid = (triton.cdiv(n, BLOCK),)`, and note the comma. |
| `FAIL: your code stopped with CompilationError:` and a `^` | A typo or mistake inside the kernel (`@triton.jit` function). | Look at the line with the `^` and read the last line. |
| A raw Python `Traceback` / `SyntaxError: '(' was never closed` / `IndentationError` / `NameError` | A typo in the cell itself (it shows under that cell), or a `NameError` because an earlier cell wasn't run. The friendly checker only covers mistakes inside the kernel and the TODO lines. | Read the **last line** and check the **line number** it gives. The mistake is often on the line before. For a `NameError`, run the cells above first (or Run All). |
| `FAIL ✗ your kernel wrote past the end of the list!` (lab 01) | Wrong mask. | `mask = offsets < n` |
| `FAIL ✗ doesn't match PyTorch (biggest difference nan)` | Some outputs were never written: the grid is too small or the offsets are wrong. | Check TODO(1) `pid * BLOCK + ...` and TODO(3) `triton.cdiv`. |
| `FAIL ✗ doesn't match PyTorch (biggest difference 1.6e+02)` (lab 02) | `acc = tl.dot(a, b)` without `acc +`. | `acc = acc + tl.dot(a, b)` |
| `input and other must have equal reduction dimensions` (lab 02) | The B load has rows and columns swapped. | `(k0 + ks)[:, None] * N + cols[None, :]` |
| Lab 03 prints `Notice: your lab 02 isn't finished yet` | Lab 02 isn't finished. | That's fine: the race uses the solution kernel. They can finish lab 02 and run it again to race their own. |
| `tiles too big for the GPU's fast on-chip memory` | That tile size needs too much on-chip memory. | It's a lesson, not a bug. Pick smaller sizes. |
| It sits on `compiling your kernel…` for a long time | First compile. With the whole class compiling at once, it can take several seconds or more. | Wait. The second run is fast because the compiled kernel is cached. |
| Lab 03 takes several minutes | It shouldn't: 30 at once measured about a minute. Something else is probably using the GPUs, such as vLLM waking up. | On the host: `rocm-smi --showmemuse --showuse` (section 7, step 4). Meanwhile, have them race fewer sizes (4 instead of 8), or let half the room go first. |
| `FAIL: no GPU found` / `No CUDA GPUs are available` | The pod lost GPU access (needs `privileged: true`), or the GPUs are in a bad state. | On the host: `rocm-smi`. Check the pod is Running (section 7). Last resort: `./deploy.sh --restart` (disconnects everyone). |
| `HIP out of memory` / `OutOfMemoryError` | VRAM is full, probably because vLLM or another model woke up on the same GPUs. | On the host: `rocm-smi --showmemuse`. Put vLLM to sleep or scale it down (section 7, step 4). |
| Student accidentally broke or deleted a lab file | — | Close the notebook, then in a VS Code terminal inside their folder: `cp /opt/gpu-workshop/labs/01_vector_add.ipynb .` gives a fresh copy. **This overwrites their version**, so keep it first: `cp 01_vector_add.ipynb 01_mine.ipynb`. |
| Student wants their pictures | Notebook pictures are saved inside the `.ipynb` file itself (download the notebook to keep them). | Right-click the file in the Explorer ▸ Download. |
| A student's program is stuck and they can't get back | Long-running cell. | Click Interrupt (the square) or Restart on the notebook toolbar. If VS Code itself is stuck, reconnect and open the same folder. |
| `pip install` fails with "externally-managed-environment" | The system Python is protected (PEP 668), and plain `--user` is refused too. | `pip install --user --break-system-packages <pkg>` installs into the shared `~/.local`, which every student sees. Keep it to harmless extras. |
| A student can't reach some site or IP | On purpose: the box reaches the internet, but not the home LAN, Proxmox, the cluster or Tailscale addresses. | Nothing to fix. |

### Fixing a lab file in the middle of the workshop

1. On the Proxmox host, edit the file in `~/gemini-ops/gpu-workshop/labs/`.
2. Check it if you have a couple of minutes (each takes a few minutes and uses
   a GPU): `cd ~/gemini-ops/gpu-workshop && tests/check_notebooks.sh` for
   notebooks and `viz.py`. It ends with `ALL CHECKS PASSED`.
3. Deploy without a restart: `cd ~/gemini-ops/gpu-workshop && ./deploy.sh`.
   It waits until the pod sees the new files (often 40–70 s), then installs
   them into `/opt/gpu-workshop/`.
4. **Students who already logged in keep their old copy.** Logging in never
   overwrites files in an existing folder; only new names get the new file.
   - **A fix in `viz.py` or `labs/solutions/`** (files students don't edit):
     deploy with `./deploy.sh --refresh-shared` instead of plain `./deploy.sh`.
     After installing, it copies `viz.py` and **every file in `solutions/`**
     (the solution notebooks) into every existing
     `~/labs/<name>/` folder and prints `refreshed N workspace(s)`. It adds any
     lab notebook a folder is missing, but never overwrites the `0X_*.ipynb`
     files students edit. Nobody has to type anything, but anyone with a notebook open
     must **restart its kernel** to pick up a new `viz.py` (a running kernel
     keeps the old one in memory). If a solution notebook was open in VS Code,
     close and reopen it to see the new version.
   - **A fix in a lab file students edit** (`00_…` to `03_…`): only students who want it copy it, after keeping their own
     version. Close the notebook first, then in the VS Code terminal:
     `cp 01_vector_add.ipynb 01_mine.ipynb && cp /opt/gpu-workshop/labs/01_vector_add.ipynb .`
5. **Never run `./deploy.sh --restart` during the session.** It restarts the pod,
   which disconnects every SSH session and VS Code window and kills everyone's
   programs and notebook kernels (unsaved notebook edits stay in VS Code on
   the laptop; they save them after reconnecting). Student
   folders do survive a restart, but the pod takes 1–2 minutes to come back.

### Instructor commands (run on the Proxmox host)

```bash
# Is the student pod up?
sudo pct exec 109 -- /usr/local/bin/kubectl get pods -n student-lab

# Who is logged in / what's running? (shared account, so everything is "student")
sudo pct exec 109 -- /usr/local/bin/kubectl exec -n student-lab deploy/student-gpu-box -- ps -u student -o pid,etime,args </dev/null | cat

# Which names exist?
sudo pct exec 109 -- /usr/local/bin/kubectl exec -n student-lab deploy/student-gpu-box -- ls /home/student/labs </dev/null | cat

# GPU memory and load
rocm-smi --showmemuse --showuse

# Student box RAM use (the limit is 48Gi; worry above about 38Gi)
sudo pct exec 109 -- /usr/local/bin/kubectl top pod -n student-lab </dev/null | cat

# How many notebook kernels are running? (about 1.8 GB each;
# "0" plus "command terminated with exit code 1" just means none)
sudo pct exec 109 -- /usr/local/bin/kubectl exec -n student-lab deploy/student-gpu-box -- pgrep -c -f ipykernel_launcher </dev/null | cat
```

(Pipe `pct exec` output through `| cat` as shown. On this host, redirecting it
straight into a file leaves the file owned by root and unreadable.)

---

## 7. Day-before checklist

Run these on the Proxmox host from `~/gemini-ops/gpu-workshop/`. Allow at
least 30 minutes (steps 5 and 6 are the slow ones).

1. **The `student-gpu` Tailscale node is logged in.**

   ```bash
   tailscale --socket=/run/tailscale-student/tailscaled.sock status | head -5
   ```

   Good: a list of machines, with no "Logged out". If it says **`Logged out.`**,
   students can't connect at all. Log it back in:

   ```bash
   sudo tailscale --socket=/run/tailscale-student/tailscaled.sock up --hostname=student-gpu
   ```

   Open the printed login URL with your Tailscale account. Then, in the
   Tailscale admin console, **disable key expiry** for `student-gpu` so it
   doesn't log out again before the workshop. The extra Tailscale daemon is the
   `tailscaled-student.service` unit; its start script also sets up the
   forwarding of port 22 to the student box.
   (Note dated 2026-12-05: on that day the node said `Logged out.`. Check it
   again before the workshop; it may have been fixed since.)

2. **Share `student-gpu` with the students.** In the Tailscale admin console,
   open Machines → `student-gpu` → Share, create the invite link, and send it
   with the "before you come" text (section 5.1: VS Code, the three
   extensions, Tailscale).
   Share only `student-gpu`, never the main Proxmox node.

3. **The student pod is Running.**

   ```bash
   sudo pct exec 109 -- /usr/local/bin/kubectl get pods -n student-lab
   ```

   Good: `student-gpu-box-...   1/1   Running`.

4. **The GPUs have room. vLLM is asleep or off, and nothing else is on them.**
   vLLM (with its `vllm-autosleep-router`) shares these same 4 GPUs. Awake it
   uses about 95 GiB of VRAM; asleep, about 17.5 GiB.

   ```bash
   rocm-smi --showmemuse | grep 'VRAM%'
   sudo pct exec 109 -- /usr/local/bin/kubectl get deploy ubuntu-llm
   rocm-smi --showpids        # on the HOST: shows real process names
   ```

   `rocm-smi --showpids` lists every process holding a GPU and its VRAM. Run it
   on the host (inside the pod the names show as `UNKNOWN`). **Anything other
   than the `ubuntu-llm` vLLM you just checked and the student box using VRAM:
   stop it for the workshop.** (On 2026-12-05 a hand-started `vllm serve` in
   LXC 109 was holding about 27 GB.) To find out what a PID is before stopping
   anything:

   ```bash
   ps -o pid,user,etime,args -p <PID>   # what is it, who started it, how long ago
   cat /proc/<PID>/cgroup               # /lxc/109/ns/.lxc   -> started by hand in LXC 109
                                        # .../kubepods.../cri-containerd-<ID>... -> a k8s pod
   sudo pct exec 109 -- /usr/local/bin/k3s crictl ps --id <first 12 chars of ID>
   ```

   A k8s pod: scale its deployment to 0 (and back up afterwards). A process
   started by hand: ask whoever started it, or stop it with `kill <PID>` (the
   parent `vllm serve` PID, not a worker). Don't kill things you can't identify.

   - Good: each GPU is around 20–25% (measured 2026-12-05). The 30-student
     terminal stress test (2026-12-05) then peaked at 27–33%.
   - `ubuntu-llm` showing `0/0` means vLLM is off, which is best for the
     workshop.
   - If it shows `1/1`, check it's asleep with
     `curl -s http://192.168.88.4:8001/is_sleeping`, which should print
     `{"is_sleeping":true}`. Any chat request wakes it, so for the workshop
     you can switch it off:
     `sudo pct exec 109 -- /usr/local/bin/kubectl scale deploy/ubuntu-llm --replicas=0`.
     Afterwards, switch it back on with `--replicas=1`.

5. **Notebook load check: 15 pairs with live kernels.**

   ```bash
   cd ~/gemini-ops/gpu-workshop && ./stress_notebooks.sh
   echo "exit code: $?"
   ```

   This is the load test (it replaces the old terminal stress test, whose
   30-student results are kept in section 4 as history). It starts 15 fake pairs, each with
   **one kernel that stays alive** like a VS Code notebook does, runs the
   solution notebooks for labs 01, 02 and 03 in it, and only shuts the kernels
   down when every pair is done. It reports how many passed, the time per pair,
   the memory per kernel, and the **peak memory of the student box against its
   48 GiB limit**. The last run (2026-12-06) gave 15/15 PASS and a peak pod
   memory of 26.9 of 48 GiB. Exit code `0` means good: all 15 passed **and** peak memory
   stayed under 80% of the limit. Anything else: read the summary; if memory
   was the problem, look for something else using RAM in the box before the
   workshop. It cleans up its own `nbstress*` folders. Write the result in
   section 4 ("What was measured under full load").

6. **Notebook check** (optional if step 5 passed; a few minutes):
   `tests/check_notebooks.sh`. Good: it ends with `ALL CHECKS PASSED`.

7. **One real connection over Tailscale, from your laptop, with VS Code**,
   exactly as a student would (section 5.3): Remote-SSH ▸ `student@student-gpu`,
   New Terminal, name `ray-test`, Open Folder `/home/student/labs/ray-test`,
   open `00_hello_gpu.ipynb`, pick "Python 3", Run All. Good: `Hi ray-test —
   you're on GPU <n>` and `PASS ✓`. If the name doesn't resolve, try the 100.x
   address. That tells you what students will hit.

   This also **pre-installs the VS Code server** (into the shared
   `/home/student/.vscode-server`) and the Python and Jupyter extensions on the
   remote side, so the first student doesn't wait for it. Do it again about
   10 minutes before the workshop if your VS Code has updated since (each
   VS Code version needs its own server download). When you're done, restart
   or close the notebook so its kernel doesn't hold memory.

8. **Clear out test folders** so the room starts clean. First look:

   ```bash
   sudo pct exec 109 -- /usr/local/bin/kubectl exec -n student-lab deploy/student-gpu-box -- ls /home/student/labs </dev/null | cat
   ```

   (`command terminated with exit code 1` here just means nobody has logged in
   yet, so there are no folders.) Then remove only your own test names, for
   example (don't delete `/home/student/.vscode-server`: that's the
   pre-installed VS Code server from step 7):

   ```bash
   sudo pct exec 109 -- /usr/local/bin/kubectl exec -n student-lab deploy/student-gpu-box -- rm -rf /home/student/labs/ray-test </dev/null | cat
   ```

9. **Have ready:** the password (on paper, not on a slide you'll share), the
    invite link, the section 5.3 slide, a plan for pairing people up, and this
    guide open on your laptop.

**After the workshop:**

- Turn vLLM (or anything else you stopped in step 4) back on (`--replicas=1`).
- Revoke the Tailscale share.
- Change the shared password: open a root shell in the pod (see the
  "Everyone suddenly gets `Permission denied`" row in section 6) and run
  `chpasswd`, typing `student:<new password>` yourself. The start-up script only
  sets the password when it first creates the user, so it stays changed.
- Log every student out and remove any SSH keys they added (someone could have
  put their own key in, which survives a password change):

  ```bash
  sudo pct exec 109 -- /usr/local/bin/kubectl exec -n student-lab deploy/student-gpu-box -- bash -c 'rm -f /home/student/.ssh/authorized_keys; pkill -u student' </dev/null | cat
  ```

  (Or `./deploy.sh --restart`, which disconnects everyone too.)
- If students' work isn't needed any more, clear `/home/student/labs/` the same
  way as step 8.

### Facts worth knowing (why things are set up this way)

- **One shared account.** Everyone logs in as `student`. The name prompt is a
  login script, `/etc/profile.d/zz-workshop.sh`. It makes `~/labs/<name>/`,
  copies the labs in (never overwriting existing files), picks a GPU from the
  name, and `cd`s there. Students can see and kill each other's processes and
  read each other's folders. It's a workshop box, not a secure multi-user
  system. `passwd`, `chsh` and `chfn` have their setuid bit removed at start-up
  so one student can't lock the whole class out. Each name also gets its own
  tmux server (`TMUX_TMPDIR=~/labs/<name>/.tmux`), because with one shared uid
  a single tmux server would hand everyone the first starter's workspace.
- **GPU assignment** is a hash of the name modulo 4, so it spreads out roughly
  evenly (30 test names gave 6/8/9/7). Inside a session, the student sees only
  their one GPU.
- **Network.** The box can reach the internet (pip, GitHub). It is blocked from
  the home LAN, the Proxmox host, the cluster API, other pods, and Tailscale
  (100.64.0.0/10) and link-local addresses. DNS (port 53) is allowed only to
  the cluster's own DNS (CoreDNS in `kube-system`). There's no sudo.
- **`privileged: true` stays on.** It was tested on 2026-12-05: without it the
  pod can't open `/dev/kfd`, and PyTorch sees 0 GPUs.
- **Lab files** reach the pod through ConfigMap `gpu-workshop-labs`, which
  `deploy.sh` builds. The pod's start-up installs them into `/opt/gpu-workshop/`.
  `matplotlib` (and `plotext`, which only the old terminal drawings in `viz.py` use) is pip-installed in the background at start-up, for the
  pictures, and so are `ipykernel` (the "Python 3"
  notebook kernel) and `nbclient` (used by the notebook tests). Right after a
  pod restart the notebook kernel can take a few minutes to appear.
- **Notebooks pick the GPU themselves.** VS Code starts notebook kernels
  without going through the login script, so they don't get its
  `HIP_VISIBLE_DEVICES`. The first cell, `viz.notebook_setup()`, works out the
  name from the folder (`~/labs/<name>/...`), picks the GPU with the same
  formula as the login script, and sets the compile cache. It must run before
  `import torch`; if it doesn't, it prints the "Restart the kernel" warning.
- **Memory limit.** The student box (pod) has a 48 GiB memory limit (24 GiB
  requested). You can't see it from inside the box (`/sys/fs/cgroup/memory.max`
  says `max` there), but it is enforced. If it's reached, Linux kills the
  biggest processes inside the box, which are usually notebook kernels. One
  live notebook kernel with PyTorch on the GPU uses about 1.8 GB. That's why
  students work in pairs and restart or close notebooks between labs.
- **One VS Code server for everyone.** Everyone shares one home folder, so the
  VS Code server and its extensions are installed once in
  `/home/student/.vscode-server` and shared (one copy per VS Code version).
- **SSH host keys** are stored in a Secret (`student-ssh-hostkeys`), so students
  don't get "host key changed" warnings after a pod restart.
