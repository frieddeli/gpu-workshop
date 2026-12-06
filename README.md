<p align="center">
  <img src="docs/assets/readme/logo.svg" width="160" alt="GPU Kernel Workshop logo: a grid of matrix tiles">
</p>

<h1 align="center">GPU Kernel Workshop</h1>

<p align="center">
  Write your first GPU kernel in Python, then race it against PyTorch.<br>
  A hands-on Triton workshop on 4× AMD Instinct MI50, for students who know <code>if</code>/<code>else</code>.
</p>

<p align="center">
  <a href="#student-quick-start">Quick start</a> ·
  <a href="#the-labs">Labs</a> ·
  <a href="INSTRUCTOR_GUIDE.md">Instructor guide</a>
</p>

<p align="center">
  <a href="https://triton-lang.org"><img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12"></a>
  <a href="https://triton-lang.org"><img src="https://img.shields.io/badge/Triton-3.8-4c8dff" alt="Triton 3.8"></a>
  <a href="https://triton-lang.org"><img src="https://img.shields.io/badge/PyTorch-2.13%20ROCm-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.13 for ROCm"></a>
  <a href="https://triton-lang.org"><img src="https://img.shields.io/badge/ROCm-7.14-ED1C24?logo=amd&logoColor=white" alt="ROCm 7.14"></a>
  <a href="https://triton-lang.org"><img src="https://img.shields.io/badge/GPU-4%C3%97%20MI50%20(gfx906)-black?logo=amd&logoColor=white" alt="4x AMD Instinct MI50, gfx906"></a>
</p>


---

Each student works alone on their own laptop. They connect to a shared GPU server with **VS Code Remote-SSH**, open Jupyter notebooks and fill in `# TODO` blanks in [Triton](https://triton-lang.org) kernels, which are GPU kernels written in Python. By the end they have written a vector add and a tiled matrix multiply, and raced their own matmul against PyTorch.

## The labs

| Lab | What students do | What they see |
|---|---|---|
| `00_hello_gpu` | Time the same matrix multiply on the CPU and the GPU | Bar chart: CPU vs GPU |
| `01_vector_add` | Write their first kernel: `program_id`, block offsets, the mask | Which program handles which chunk of the array, and what the mask protects |
| `02_matmul` | Write a tiled matrix multiply: row/col offsets, the K loop, `tl.dot` | Tile grid of the output, and one tile walking along K |
| `03_race` | Pick tile sizes and race their own 02 kernel against PyTorch | Live TFLOPS bar chart |

Each lab is a Jupyter notebook (`.ipynb`) with diagrams that explain each step and live matplotlib plots.

Every lab checks its answer against PyTorch. It prints **PASS**, or a friendly **FAIL** with a hint pointing at the TODO, instead of a raw traceback. Finished versions are in `labs/solutions/`.

## Student quick start

**Before the workshop:**

| Install | Then |
|---|---|
| <img src="docs/assets/readme/qr-tailscale.svg" width="110" alt="QR code for tailscale.com/download"><br>[Tailscale](https://tailscale.com/download) | Sign in with any Google, Microsoft, GitHub or Apple account. Open the invite link from the instructor and accept it, and `student-gpu` shows in your Tailscale machine list. |
| <img src="docs/assets/readme/qr-vscode.svg" width="110" alt="QR code for code.visualstudio.com/download"><br>[VS Code](https://code.visualstudio.com/download) | Add three extensions: **Remote - SSH**, **Python** and **Jupyter**. Use Remote - SSH, not Remote - Tunnels. |

**On the day:**
1. In VS Code, run **Remote-SSH: Connect to Host**, enter `student@student-gpu`, choose Linux and type the password the instructor gives out.
2. Open a terminal (**Terminal ▸ New Terminal**) and type your name when asked, for example `alex`. Use your full first name, or first name + initial, because two people with the same name share a folder. That creates your own folder, `~/labs/<name>/`, and assigns you a GPU.
3. Use **File ▸ Open Folder** and open `/home/student/labs/<name>`.
4. Open `00_hello_gpu.ipynb`, pick the **Python 3** kernel if asked, and run the first cell. It tells you which GPU you're on.
5. Save often with **Ctrl+S**, because lab 03 reads your saved lab 02. When you finish a lab, use **Kernel ▸ Restart** or close the notebook so the memory is freed for others.

**No VS Code?** Install it before the workshop (see above); there is no terminal-only path.

## Teaching it

Everything for the instructor (running the server, deploying labs, load tests, the run-of-show and troubleshooting) is in [`INSTRUCTOR_GUIDE.md`](INSTRUCTOR_GUIDE.md).
