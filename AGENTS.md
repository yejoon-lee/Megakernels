# AGENTS.md

## Project Overview

This is **HazyResearch/Megakernels** (plus the `ThunderKittens` submodule on branch `bvm-single-ctrl-pre-new-warps`) for compiling, benchmarking, and profiling single-kernel ("megakernel") LLM inference — with a current focus on reproducing and profiling the **NVIDIA B200** low-latency Llama-3.2-1B-Instruct kernel (`demos/low-latency-llama`) compared to H100.

## Server Topology & Hardware

- **Master (`aidas` / local workspace):** `/home/yejoon/megakernels/Megakernels`, equipped with 8x NVIDIA A100-SXM4-80GB. Use this host for code editing, analysis, git operations, and storing final results.
- **Slaves (`kakao-0`, `kakao-1`, `kakao-2`, `kakao-3`):** Main B200 experiment environment, accessed via `ssh kakao-0`, `ssh kakao-1`, `ssh kakao-2`, and `ssh kakao-3` (container hostnames `gpu-0-0`, `gpu-1-sub-0`, `gpu-2-0`, `gpu-3-0`; user `wjk9904`). All 4 containers have identical hardware/toolchain and share GPFS volume mounts at `~/data` and `~/data-1`, so any idle GPU across `kakao-0..3` can run directly against the shared workspace and compiled `.so`.
  - **GPUs (per server; 32x B200 total across `kakao-0..3`):** 8x NVIDIA B200 (`sm_100a`, Compute Capability `10.0`), `183,359 MiB` HBM3e per GPU, **148 SMs** (matches `B200_SM_COUNT` in `demos/low-latency-llama/llama.cuh`), `232,448 B` max opt-in shared memory per block, `132,644,864 B` (~126.5 MiB) L2 cache, `1965 MHz` max SM clock, `3996 MHz` max memory clock, `1000 W` power limit, `NV18` NVLink.
  - **CPU & Host (per server):** 2x Intel Xeon 6960P (`288` logical CPUs across `6` NUMA nodes), `2.2 TiB` RAM, Ubuntu 22.04.5 LTS.
  - **GPU-to-NUMA Affinity (identical across `kakao-0..3`):**
    - GPU 0, GPU 1 -> NUMA 0 (CPUs `0-23,144-167`)
    - GPU 2, GPU 3 -> NUMA 2 (CPUs `48-71,192-215`)
    - GPU 4, GPU 5 -> NUMA 3 (CPUs `72-95,216-239`)
    - GPU 6, GPU 7 -> NUMA 5 (CPUs `120-143,264-287`)
  - **Driver & Toolchain (identical across `kakao-0..3`):** NVIDIA Driver `580.95.05`, CUDA `13.0` (`nvcc` `V13.0.48`), `g++ 11.4.0`.
- **Cloud H100 (`Modal`, invoked from `aidas` via `modal_h100.py`):** Used for Hopper (`sm_90a`) baselines and H100 vs. B200 comparisons since no bare-metal H100 is available locally.
  - **GPU:** Single NVIDIA H100 80GB HBM3 SXM5 (`sm_90a`, Compute Capability `9.0`, **132 SMs** matching `H100_SM_COUNT` in `demos/low-latency-llama/llama.cuh`, `700 W` TDP, `3.35 TB/s` HBM3) when pinned with **`gpu="H100!"`**.
  - **Container Image:** `nvidia/cuda:12.8.1-devel-ubuntu22.04` + Python `3.12` + `torch==2.11.0+cu128` + `transformers==4.48.3`. Note that hardware-counter profiling (`ncu`) is restricted in Modal containers just like on `kakao-0..3`, while the built-in megakernel profiler (`TIMING_RECORD_ENABLED`), `torch.profiler`, and `ptxas`/`cuobjdump` all work.

## Storage & Paths on `kakao-0..3`

- **`~/data-1/yejoon` (88T shared GPFS across `kakao-0..3`; nearly full — ~38–39 GiB free):** Shared Megakernels workspace visible identically from all four `kakao-*` servers:
  - Checkout: `~/data-1/yejoon/Megakernels`
  - Virtualenv: `~/data-1/yejoon/uv-venvs/megakernels/.venv` (Python `3.12.13`, `torch==2.11.0+cu128`, `triton==3.6.0`, `transformers==4.48.3`, editable `megakernels`)
  - Python & caches: `~/data-1/yejoon/uv-python`, `~/data-1/yejoon/.cache/huggingface`, `~/data-1/yejoon/.cache/uv`
  - Env init script: `~/data-1/yejoon/init_mk.sh`
  - **Space & concurrency caveats:** Because `~/data-1` is nearly full, do **not** write large traces, pickles, or checkpoints here — write them to per-server `/tmp` (or `~/data/yejoon`) and copy final results back to master (`aidas`). Because `~/data-1/yejoon/Megakernels` is shared across `kakao-0..3`, do not run `make clean && make` or edit `include/config.cuh` (e.g., toggling `TIMING_RECORD_ENABLED`) on one node while another node is concurrently compiling or running against the same checkout.
- **`~/data/yejoon` (88T shared GPFS across `kakao-0..3`; ~600 GiB free):** Alternate shared GPFS volume when shared storage beyond `~/data-1` is needed.
- **`/home/jovyan` (100G GPFS, per-server — separate on each `kakao-*` node, up to 98% full on `kakao-1`):** **NEVER** place repositories, virtual environments, or HuggingFace/uv caches here. Dotfiles, `~/.ssh`, and `~/.local/bin` are per-server and differ across nodes.
- **`/tmp` (42T overlay, per-server, ~36–41 TiB free):** Fast **per-server** ephemeral scratch (not shared across `kakao-0..3`, disposable and can be wiped) for large traces/pickles. Copy anything you want to keep back to master (`aidas`) promptly from the specific `kakao-*` node that ran the job.

## Environment Setup & Build Gotchas

Always initialize the environment before building or running on any `kakao-*` server (`kakao-0..3`):

```bash
source ~/data-1/yejoon/init_mk.sh
```

`init_mk.sh` solves five environment pitfalls discovered during setup:

1. **CUDA 13.0 `-arch=sm_100a` `ptxas` failure (fixed in `demos/low-latency-llama/Makefile`):**
   With `nvcc 13.0`, passing `-arch=sm_100a` causes `nvcc` to generate *both* a base `compute_100` PTX pass and a `compute_100a` cubin/PTX pass. `ptxas -arch=compute_100` then aborts with `Instruction 'tcgen05.alloc' not supported on .target 'sm_100'` and `Instruction 'setmaxnreg.inc' not supported on .target 'sm_100'`. Using `-gencode arch=compute_100a,code=sm_100a` in `demos/low-latency-llama/Makefile` restricts compilation to `compute_100a`/`sm_100a` and works cleanly on CUDA 13.0 (and CUDA 12.8).
2. **`CUDA_HOME` / `PATH`:** `/usr/local/cuda/bin` is not in the default non-interactive `PATH` on `kakao-0..3`. `init_mk.sh` sets `CUDA_HOME=/usr/local/cuda` and prepends `/usr/local/cuda/bin`.
3. **`uv` `python3-config` and `libpython3.12.so`:** `uv venv` does not include `python3-config`, causing `Makefile` to fall back to `/opt/conda/bin/python3-config` (Python 3.11). Moreover, symlinking `python3-config` into `.venv/bin` makes `python3-config --ldflags` emit `-L.../.venv/lib` instead of `libpython3.12.so`'s directory. `init_mk.sh` prepends `${VIRTUAL_ENV}/bin:${_MK_PY_ROOT}/bin:/usr/local/cuda/bin` to `PATH` and `${_MK_PY_ROOT}/lib` to `LD_LIBRARY_PATH` so `python3` comes from `.venv/bin` while `python3-config` and `libpython3.12.so` come from the base `uv` Python 3.12 install.
4. **Conda `PYTHONUSERBASE` leak:** `~/.bashrc` sets `PYTHONUSERBASE=/home/jovyan/.local` when conda `base` is active. `init_mk.sh` runs `unset PYTHONUSERBASE` and `export PYTHONNOUSERSITE=1`.
5. **Gated HuggingFace models (`meta-llama/Llama-3.2-1B-Instruct`):** `init_mk.sh` sets `HF_HOME=~/data-1/yejoon/.cache/huggingface` and dynamically loads `HF_TOKEN` from `~/data-1/yejoon/init_kv.sh`. **Never** commit or print API keys or tokens.

## Build, Verification & Benchmark Commands

Run on any `kakao-*` server (`kakao-0..3`) after `source ~/data-1/yejoon/init_mk.sh`:

- **Compile `mk_llama` for B200:**
  ```bash
  cd "$MEGAKERNELS_ROOT/demos/low-latency-llama"
  make clean && make
  ```
  Produces `mk_llama.cpython-312-x86_64-linux-gnu.so` on the shared `~/data-1` volume, immediately usable from all four `kakao-*` nodes (no need to recompile per server).
- **Correctness check (`pyvm` vs `mk` across all 16 layers):**
  ```bash
  cd "$MEGAKERNELS_ROOT"
  CUDA_VISIBLE_DEVICES=<gpu> python megakernels/scripts/diff_test.py layer_limit=None
  ```
  *Note:* `pydra-config` requires `key=value` arguments (passing bare `full` raises `ValueError: Couldn't parse into key-value pair`).
- **End-to-end latency benchmark (`mk` vs eager `torch`):**
  ```bash
  cd "$MEGAKERNELS_ROOT"
  CUDA_VISIBLE_DEVICES=<gpu> python megakernels/scripts/generate.py mode=mk prompt="tell me a funny joke about cookies" ntok=100
  CUDA_VISIBLE_DEVICES=<gpu> python megakernels/scripts/generate.py mode=torch prompt="tell me a funny joke about cookies" ntok=100
  ```
  *Note:* `mode` defaults to `"model"` (invalid), so pass `mode=mk`, `mode=torch`, or `mode=pyvm`. `generate.py` also supports `skip_mk=True`, `skip_rest=True`, `noops=True`, `sched=...`, and `num_warmup=... num_iters=...`.
- **Other scripts:** `megakernels/scripts/bench_engines.py` (OpenAI-compatible server throughput/latency comparison), `megakernels/scripts/llama_repl.py`.

## Profiling Capabilities & Limitations on `kakao-0..3`

- **Nsight Compute (`ncu` 2025.3.0 at `/usr/local/cuda/bin/ncu`): BLOCKED in container (`ERR_NVGPUCTRPERM`) across `kakao-0..3`.**
  The host NVIDIA driver sets `RmProfilingAdminOnly: 1` (`/proc/driver/nvidia/params`) while the Kubernetes containers drop `CAP_SYS_ADMIN` and `CAP_PERFMON`. Even with passwordless `sudo`, `ncu` fails with `ERR_NVGPUCTRPERM` unless a host/cluster admin sets `NVreg_RestrictProfilingToAdminUsers=0` or grants `CAP_SYS_ADMIN`.
- **Nsight Systems (`nsys`):** Not installed on `kakao-0..3`.
- **Working profiling tools on `kakao-0..3`:**
  1. **Built-in cycle-level megakernel profiler (primary tool for per-SM / per-op breakdown):**
     Set `TIMING_RECORD_ENABLED = true` in `include/config.cuh`, recompile `demos/low-latency-llama`, and run:
     ```bash
     CUDA_VISIBLE_DEVICES=<gpu> python megakernels/scripts/diff_test.py layer_limit=None skip_pyvm=True outfile=/tmp/timings.pkl
     ```
     This records timestamps per SM and instruction (`[sm_count, max_instrs, 128]`) for instruction lifecycle and op-internal event slots defined in `demos/low-latency-llama/llama.cuh` (`RMS_START`, `WEIGHT_WAIT_START/DONE`, `ACT_WAIT_DONE`, `EPILOGUE_START`, `ATOMIC_ADD_START/END`, etc.). By default (`TIMING_USE_GLOBALTIMER = true` in `include/config.cuh`), `state::record()` records GPU-wide synchronized `%globaltimer` nanoseconds (`slot 127 = 'NSTM'`) to avoid per-SM `clock64()` frequency drift and CTA launch skew (set `TIMING_USE_GLOBALTIMER = false` for raw `clock64()` cycles). Remember to restore `TIMING_RECORD_ENABLED = false` and recompile before timing clean latency runs.
     - **Standardized interactive timeline export (any `kakao-*` or master, works with or without `torch`):**
       ```bash
       python3 megakernels/scripts/export_timeline.py /tmp/timings.pkl -o reports/execution_timeline.html
       ```
       Produces a self-contained, zoomable HTML5 `<canvas>` timeline across all layers defaulting to 3-way warp-level separation (`Loader` / `Consumer` / `Storer` per SM, toggleable to 1-lane SM view via `--view warp|sm` or the UI button), with an Okabe-Ito color-blind-safe palette, dashed `gwait` stalls, overview minimap, and clickable/soloable operator and warp-lane pills (optional flags: `--layers 1:2`, `--clock-mhz <mhz>`, `--title "..."`).
  2. **PyTorch CUPTI profiler (`torch.profiler` / `megakernels/scripts/make_torch_profile.py`):**
     Verified working in-container (`CUDA_VISIBLE_DEVICES=<gpu> python megakernels/scripts/make_torch_profile.py compile=False ...` produced `10,430` trace events and `685` CUDA kernel events). Useful for comparing PyTorch/Triton/cuBLAS kernel launch overhead and op durations against the megakernel.
  3. **Static binary & sanitizer tools:** `/usr/local/cuda/bin/cuobjdump`, `/usr/local/cuda/bin/nvdisasm`, `/usr/local/cuda/bin/compute-sanitizer`, plus `nvcc` `-Xptxas=--verbose -Xptxas=--warn-on-spills` (already enabled in `Makefile`) and `torch.cuda.Event`.

## Master <-> Slave Sync & GPU Etiquette

Adapted from `~/kv/AGENTS.md` (three one-way lanes):

- **Code, master -> slave (git via GitHub `origin`):** Write code on `aidas` (master), commit, and `git push origin main` (`git@github.com:yejoon-lee/Megakernels.git`), then run `git pull` in `~/data-1/yejoon/Megakernels` on **any** `kakao-*` node (since `~/data-1` is shared across `kakao-0..3`, one pull updates all four nodes).
  - The slave repo's `origin` fetches from `https://github.com/yejoon-lee/Megakernels.git` with `pushurl` set to `DISABLED` (plus `upstream` pointing to `https://github.com/HazyResearch/Megakernels.git`, also `pushurl = DISABLED`). Never push commits from any `kakao-*` node and never restore the `pushurl`.
  - `/home/jovyan/.ssh/id_ed25519` is per-server (and has `0660` permissions on `kakao-1`/`kakao-3` and is not authorized for `yejoon-lee`'s GitHub on `kakao-0`), so do not alter `~/.ssh` permissions; use HTTPS (or configure a read-only deploy key / PAT under `~/data-1/yejoon/` if the repo is moved to a private GitHub repo).
- **Emergency code recovery, slave -> master:** Master has a fetch-only `kakao` remote (`kakao-0:data-1/yejoon/Megakernels`, `pushurl = DISABLED`) for audit/recovery (`git fetch kakao && git log main..kakao/main` should be empty). Never use it to push code to the slave.
- **Results, slave -> master:** Traces, pickles, HTML timelines, and CSVs (`reports/`, `/tmp`) never go through git. Transfer `/tmp` outputs back to master from the **specific** `kakao-*` node that ran the job (since `/tmp` is per-server), or from shared `~/data` / `~/data-1`, via `scp` or `tar | ssh` (`rsync` is not installed system-wide on `kakao-0..3`; only `/home/jovyan/.local/bin/rsync` exists on `kakao-2`).
- **GPU etiquette:**
  - Always check `nvidia-smi` across `kakao-0..3` before launching jobs to find free GPUs and respect teammates' active processes. Note that `kakao-2` (or concurrent SSH bursts to `ssh-nipagpu.kakaocloud.com`) can occasionally drop an initial SSH handshake with `kex_exchange_identification`; probe sequentially, retry, or pick another `kakao-*` node.
  - Always pin jobs with `CUDA_VISIBLE_DEVICES=<gpu_id>`.
  - If idle dummy processes (`GPU_DUMMY_KEEPER`) from `gpu-idle-keeper` are holding GPUs on a node, clear them on that node with `~/data-1/gpu-idle-keeper/kill-dummy` (`--list` to inspect; kills that node's dummy holding all 8 GPUs; never kill real user workloads).
  - **Always explicitly report which server and GPU indices** (e.g., `kakao-0` GPU 0, `kakao-3` GPU 0, or `Modal H100!`) were used for every job.

## Running H100 Experiments on Modal (`modal_h100.py`)

Run from the repo root on `aidas` (`modal` CLI installed at `/home/yejoon/.local/bin/modal`, authenticated in `~/.modal.toml`).

- **Persistent Modal resources (already provisioned):**
  - Secret: `huggingface-secret` (`HF_TOKEN` for gated `meta-llama/Llama-3.2-1B-Instruct`)
  - Volumes: `megakernels-hf-cache` (mounted at `/root/.cache/huggingface`) and `megakernels-outputs` (mounted at `/outputs` for timing pickles)
- **Important GPU pinning gotcha (`H100!` vs. `H100`):**
  Modal automatically upgrades `gpu="H100"` to an **H200** (`4.8 TB/s` HBM3e, ~1.4× higher memory bandwidth than H100's `3.35 TB/s` HBM3) when capacity is available. Always use **`gpu="H100!"`** (the default in `modal_h100.py`) for true H100 benchmarks, and pass `--gpu H200` only when explicitly benchmarking H200.
- **How `modal_h100.py` works:**
  Mounts the local workspace (including `ThunderKittens/`, excluding `.git`, `*.so`, `reports`, `.agents`, `.venv`), copies it into writable `/tmp/Megakernels` inside the container, compiles `demos/low-latency-llama` with `GPU=H100` (`-DKITTENS_HOPPER -arch=sm_90a`), runs the requested task, and exits immediately so billing stops on completion.
- **Common commands:**
  ```bash
  # Full verification (compile + 16-layer diff_test + generate mk & torch) on exact H100 SXM
  modal run modal_h100.py

  # Individual tasks
  modal run modal_h100.py --task diff
  modal run modal_h100.py --task bench --ntok 100 --num-warmup 5 --num-iters 10
  modal run modal_h100.py --task mk --ntok 100 --num-warmup 5 --num-iters 10

  # Run custom command(s) after compiling (e.g., skip_rest / skip_mk overhead breakdown)
  modal run modal_h100.py --task cmd --extra-cmd "python3 megakernels/scripts/generate.py mode=mk skip_rest=True ntok=100 num_warmup=5 num_iters=10 tokens=False"

  # Capture built-in megakernel timing trace (toggles TIMING_RECORD_ENABLED in-container only,
  # leaving local include/config.cuh untouched) and write pickle locally + to Modal Volume
  modal run modal_h100.py --task timing --local-out reports/h100_timings.pkl
  python3 megakernels/scripts/export_timeline.py reports/h100_timings.pkl -o reports/h100_timeline.html

  # Compare on H200 with the same sm_90a binary
  modal run modal_h100.py --gpu H200 --task mk

  # Interactive bash shell on exact H100 SXM with cached image, volumes, and secret
  modal shell modal_h100.py::run_h100
  ```

## Initial H100 Baseline & Findings (`Modal H100!`, `NVIDIA H100 80GB HBM3`)

- **Compiler (`nvcc` 12.8.1, `-DKITTENS_HOPPER -arch=sm_90a`):**
  `ptxas` reports **96 registers**, **16 barriers**, **10,384 B static shared memory**, **880 B stack frame**, and **0 B spill stores / 0 B spill loads** (no local-memory spills, unlike B200 `sm_100a` / CUDA 13.0).
- **Correctness (`diff_test.py layer_limit=None`):**
  Passed across all 16 layers of `meta-llama/Llama-3.2-1B-Instruct` (`pyvm` `2.436 s` vs `mk` `0.00356 s`; `logits` max abs diff `0.1333`, mean rel diff `0.0573`; SM queue lengths `65–66`, scheduler cost balance min `0.94` / mean `0.98`).
- **End-to-end decode benchmark (`generate.py`, `meta-llama/Llama-3.2-1B-Instruct`, `ntok=100`, `num_warmup=5`, `num_iters=10`, `batch_size=1`, `sched=rr`):**
  - `mode=mk` (full): **96.31–97.99 ms** avg for 99 decode tokens (~`973–990 µs/tok`) -> **1,010–1,028 tok/s** (~`75–76%` of H100 `3.35 TB/s` HBM3 bandwidth).
  - `mode=mk skip_rest=True` (megakernel + `barriers.fill_`): **92.85 ms** avg (~`938 µs/tok`) -> **1,066.22 tok/s** (**78.9%** of H100 peak HBM3 bandwidth, reproducing the May 27, 2025 HazyResearch blog post's `78%` figure).
  - `mode=mk skip_mk=True` (surrounding PyTorch ops only): **3.63 ms** avg (~`36.7 µs/tok`).
  - `mode=torch` (eager): **565.49 ms** avg (CPU: `565.30 ms`) -> **175.07 tok/s**.

## Initial B200 Baseline & Findings (`kakao-1` GPU 0, commit `7309cec` + `Makefile` `-gencode` fix)

- **Compiler (`nvcc` 13.0.48, `g++` 11.4.0, `-gencode arch=compute_100a,code=sm_100a`):**
  `ptxas` reports **96 registers**, **16 barriers**, **10,528 B static shared memory**, **944 B stack frame**, and **52 B spill stores / 116 B spill loads** (local-memory register spills worth inspecting when profiling B200 performance).
- **Correctness (`diff_test.py layer_limit=None`):**
  Passed across all 16 layers of `meta-llama/Llama-3.2-1B-Instruct` (`pyvm` `2.684 s` vs `mk` `0.0036 s`; `logits` max abs diff `0.1328125`, mean rel diff `0.04985`; SM queue lengths `63–64`, scheduler cost balance min `0.90` / mean `0.95`).
- **End-to-end decode benchmark (`generate.py`, `meta-llama/Llama-3.2-1B-Instruct`, `ntok=100`, `num_warmup=5`, `num_iters=10`, `batch_size=1`):**
  - `mode=mk`: **62.58 ms** avg for 99 decode tokens (CPU: `9.59 ms`) -> **1,581.87 tok/s** (~`0.632 ms/tok`).
  - `mode=torch` (eager): **753.12 ms** avg (CPU: `752.99 ms`) -> **131.45 tok/s**.
