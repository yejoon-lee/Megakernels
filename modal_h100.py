"""Modal runner for HazyResearch/Megakernels on NVIDIA H100 (or H200).

Examples:
    # Full smoke test (compile + diff_test + generate mk & torch) on exact H100 SXM
    modal run modal_h100.py

    # Run only specific tasks
    modal run modal_h100.py --task diff
    modal run modal_h100.py --task bench --ntok 100 --num-warmup 5 --num-iters 10

    # Capture built-in megakernel timing trace and save locally to reports/h100_timings.pkl
    modal run modal_h100.py --task timing --local-out reports/h100_timings.pkl

    # Compare against H200 (4.8 TB/s HBM3e vs H100's 3.35 TB/s HBM3)
    modal run modal_h100.py --gpu H200 --task bench

    # Interactive bash shell on exact H100 SXM with the full environment mounted
    modal shell modal_h100.py::run_h100
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import modal

APP_NAME = "megakernels-h100"
CUDA_TAG = "12.8.1-devel-ubuntu22.04"
REMOTE_REPO = "/workspace/Megakernels"
HF_CACHE_DIR = "/root/.cache/huggingface"
OUTPUT_DIR = "/outputs"

hf_cache_vol = modal.Volume.from_name("megakernels-hf-cache", create_if_missing=True)
outputs_vol = modal.Volume.from_name("megakernels-outputs", create_if_missing=True)

image = (
    modal.Image.from_registry(f"nvidia/cuda:{CUDA_TAG}", add_python="3.12")
    .entrypoint([])
    .apt_install("build-essential", "git")
    .uv_pip_install(
        "torch==2.11.0+cu128",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .uv_pip_install(
        "transformers==4.48.3",
        "pydra-config>=0.0.13",
        "accelerate",
        "tabulate",
        "tqdm",
        "matplotlib",
        "einops",
        "openai",
        "psutil",
        "art",
        "pybind11",
        "hf-transfer",
    )
    .env(
        {
            "HF_HOME": HF_CACHE_DIR,
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "MEGAKERNELS_ROOT": REMOTE_REPO,
            "THUNDERKITTENS_ROOT": f"{REMOTE_REPO}/ThunderKittens",
            "PYTHONPATH": REMOTE_REPO,
            "PYTHON_VERSION": "3.12",
            "GPU": "H100",
        }
    )
    .add_local_dir(
        ".",
        remote_path=REMOTE_REPO,
        ignore=[
            ".git",
            "ThunderKittens/.git",
            "**/__pycache__",
            "*.so",
            "reports",
            ".agents",
            ".venv",
        ],
    )
)

app = modal.App(APP_NAME, image=image)


def _run(cmd: list[str], cwd: str, env: dict[str, str]) -> None:
    print(f"\n>>> [{' '.join(cmd)}] (cwd={cwd})", flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def _prepare_env(work_dir: str) -> dict[str, str]:
    env = os.environ.copy()
    py_bin_dir = str(Path(sys.executable).resolve().parent)
    py_lib_dir = sysconfig.get_config_var("LIBDIR") or ""
    cuda_bin = "/usr/local/cuda/bin"

    path_parts = [p for p in [py_bin_dir, cuda_bin, env.get("PATH", "")] if p]
    env["PATH"] = ":".join(path_parts)

    ld_parts = [p for p in [py_lib_dir, env.get("LD_LIBRARY_PATH", "")] if p]
    if ld_parts:
        env["LD_LIBRARY_PATH"] = ":".join(ld_parts)

    env["MEGAKERNELS_ROOT"] = work_dir
    env["THUNDERKITTENS_ROOT"] = f"{work_dir}/ThunderKittens"
    env["PYTHONPATH"] = work_dir
    env["PYTHON_VERSION"] = f"{sys.version_info.major}.{sys.version_info.minor}"
    env["GPU"] = "H100"
    return env


def _set_timing_enabled(config_path: Path, enabled: bool) -> None:
    text = config_path.read_text()
    val = "true" if enabled else "false"
    updated, count = re.subn(
        r"(static\s+constexpr\s+bool\s+TIMING_RECORD_ENABLED\s*=\s*)(true|false)(\s*;)",
        rf"\g<1>{val}\g<3>",
        text,
    )
    if count != 1:
        raise RuntimeError(
            f"Expected 1 TIMING_RECORD_ENABLED line in {config_path}, found {count}"
        )
    config_path.write_text(updated)
    print(f"Set TIMING_RECORD_ENABLED = {val} in {config_path}", flush=True)


@app.function(
    gpu="H100!",  # Pin exact H100 SXM (avoid automatic upgrade to H200)
    timeout=1800,
    volumes={
        HF_CACHE_DIR: hf_cache_vol,
        OUTPUT_DIR: outputs_vol,
    },
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def run_h100(
    task: str = "all",
    prompt: str = "tell me a funny joke about cookies",
    ntok: int = 100,
    num_warmup: int = 5,
    num_iters: int = 10,
    sched: str = "rr",
    timing_name: str = "h100_timings.pkl",
    extra_cmd: str = "",
) -> bytes | None:
    """Compile mk_llama for Hopper (sm_90a, 132 SMs) and run requested task(s).

    task:
      - "all":    compile -> diff_test (16 layers) -> generate (mk & torch)
      - "diff":   compile -> diff_test (16 layers)
      - "bench":  compile -> generate (mk & torch)
      - "mk":     compile -> generate (mk only)
      - "timing": compile with TIMING_RECORD_ENABLED=true -> diff_test (skip_pyvm) -> return pickle bytes
      - "cmd":    compile -> run arbitrary shell command in `extra_cmd`
    """
    import torch

    print("=== GPU & Toolchain Info ===", flush=True)
    subprocess.run(["nvidia-smi"], check=True)
    props = torch.cuda.get_device_properties(0)
    print(
        f"PyTorch {torch.__version__} | Device: {props.name} | "
        f"CC {props.major}.{props.minor} | SMs: {props.multi_processor_count} | "
        f"VRAM: {props.total_memory / (1024**3):.1f} GiB",
        flush=True,
    )

    # Copy mounted repo into writable /tmp workspace so container-side builds/patches
    # work cleanly regardless of mount permissions.
    work_dir = "/tmp/Megakernels"
    if os.path.exists(work_dir):
        shutil.rmtree(work_dir)
    shutil.copytree(REMOTE_REPO, work_dir)
    env = _prepare_env(work_dir)

    print(
        f"python3={shutil.which('python3', path=env['PATH'])} | "
        f"python3-config={shutil.which('python3-config', path=env['PATH'])} | "
        f"nvcc={shutil.which('nvcc', path=env['PATH'])}",
        flush=True,
    )

    enable_timing = task == "timing"
    _set_timing_enabled(Path(work_dir) / "include" / "config.cuh", enable_timing)

    demo_dir = f"{work_dir}/demos/low-latency-llama"
    _run(["make", "clean"], cwd=demo_dir, env=env)
    _run(["make"], cwd=demo_dir, env=env)

    result_bytes: bytes | None = None

    if task in ("all", "diff"):
        _run(
            [
                "python3",
                "megakernels/scripts/diff_test.py",
                "layer_limit=None",
                f"sched={sched}",
            ],
            cwd=work_dir,
            env=env,
        )

    if task in ("all", "bench", "mk"):
        _run(
            [
                "python3",
                "megakernels/scripts/generate.py",
                "mode=mk",
                f"prompt={prompt}",
                f"ntok={ntok}",
                f"num_warmup={num_warmup}",
                f"num_iters={num_iters}",
                f"sched={sched}",
            ],
            cwd=work_dir,
            env=env,
        )

    if task in ("all", "bench"):
        _run(
            [
                "python3",
                "megakernels/scripts/generate.py",
                "mode=torch",
                f"prompt={prompt}",
                f"ntok={ntok}",
                f"num_warmup={num_warmup}",
                f"num_iters={num_iters}",
            ],
            cwd=work_dir,
            env=env,
        )

    if task == "timing":
        out_path = Path(OUTPUT_DIR) / timing_name
        _run(
            [
                "python3",
                "megakernels/scripts/diff_test.py",
                "layer_limit=None",
                "skip_pyvm=True",
                f"sched={sched}",
                f"outfile={out_path}",
            ],
            cwd=work_dir,
            env=env,
        )
        outputs_vol.commit()
        result_bytes = out_path.read_bytes()
        print(
            f"Saved timing trace ({len(result_bytes):,} bytes) to Volume at {out_path}",
            flush=True,
        )

    if task == "cmd":
        if not extra_cmd:
            raise ValueError("task='cmd' requires --extra-cmd")
        _run(["bash", "-lc", extra_cmd], cwd=work_dir, env=env)

    hf_cache_vol.commit()
    return result_bytes


@app.local_entrypoint()
def main(
    task: str = "all",
    gpu: str = "H100!",
    prompt: str = "tell me a funny joke about cookies",
    ntok: int = 100,
    num_warmup: int = 5,
    num_iters: int = 10,
    sched: str = "rr",
    timing_name: str = "h100_timings.pkl",
    local_out: str = "",
    extra_cmd: str = "",
) -> None:
    fn = run_h100 if gpu == "H100!" else run_h100.with_options(gpu=gpu)
    print(f"Launching Modal task='{task}' on gpu='{gpu}'...", flush=True)
    data = fn.remote(
        task=task,
        prompt=prompt,
        ntok=ntok,
        num_warmup=num_warmup,
        num_iters=num_iters,
        sched=sched,
        timing_name=timing_name,
        extra_cmd=extra_cmd,
    )
    if data is not None:
        dest = Path(local_out) if local_out else Path("reports") / timing_name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        print(f"Wrote timing trace locally to {dest} ({len(data):,} bytes)")
