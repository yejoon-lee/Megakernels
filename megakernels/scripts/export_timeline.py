#!/usr/bin/env python3
"""Export a standalone, zoomable, color-blind-friendly megakernel execution timeline HTML.

Reads a megakernel timing pickle produced by ``diff_test.py outfile=...`` or
custom timing scripts (both with and without ``torch`` installed) and writes a
zero-dependency HTML5 ``<canvas>`` timeline viewer with:
- Three-way warp-level separation (Loader warp, Consumer warps, Storer warp) per SM,
  plus a live toggle to a compact 1-lane-per-SM view
- Full multi-layer timeline by default (or filtered via ``--layers``)
- Continuous X/Y zoom, pan, rubber-band box zoom, and overview minimap
- Okabe-Ito / Paul Tol color-blind-friendly light & dark palettes
- Distinctive 45-degree dashed/hatched ``gwait`` stall pattern
- Click-to-toggle and double-click-to-solo operator & warp-lane pills
"""

from __future__ import annotations

import argparse
import html as html_lib
import io
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

# Default timing slots from Megakernels / ThunderKittens built-in profiler
DEFAULT_CTRL_START = 0
DEFAULT_IFETCH_DONE = 1
DEFAULT_PAGE_ALLOC_DONE = 2
DEFAULT_SEMS_SETUP = 3
DEFAULT_CTRL_END = 4
DEFAULT_LOADER_START = 5
DEFAULT_LOADER_END = 6
DEFAULT_LAUNCHER_START = 7
DEFAULT_LAUNCHER_END = 8
DEFAULT_STORER_START = 9
DEFAULT_STORER_END = 10
DEFAULT_C0_START = 11
DEFAULT_C0_END = 12
NUM_CONSUMER_WARPS = 16
DEFAULT_AT_GMEM_WAIT = 44
DEFAULT_DONE_GMEM_WAIT = 45
DEFAULT_AT_GMEM_STORE = 46
DEFAULT_DONE_GMEM_STORE = 47
DEFAULT_FIRST_LOAD = 48
DEFAULT_FIRST_USE = 49
DEFAULT_FIRST_STORE = 50
DEFAULT_LAST_LOAD = 51
DEFAULT_LAST_USE = 52
DEFAULT_LAST_STORE = 53
DEFAULT_OUTPUT_READY = 54
DEFAULT_GLOBAL_NS = 68
DEFAULT_TIMER_META_SLOT = 127
TIMER_META_GLOBALTIMER_NS = 0x4E53544D  # 'NSTM'

OP_DEFS: dict[int, tuple[str, str, str]] = {
    1: ("RMS_QKV_RoPE", "QKV", "--op-1"),
    2: ("PartialAttn", "Attn", "--op-2"),
    3: ("AttnReduction", "Red", "--op-3"),
    4: ("O_Proj", "OProj", "--op-4"),
    5: ("RMS_UpGateSiLU", "UpGate", "--op-5"),
    6: ("DownProj", "Down", "--op-6"),
    7: ("RMS_LM_Head", "LMHead", "--op-7"),
}


class _FakeStorage:
    def __init__(self, buf: bytes, dtype: np.dtype[Any]):
        self.buf = buf
        self.dtype = dtype


class _DummyObj:
    pass


def load_timings_pickle(path: Path) -> dict[str, Any]:
    """Load a timing pickle, falling back to pure NumPy if ``torch`` is unavailable."""
    try:
        import torch  # type: ignore  # noqa: F401

        with open(path, "rb") as f:
            data = pickle.load(f)
        out = dict(data)
        for key in ("timings", "instructions", "cost_per_sm"):
            val = out.get(key)
            if val is not None and hasattr(val, "cpu"):
                out[key] = val.cpu().numpy()
        return out
    except ImportError:
        pass

    class _TorchFreeUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            if module == "torch._utils" and name == "_rebuild_tensor_v2":

                def rebuild(
                    storage: _FakeStorage,
                    offset: int,
                    size: tuple[int, ...],
                    stride: tuple[int, ...],
                    req_grad: bool,
                    backward_hooks: Any,
                ) -> np.ndarray:
                    itemsize = np.dtype(storage.dtype).itemsize
                    arr = np.frombuffer(
                        storage.buf, dtype=storage.dtype, offset=offset * itemsize
                    )
                    count = int(np.prod(size)) if len(size) > 0 else 1
                    return arr[:count].reshape(size)

                return rebuild

            if module == "torch.storage" and name == "_load_from_bytes":

                def load_bytes(b: bytes) -> _FakeStorage:
                    bio = io.BytesIO(b)
                    pickle.load(bio)  # magic
                    pickle.load(bio)  # protocol version
                    pickle.load(bio)  # sys_info
                    meta: dict[str, Any] = {}

                    class _StorageHeaderUnpickler(pickle.Unpickler):
                        def find_class(self, m: str, n: str) -> Any:
                            if m == "torch":
                                return n
                            return super().find_class(m, n)

                        def persistent_load(self, saved_id: Any) -> Any:
                            meta["id"] = saved_id
                            return saved_id

                    _StorageHeaderUnpickler(bio).load()
                    pickle.load(bio)  # storage keys
                    n_elems = int(np.frombuffer(bio.read(8), dtype=np.int64)[0])
                    tname = str(meta["id"][1])
                    if "Long" in tname or "Int64" in tname:
                        dt = np.dtype(np.int64)
                    elif "Int" in tname:
                        dt = np.dtype(np.int32)
                    elif "Short" in tname:
                        dt = np.dtype(np.int16)
                    elif "Byte" in tname:
                        dt = np.dtype(np.uint8)
                    else:
                        dt = np.dtype(np.float32)
                    raw = bio.read(n_elems * dt.itemsize)
                    return _FakeStorage(raw, dt)

                return load_bytes

            if module == "collections" and name == "OrderedDict":
                from collections import OrderedDict

                return OrderedDict

            if module.startswith("megakernels.") or module.startswith("torch"):
                return type(name, (_DummyObj,), {})

            return super().find_class(module, name)

    with open(path, "rb") as f:
        return dict(_TorchFreeUnpickler(f).load())


def build_time_converter(
    data: dict[str, Any],
    timings: np.ndarray,
    instructions: np.ndarray,
    clock_mhz_arg: Optional[float],
    global_ns_slot: int = DEFAULT_GLOBAL_NS,
    timer_meta_slot: int = DEFAULT_TIMER_META_SLOT,
) -> tuple[Any, str, Optional[float], str]:
    """Return ``(convert_fn(sm, raw_val), unit, clock_mhz, clock_source)``.

    Automatically chooses between:
    1. Native GPU-wide ``%globaltimer`` nanoseconds (``slot 127 == 0x4E53544D``)
    2. Per-SM piecewise ``%globaltimer`` interpolation (``slot 68`` populated)
    3. Explicit ``--clock-mhz``, CUDA event estimate, or raw ``clock64()`` cycles
    """
    if clock_mhz_arg is not None:
        if clock_mhz_arg <= 0:
            return (lambda sm, raw: float(raw)), "cyc", None, "raw clock64() cycles"
        scale = float(clock_mhz_arg)
        return (lambda sm, raw: float(raw) / scale), "µs", float(clock_mhz_arg), "explicit --clock-mhz"

    # Mode 1: Native GPU-wide synchronized %globaltimer (32-bit ns wrap-safe)
    if timings.shape[-1] > timer_meta_slot:
        valid_mask = instructions[:, :, 0] != 0
        meta_vals = timings[:, :, timer_meta_slot][valid_mask]
        if meta_vals.size > 0 and np.any((meta_vals & 0xFFFFFFFF) == TIMER_META_GLOBALTIMER_NS):
            sample_slice = timings[:, :, :55][valid_mask]
            nz_u32 = (sample_slice[sample_slice != 0]).astype(np.int64) & 0xFFFFFFFF
            if nz_u32.size > 0:
                ref = int(nz_u32[0])
                deltas = ((nz_u32 - ref + (1 << 31)) % (1 << 32)) - (1 << 31)
                base_u32 = (ref + int(deltas.min())) & 0xFFFFFFFF

                def conv_globaltimer(sm: int, raw: int) -> float:
                    val_u32 = int(raw) & 0xFFFFFFFF
                    return float((val_u32 - base_u32) & 0xFFFFFFFF) / 1000.0

                return conv_globaltimer, "µs", None, "GPU-wide %globaltimer (ns)"

    # Mode 2: Per-SM piecewise %globaltimer interpolation (removes per-SM clock drift)
    if timings.shape[-1] > global_ns_slot:
        num_sms = instructions.shape[0]
        anchors: list[tuple[np.ndarray, np.ndarray]] = []
        sm_mhzs: list[float] = []
        has_anchors = False
        for sm in range(num_sms):
            xs = [0.0]
            ys = [0.0]
            for idx in range(instructions.shape[1]):
                c = int(timings[sm, idx, DEFAULT_CTRL_END])
                ns = int(timings[sm, idx, global_ns_slot])
                if c > xs[-1] and ns > ys[-1] * 1000.0:
                    xs.append(float(c))
                    ys.append(ns / 1000.0)
            xs_arr = np.array(xs, dtype=np.float64)
            ys_arr = np.array(ys, dtype=np.float64)
            anchors.append((xs_arr, ys_arr))
            if len(xs_arr) >= 2 and ys_arr[-1] > 0:
                has_anchors = True
                sm_mhzs.append(float(xs_arr[-1] / ys_arr[-1]))

        if has_anchors and sm_mhzs:
            median_mhz = float(np.median(sm_mhzs))

            def conv_interp(sm: int, raw: int) -> float:
                xs_arr, ys_arr = anchors[sm]
                if len(xs_arr) < 2:
                    return float(raw) / median_mhz
                x = float(raw)
                if x <= xs_arr[-1]:
                    return float(np.interp(x, xs_arr, ys_arr))
                dx = xs_arr[-1] - xs_arr[-2]
                slope = (ys_arr[-1] - ys_arr[-2]) / dx if dx > 0 else (1.0 / median_mhz)
                return float(ys_arr[-1] + (x - xs_arr[-1]) * slope)

            return conv_interp, "µs", round(median_mhz, 2), "per-SM %globaltimer interpolation"

    # Mode 3: CUDA event estimate or raw cycles
    ev_us = data.get("event_times_us")
    if ev_us:
        max_cyc = int(timings[:, :, DEFAULT_CTRL_END].max())
        last_us = float(ev_us[-1])
        if max_cyc > 0 and last_us > 0:
            mhz = max_cyc / last_us
            return (lambda sm, raw: float(raw) / mhz), "µs", round(mhz, 2), "estimated via CUDA event"

    return (lambda sm, raw: float(raw)), "cyc", None, "raw clock64() cycles"


def parse_layers_arg(layers_arg: Optional[str]) -> Optional[set[int]]:
    """Parse ``--layers`` specs like ``1:2`` or ``0,1,15`` or ``-1``."""
    if not layers_arg:
        return None
    selected: set[int] = set()
    for part in layers_arg.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            lo_s, hi_s = part.split(":", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                raise ValueError(f"Invalid layer range {part!r}: end < start")
            selected.update(range(lo, hi + 1))
        else:
            selected.add(int(part))
    return selected


def instr_iters_and_layer(row: np.ndarray) -> tuple[int, int]:
    """Decode iteration count and layer index (``-1`` for non-layer ops like LM head)."""
    op = int(row[0])
    if op in (1, 4, 6):
        return max(1, int(row[3] - row[2])), int(row[1])
    if op == 5:
        return max(1, int(row[2]) * 2), int(row[1])
    if op in (2, 3):
        return 1, int(row[1])
    if op == 7:
        return max(1, int(row[2] - row[1])), -1
    return 1, -1


def release_lid_order(op: int, iters: int) -> list[int]:
    """Return controller's exact 13-page logical release permutation ``ret_order[query]``."""
    if op == 2:  # PartialAttention
        return [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1]
    if op == 3:  # AttentionReduction
        return [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0]
    if op in (1, 4, 5, 6, 7):  # matvec_pipeline / rms_matvec_pipeline
        if iters == 1:
            return [5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4]
        if iters == 2:
            return [9, 10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8]
        rem = iters % 3
        if rem == 1:
            return [0, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4]
        if rem == 2:
            return [0, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8]
    return [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]


def _span_or_zero(
    sm: int, row: np.ndarray, start_slot: int, end_slot: int, convert_ts: Any
) -> tuple[float, float, bool]:
    if start_slot >= len(row) or end_slot >= len(row):
        return 0.0, 0.0, False
    s_raw = int(row[start_slot])
    e_raw = int(row[end_slot])
    if s_raw != 0 and e_raw != 0:
        s_val = round(convert_ts(sm, s_raw), 2)
        e_val = round(convert_ts(sm, e_raw), 2)
        if e_val > s_val:
            return s_val, e_val, True
    return 0.0, 0.0, False


def _ts_or_zero(sm: int, row: np.ndarray, slot: int, convert_ts: Any) -> float:
    if slot >= len(row):
        return 0.0
    raw = int(row[slot])
    if raw == 0:
        return 0.0
    return round(convert_ts(sm, raw), 2)


def _consumer_warp_envelope(
    sm: int,
    row: np.ndarray,
    op: int,
    c0_s: float,
    c0_e: float,
    c0_ok: bool,
    convert_ts: Any,
) -> tuple[float, float, float, float]:
    """Compute (minStart, maxStart, minEnd, maxEnd) across consumer warps."""
    # AttentionReduction writes TEVENT_CONSUMER_START + 16 + warpid (slots 27..34),
    # overlapping C8..C15 slots. Restrict scan to C0..C7 for op == 3.
    max_w = 8 if op == 3 else NUM_CONSUMER_WARPS
    starts: list[float] = []
    ends: list[float] = []
    for w in range(max_w):
        s_slot = DEFAULT_C0_START + 2 * w
        e_slot = s_slot + 1
        if e_slot >= len(row):
            break
        s_raw = int(row[s_slot])
        e_raw = int(row[e_slot])
        if s_raw != 0 and e_raw != 0:
            s_val = round(convert_ts(sm, s_raw), 2)
            e_val = round(convert_ts(sm, e_raw), 2)
            if e_val > s_val and (not c0_ok or abs(s_val - c0_s) < 200.0):
                starts.append(s_val)
                ends.append(e_val)
    if not starts:
        return (c0_s, c0_s, c0_e, c0_e) if c0_ok else (0.0, 0.0, 0.0, 0.0)
    return (
        round(min(starts), 2),
        round(max(starts), 2),
        round(min(ends), 2),
        round(max(ends), 2),
    )


def _resolve_seq_len_info(
    data: dict[str, Any],
    instructions: np.ndarray,
    seq_len_arg: Optional[int] = None,
) -> tuple[Optional[int], Optional[int], Optional[int], Optional[str], Optional[int], Optional[int]]:
    """Resolve (seq_len, pos_id, kv_blocks, source, prompt_len, ntok) for a trace."""
    prompt_len = int(data["prompt_len"]) if data.get("prompt_len") is not None else None
    ntok = int(data["ntok"]) if data.get("ntok") is not None else None

    seq_len: Optional[int] = None
    pos_id: Optional[int] = None
    seq_len_source: Optional[str] = None

    if seq_len_arg is not None:
        if int(seq_len_arg) < 1:
            raise ValueError(f"--seq-len must be >= 1, got {seq_len_arg}")
        seq_len = int(seq_len_arg)
        pos_id = seq_len - 1
        seq_len_source = "cli"
    else:
        raw_seq_len = data.get("seq_len")
        raw_pos_id = data.get("pos_id")
        if raw_seq_len is not None or raw_pos_id is not None:
            seq_len_source = "pickle"
            if raw_seq_len is not None:
                seq_len = int(raw_seq_len)
                pos_id = int(raw_pos_id) if raw_pos_id is not None else seq_len - 1
            else:
                pos_id = int(raw_pos_id)
                seq_len = pos_id + 1
        else:
            cost_raw = data.get("cost_per_sm")
            if cost_raw is not None:
                candidates: list[int] = []
                num_sms, max_instrs, _ = instructions.shape
                if len(cost_raw) == num_sms:
                    for sm in range(num_sms):
                        non_attn_cost = 0.0
                        attn_weight = 0.0
                        has_reduction = False
                        for i in range(max_instrs):
                            row = instructions[sm, i]
                            op = int(row[0])
                            if op == 0:
                                continue
                            if op == 3:
                                has_reduction = True
                                break
                            if op in (1, 4, 5, 6, 7):
                                iters, _ = instr_iters_and_layer(row)
                                non_attn_cost += iters * 32768
                            elif op == 2:
                                num_partials = max(1, int(row[3])) if len(row) > 3 else 1
                                attn_weight += 128.0 / num_partials
                        if has_reduction or attn_weight <= 0.0:
                            continue
                        cand = (float(cost_raw[sm]) - non_attn_cost) / attn_weight
                        rounded = int(round(cand))
                        if rounded >= 1 and abs(cand - rounded) <= 1e-3:
                            candidates.append(rounded)
                        else:
                            candidates = []
                            break
                    if candidates and len(set(candidates)) == 1:
                        seq_len = candidates[0]
                        pos_id = seq_len - 1
                        seq_len_source = "inferred from cost_per_sm"

    kv_blocks = (seq_len + 15) // 16 if seq_len is not None else None
    return seq_len, pos_id, kv_blocks, seq_len_source, prompt_len, ntok


def _estimate_op_bytes(op: int, iters: int, ins_row: np.ndarray, seq_len: Optional[int]) -> int:
    """Estimate HBM weight/KV bytes read by an instruction."""
    if op in (1, 4, 5, 6, 7):
        # All matvec_pipeline ops load 4 * st_bf<16, 512> = 65,536 bytes per iter
        return int(iters) * 65536
    if op == 2:
        seq = int(seq_len) if seq_len is not None else 20
        num_partials = max(1, int(ins_row[3])) if len(ins_row) > 3 else 1
        toks = (seq + num_partials - 1) // num_partials
        return toks * 64 * 2 * 2  # K + V bf16 with head_dim=64
    return 0


def extract_timeline(
    data: dict[str, Any],
    clock_mhz_arg: Optional[float] = None,
    layers_arg: Optional[str] = None,
    default_view: str = "warp",
    loader_start_slot: int = DEFAULT_LOADER_START,
    loader_end_slot: int = DEFAULT_LOADER_END,
    launcher_start_slot: int = DEFAULT_LAUNCHER_START,
    launcher_end_slot: int = DEFAULT_LAUNCHER_END,
    consumer_start_slot: int = DEFAULT_C0_START,
    consumer_end_slot: int = DEFAULT_C0_END,
    storer_start_slot: int = DEFAULT_STORER_START,
    storer_end_slot: int = DEFAULT_STORER_END,
    gw_start_slot: int = DEFAULT_AT_GMEM_WAIT,
    gw_end_slot: int = DEFAULT_DONE_GMEM_WAIT,
    title: Optional[str] = None,
    seq_len_arg: Optional[int] = None,
) -> dict[str, Any]:
    """Extract normalized warp timeline payload for the standalone HTML viewer."""
    timings = np.asarray(data["timings"], dtype=np.int64)
    instructions = np.asarray(data["instructions"], dtype=np.int64)
    convert_ts, unit, clock_mhz, clock_source = build_time_converter(
        data, timings, instructions, clock_mhz_arg
    )
    selected_layers = parse_layers_arg(layers_arg)
    seq_len, pos_id, kv_blocks, seq_len_source, prompt_len, ntok = _resolve_seq_len_info(
        data, instructions, seq_len_arg=seq_len_arg
    )

    num_sms, max_instrs, _ = instructions.shape
    rows: list[list[Any]] = []
    op_counts: Counter[int] = Counter()
    layer_spans: dict[int, list[float]] = defaultdict(lambda: [float("inf"), float("-inf")])
    all_starts: list[float] = []
    all_ends: list[float] = []

    for sm in range(num_sms):
        pid_order = list(range(13))
        for i in range(max_instrs):
            ins_row = instructions[sm, i]
            op = int(ins_row[0])
            iters, layer = instr_iters_and_layer(ins_row) if op != 0 else (1, -1)
            if i > 0:
                prev_ins = instructions[sm, i - 1]
                prev_op = int(prev_ins[0])
                prev_iters, _ = instr_iters_and_layer(prev_ins) if prev_op != 0 else (1, -1)
                perm = release_lid_order(prev_op, prev_iters)
                pid_order = [pid_order[lid] for lid in perm]

            if op == 0:
                continue
            if selected_layers is not None and layer not in selected_layers:
                continue

            r = timings[sm, i]
            l_s, l_e, l_ok = _span_or_zero(sm, r, loader_start_slot, loader_end_slot, convert_ts)
            m_s, m_e, m_ok = _span_or_zero(sm, r, launcher_start_slot, launcher_end_slot, convert_ts)
            c_s, c_e, c_ok = _span_or_zero(sm, r, consumer_start_slot, consumer_end_slot, convert_ts)
            s_s, s_e, s_ok = _span_or_zero(sm, r, storer_start_slot, storer_end_slot, convert_ts)
            gw_s, gw_e, _ = _span_or_zero(sm, r, gw_start_slot, gw_end_slot, convert_ts)

            k_s, k_e, k_ok = _span_or_zero(sm, r, DEFAULT_CTRL_START, DEFAULT_SEMS_SETUP, convert_ts)
            k_ifetch = _ts_or_zero(sm, r, DEFAULT_IFETCH_DONE, convert_ts)
            k_page = _ts_or_zero(sm, r, DEFAULT_PAGE_ALLOC_DONE, convert_ts)
            k_retire = _ts_or_zero(sm, r, DEFAULT_CTRL_END, convert_ts)

            gs_s, gs_e, _ = _span_or_zero(sm, r, DEFAULT_AT_GMEM_STORE, DEFAULT_DONE_GMEM_STORE, convert_ts)
            f_load = _ts_or_zero(sm, r, DEFAULT_FIRST_LOAD, convert_ts)
            l_load = _ts_or_zero(sm, r, DEFAULT_LAST_LOAD, convert_ts)
            f_use = _ts_or_zero(sm, r, DEFAULT_FIRST_USE, convert_ts)
            l_use = _ts_or_zero(sm, r, DEFAULT_LAST_USE, convert_ts)
            f_store = _ts_or_zero(sm, r, DEFAULT_FIRST_STORE, convert_ts)
            l_store = _ts_or_zero(sm, r, DEFAULT_LAST_STORE, convert_ts)
            out_rdy = _ts_or_zero(sm, r, DEFAULT_OUTPUT_READY, convert_ts)

            c_min_s, c_max_s, c_min_e, c_max_e = _consumer_warp_envelope(
                sm, r, op, c_s, c_e, c_ok, convert_ts
            )
            op_bytes = _estimate_op_bytes(op, iters, ins_row, seq_len)

            valid_pairs = [
                (v, e)
                for v, e, ok in ((l_s, l_e, l_ok), (m_s, m_e, m_ok), (c_s, c_e, c_ok), (s_s, s_e, s_ok))
                if ok
            ]
            if not valid_pairs:
                fb_s, fb_e, fb_ok = _span_or_zero(sm, r, DEFAULT_CTRL_START, DEFAULT_CTRL_END, convert_ts)
                if not fb_ok:
                    continue
                c_s, c_e = fb_s, fb_e
                c_min_s, c_max_s, c_min_e, c_max_e = fb_s, fb_s, fb_e, fb_e
                valid_pairs = [(fb_s, fb_e)]

            span_pairs = list(valid_pairs)
            if k_ok:
                span_pairs.append((k_s, k_e))
            if c_max_e > c_min_s:
                span_pairs.append((c_min_s, c_max_e))

            pid_hex = "".join(f"{p:x}" for p in pid_order)
            rows.append([
                sm, op, iters, l_s, l_e, c_s, c_e, gw_s, gw_e, s_s, s_e, layer, pid_hex, m_s, m_e,
                k_s, k_e, k_ifetch, k_page, k_retire,
                gs_s, gs_e,
                f_load, l_load, f_use, l_use, f_store, l_store,
                c_min_s, c_max_s, c_min_e, c_max_e,
                op_bytes, out_rdy,
            ])
            op_counts[op] += 1

            lo_t = min(v for v, _ in span_pairs)
            hi_t = max(e for _, e in span_pairs)
            all_starts.append(lo_t)
            all_ends.append(hi_t)
            if lo_t < layer_spans[layer][0]:
                layer_spans[layer][0] = lo_t
            if hi_t > layer_spans[layer][1]:
                layer_spans[layer][1] = hi_t

    if not rows:
        raise ValueError("No valid timed non-noop instructions matched the filter.")

    t_min = min(all_starts)
    t_max = max(all_ends)

    layer_bounds = sorted(
        [[lyr, round(b[0], 2), round(b[1], 2)] for lyr, b in layer_spans.items()],
        key=lambda item: (item[1], item[0]),
    )

    present_ops = []
    for op in sorted(op_counts.keys()):
        name, short_name, css_var = OP_DEFS.get(
            op, (f"Op_{op}", f"Op{op}", "--muted-foreground")
        )
        present_ops.append(
            {
                "op": op,
                "name": name,
                "short": short_name,
                "colorVar": css_var,
                "count": int(op_counts[op]),
            }
        )

    peak_bw_tbs = 8.0 if num_sms == 148 else (3.35 if num_sms == 132 else None)
    peak_bw_label = "B200 8.0 TB/s" if num_sms == 148 else ("H100 3.35 TB/s" if num_sms == 132 else None)
    total_bytes = sum(int(row[32]) for row in rows)
    cost_raw = data.get("cost_per_sm")
    cost_per_sm = [float(x) for x in cost_raw] if cost_raw is not None else None

    return {
        "meta": {
            "title": title or "Megakernel Warp-Level Execution Timeline",
            "defaultView": default_view,
            "numSms": int(num_sms),
            "totalOps": len(rows),
            "unit": unit,
            "clockMhz": clock_mhz,
            "clockSource": clock_source,
            "tMin": round(t_min, 2),
            "tMax": round(t_max, 2),
            "posId": pos_id,
            "seqLen": seq_len,
            "kvBlocks": kv_blocks,
            "seqLenSource": seq_len_source,
            "promptLen": prompt_len,
            "ntok": ntok,
            "layers": [b[0] for b in layer_bounds],
            "peakBwTbs": peak_bw_tbs,
            "peakBwLabel": peak_bw_label,
            "totalBytes": int(total_bytes),
        },
        "ops": present_ops,
        "layerBounds": layer_bounds,
        "costPerSm": cost_per_sm,
        "rows": rows,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>__PAGE_TITLE__</title>
  <style>
    :root {
      --bg: #f8fafc;
      --surface: #ffffff;
      --surface-2: #f1f5f9;
      --border: #cbd5e1;
      --fg: #0f172a;
      --muted: #475569;
      --accent: #0072B2;
      --accent-fg: #ffffff;
      --gwait: #D55E00;
      --gwait-stripe: #FFF7ED;
      --gstore: #0284C7;
      --bw-line: #7C3AED;
      --util-fill: rgba(0, 158, 115, 0.24);
      --gwait-fill: rgba(213, 94, 0, 0.30);
      --op-1: #0072B2; /* RMS_QKV_RoPE: Blue */
      --op-2: #D4B800; /* PartialAttn: Yellow */
      --op-3: #E69F00; /* AttnReduction: Orange-Gold */
      --op-4: #56B4E9; /* O_Proj: Sky Blue */
      --op-5: #009E73; /* RMS_UpGateSiLU: Bluish Green */
      --op-6: #CC79A7; /* DownProj: Reddish Purple */
      --op-7: #332288; /* RMS_LM_Head: Indigo */
      --muted-foreground: #64748b;
      color-scheme: light;
    }

    @media (prefers-color-scheme: dark) {
      :root:not([data-theme="light"]) {
        --bg: #0b1120;
        --surface: #111827;
        --surface-2: #1e293b;
        --border: #334155;
        --fg: #f1f5f9;
        --muted: #94a3b8;
        --accent: #4DA6E0;
        --accent-fg: #0b1120;
        --gwait: #FF6E26;
        --gwait-stripe: #1C0D04;
        --gstore: #38BDF8;
        --bw-line: #A78BFA;
        --util-fill: rgba(38, 184, 141, 0.28);
        --gwait-fill: rgba(255, 110, 38, 0.34);
        --op-1: #4DA6E0;
        --op-2: #F0E442;
        --op-3: #F5B731;
        --op-4: #7CC9F5;
        --op-5: #26B88D;
        --op-6: #DE92BD;
        --op-7: #8E7CE6;
        --muted-foreground: #94a3b8;
        color-scheme: dark;
      }
    }

    :root[data-theme="dark"] {
      --bg: #0b1120;
      --surface: #111827;
      --surface-2: #1e293b;
      --border: #334155;
      --fg: #f1f5f9;
      --muted: #94a3b8;
      --accent: #4DA6E0;
      --accent-fg: #0b1120;
      --gwait: #FF6E26;
      --gwait-stripe: #1C0D04;
      --gstore: #38BDF8;
      --bw-line: #A78BFA;
      --util-fill: rgba(38, 184, 141, 0.28);
      --gwait-fill: rgba(255, 110, 38, 0.34);
      --op-1: #4DA6E0;
      --op-2: #F0E442;
      --op-3: #F5B731;
      --op-4: #7CC9F5;
      --op-5: #26B88D;
      --op-6: #DE92BD;
      --op-7: #8E7CE6;
      --muted-foreground: #94a3b8;
      color-scheme: dark;
    }

    *, *::before, *::after { box-sizing: border-box; }
    html, body { height: 100%; margin: 0; }
    body {
      background: var(--bg);
      color: var(--fg);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 13px;
      display: flex;
      flex-direction: column;
      overflow: hidden;
      -webkit-font-smoothing: antialiased;
    }

    .topbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 8px 14px;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      flex-shrink: 0;
    }
    .title-group { display: flex; flex-wrap: wrap; align-items: center; gap: 7px; min-width: 0; }
    .title { font-size: 15px; font-weight: 700; letter-spacing: -0.01em; margin: 0; }
    .badge {
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
      background: var(--surface-2);
      border: 1px solid var(--border);
      color: var(--muted);
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }
    .badge-btn {
      cursor: pointer;
      color: var(--fg);
      transition: border-color 0.12s ease;
    }
    .badge-btn:hover { border-color: var(--accent); }

    .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 5px; }
    .btn {
      padding: 4px 9px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--fg);
      cursor: pointer;
      user-select: none;
      line-height: 1.2;
    }
    .btn:hover { border-color: var(--fg); }
    .btn-active {
      background: var(--accent);
      color: var(--accent-fg);
      border-color: var(--accent);
    }

    .opbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
      padding: 6px 14px;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      flex-shrink: 0;
    }
    .opbar-label { font-size: 11px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; margin-right: 2px; }
    .sep { width: 1px; height: 18px; background: var(--border); margin: 0 4px; flex-shrink: 0; }

    .op-chip {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 3px 9px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--fg);
      cursor: pointer;
      user-select: none;
      transition: opacity 0.12s ease, border-color 0.12s ease;
    }
    .op-chip:hover { border-color: var(--fg); }
    .op-chip.is-off {
      opacity: 0.42;
      background: transparent;
      color: var(--muted);
    }
    .op-chip.is-solo {
      border-color: var(--accent);
      box-shadow: 0 0 0 1px var(--accent) inset;
    }
    .swatch {
      width: 11px;
      height: 11px;
      border-radius: 2px;
      flex-shrink: 0;
      display: inline-block;
    }
    .swatch-gwait {
      width: 14px;
      height: 11px;
      border-radius: 2px;
      flex-shrink: 0;
      display: inline-block;
      background: repeating-linear-gradient(
        -45deg,
        var(--gwait) 0px,
        var(--gwait) 3px,
        var(--gwait-stripe) 3px,
        var(--gwait-stripe) 5.5px
      );
      border: 1px solid var(--gwait);
    }
    .legend-chip {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-size: 11px;
      color: var(--muted);
      padding: 2px 6px;
      border-radius: 4px;
      background: var(--surface-2);
      border: 1px solid var(--border);
    }
    .op-count { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; color: var(--muted); font-weight: 500; }

    .right-toggles {
      display: inline-flex;
      align-items: center;
      gap: 10px;
      margin-left: auto;
      flex-wrap: wrap;
    }
    .toggle-inline {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-size: 12px;
      color: var(--muted);
      cursor: pointer;
      user-select: none;
    }

    .minimap-wrap {
      height: 40px;
      background: var(--bg);
      border-bottom: 1px solid var(--border);
      flex-shrink: 0;
      position: relative;
    }
    #minimap { width: 100%; height: 100%; display: block; cursor: pointer; }

    .workspace {
      flex: 1;
      min-height: 0;
      display: flex;
      flex-direction: row;
      overflow: hidden;
    }
    .viz-col {
      flex: 1;
      min-width: 0;
      min-height: 0;
      display: flex;
      flex-direction: column;
    }

    .metrics-wrap {
      height: 68px;
      background: var(--bg);
      border-bottom: 1px solid var(--border);
      flex-shrink: 0;
      position: relative;
    }
    .metrics-wrap.is-hidden { display: none; }
    #metrics { width: 100%; height: 100%; display: block; cursor: crosshair; }
    #metrics-overlay {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
    }

    .main-wrap {
      flex: 1;
      min-height: 0;
      position: relative;
      background: var(--bg);
    }
    #timeline { width: 100%; height: 100%; display: block; cursor: grab; }
    #timeline.mode-box { cursor: crosshair; }
    #timeline.mode-measure { cursor: col-resize; }
    #timeline.dragging { cursor: grabbing; }
    #overlay {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
    }

    .drawer {
      width: 365px;
      flex-shrink: 0;
      border-left: 1px solid var(--border);
      background: var(--surface);
      overflow-y: auto;
      display: none;
      padding: 10px 12px;
      font-size: 12px;
    }
    .drawer.is-open { display: block; }
    .drawer-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      padding-bottom: 8px;
      margin-bottom: 8px;
      border-bottom: 1px solid var(--border);
    }
    .drawer-title { font-size: 13px; font-weight: 700; margin: 0; }
    .seg-group {
      display: inline-flex;
      border: 1px solid var(--border);
      border-radius: 6px;
      overflow: hidden;
    }
    .seg-btn {
      border: none;
      background: var(--surface-2);
      color: var(--muted);
      font-size: 11px;
      font-weight: 600;
      padding: 3px 8px;
      cursor: pointer;
    }
    .seg-btn.is-active {
      background: var(--accent);
      color: var(--accent-fg);
    }
    .drawer-sec { margin-bottom: 12px; }
    .drawer-sec-title {
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
      margin: 0 0 6px 0;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 6px;
    }
    .kpi-card {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 8px;
    }
    .kpi-val {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 13px;
      font-weight: 700;
      color: var(--fg);
      font-variant-numeric: tabular-nums;
    }
    .kpi-lbl {
      font-size: 10px;
      color: var(--muted);
      margin-top: 1px;
    }
    .stats-table {
      width: 100%;
      border-collapse: collapse;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 11px;
      font-variant-numeric: tabular-nums;
    }
    .stats-table th {
      text-align: right;
      font-weight: 700;
      color: var(--muted);
      padding: 3px 4px;
      border-bottom: 1px solid var(--border);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 10px;
      text-transform: uppercase;
    }
    .stats-table th:first-child, .stats-table td:first-child { text-align: left; }
    .stats-table td {
      text-align: right;
      padding: 4px 4px;
      border-bottom: 1px solid var(--surface-2);
      white-space: nowrap;
    }
    .stats-row-click { cursor: pointer; }
    .stats-row-click:hover { background: var(--surface-2); }
    .mini-bar-wrap {
      width: 48px;
      height: 6px;
      background: var(--surface-2);
      border-radius: 3px;
      overflow: hidden;
      display: inline-block;
      vertical-align: middle;
    }
    .mini-bar { height: 100%; border-radius: 3px; }

    .statusbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 6px 14px;
      background: var(--surface);
      border-top: 1px solid var(--border);
      font-size: 12px;
      font-variant-numeric: tabular-nums;
      flex-shrink: 0;
      min-height: 36px;
      max-height: 112px;
      overflow-y: auto;
    }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
    .hint { color: var(--muted); font-size: 11px; }
    .pin-pill {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 1px 6px;
      border-radius: 4px;
      font-size: 11px;
      font-weight: 700;
      background: var(--accent);
      color: var(--accent-fg);
      margin-right: 6px;
    }
    .pin-close {
      background: none;
      border: none;
      color: inherit;
      font-weight: 700;
      cursor: pointer;
      padding: 0 2px;
      font-size: 12px;
      line-height: 1;
    }
    .page-strip {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 4px;
      margin-top: 3px;
    }
    .pg-pill {
      display: inline-flex;
      align-items: center;
      padding: 1px 5px;
      border-radius: 4px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 11px;
      line-height: 1.3;
      border: 1px solid var(--border);
    }
    .pg-pill.is-used {
      font-weight: 700;
      color: var(--fg);
      background: var(--surface-2);
    }
    .pg-pill.is-free {
      color: var(--muted);
      border-style: dashed;
      opacity: 0.55;
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="title-group">
      <h1 class="title" id="doc-title"></h1>
      <span class="badge" id="meta-badges"></span>
      <span class="badge" id="view-badge"></span>
      <button type="button" class="badge badge-btn" id="kpi-badge" title="Click to toggle Breakdown Stats drawer"></button>
    </div>
    <div class="controls">
      <button class="btn" id="btn-view" title="Switch between 5-lane Warp view (K/L/M/C/S) and 1-lane SM view"></button>
      <button class="btn" id="btn-zoom-in" title="Zoom in time (+)">Zoom +</button>
      <button class="btn" id="btn-zoom-out" title="Zoom out time (-)">Zoom −</button>
      <button class="btn" id="btn-sm-in" title="Zoom in SMs (fewer rows)">SM +</button>
      <button class="btn" id="btn-sm-out" title="Zoom out SMs (more rows)">SM −</button>
      <button class="btn" id="btn-box" title="Toggle Drag Pan vs. Rubber-band Box Zoom (or Shift+Drag)">Drag: Pan</button>
      <button class="btn" id="btn-measure" title="Toggle Delta-T Caliper Ruler (or Alt+Drag)">Measure</button>
      <button class="btn btn-active" id="btn-metrics" title="Toggle Utilization &amp; HBM Bandwidth strip">Metrics</button>
      <button class="btn" id="btn-drawer" title="Toggle Breakdown Stats drawer">Stats</button>
      <button class="btn" id="btn-reset" title="Reset X &amp; Y zoom (0 / r)">Reset</button>
      <button class="btn" id="btn-theme" title="Toggle Light / Dark theme">Theme</button>
    </div>
  </header>

  <div class="opbar" id="opbar">
    <span class="opbar-label">Operators:</span>
    <div id="op-chips" style="display:flex; flex-wrap:wrap; align-items:center; gap:5px;"></div>
    <button class="btn" id="btn-ops-all" style="padding:3px 8px;">All</button>
    <button class="btn" id="btn-ops-none" style="padding:3px 8px;">Clear</button>
    <div id="lane-group" style="display:flex; flex-wrap:wrap; align-items:center; gap:5px;">
      <span class="sep"></span>
      <span class="opbar-label">Warps:</span>
      <div id="lane-chips" style="display:flex; flex-wrap:wrap; align-items:center; gap:5px;"></div>
    </div>
    <div class="right-toggles">
      <span id="subphase-legend" style="display:inline-flex; align-items:center; gap:5px;">
        <span class="legend-chip" title="Local wait / setup (Loader page-wait, Consumer pre-use, Storer wait-out)"><span class="swatch" style="background:var(--muted); opacity:0.45;"></span>wait/setup</span>
        <span class="legend-chip" title="Global atomic/store wait (slots 46-47)"><span class="swatch" style="background:var(--gstore)"></span>gstore</span>
      </span>
      <label class="toggle-inline" title="Show 3-state pipeline sub-phases (wait/setup, gwait, active, gstore)">
        <input type="checkbox" id="chk-subphases" checked />
        <span>Sub-phases</span>
      </label>
      <label class="toggle-inline" title="Show toggled-off operators faintly at 6% opacity for context">
        <input type="checkbox" id="chk-ghost" />
        <span>Ghost hidden</span>
      </label>
    </div>
  </div>

  <div class="minimap-wrap" title="Click/drag to pan time · Double-click a layer band to zoom to it">
    <canvas id="minimap"></canvas>
  </div>

  <div class="workspace">
    <div class="viz-col">
      <div class="metrics-wrap" id="metrics-wrap">
        <canvas id="metrics"></canvas>
        <canvas id="metrics-overlay"></canvas>
      </div>
      <div class="main-wrap">
        <canvas id="timeline"></canvas>
        <canvas id="overlay"></canvas>
      </div>
    </div>

    <aside class="drawer" id="drawer">
      <div class="drawer-head">
        <h2 class="drawer-title">Profiler Breakdown</h2>
        <div class="seg-group">
          <button type="button" class="seg-btn is-active" id="seg-scope-view">Current View</button>
          <button type="button" class="seg-btn" id="seg-scope-full">Full Trace</button>
        </div>
      </div>
      <div id="drawer-body"></div>
    </aside>
  </div>

  <footer class="statusbar">
    <div id="inspector">Hover any bar to inspect · Click to pin · Alt+Drag to measure Δt · Double-click minimap layer to zoom</div>
    <div class="hint">Wheel: Zoom Time · Ctrl/Alt+Wheel: Zoom SMs · Shift+Drag: Box Zoom · Alt+Drag: Δt Caliper · Esc: Clear Pin/Ruler · Keys: +/-/Arrows/0</div>
  </footer>

  <script>
    const DATA = __DATA_JSON__;

    // Row field indices (34 elements per row)
    const R_SM = 0, R_OP = 1, R_ITERS = 2,
      R_LS = 3, R_LE = 4, R_CS = 5, R_CE = 6, R_GWS = 7, R_GWE = 8,
      R_SS = 9, R_SE = 10, R_LYR = 11, R_PID = 12, R_MS = 13, R_ME = 14,
      R_KS = 15, R_KE = 16, R_KIF = 17, R_KPG = 18, R_KRET = 19,
      R_GSS = 20, R_GSE = 21,
      R_FL = 22, R_LL = 23, R_FU = 24, R_LU = 25, R_FS = 26, R_LS_T = 27,
      R_CMINS = 28, R_CMAXS = 29, R_CMINE = 30, R_CMAXE = 31,
      R_BYTES = 32, R_OUTRDY = 33;

    function cssVar(name) {
      return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#888";
    }

    const META = DATA.meta;
    const UNIT = META.unit || "µs";
    const NUM_SMS = META.numSms;
    const T_FULL_MIN = META.tMin;
    const T_FULL_MAX = META.tMax;
    const T_FULL_PAD = Math.max(1.0, (T_FULL_MAX - T_FULL_MIN) * 0.01);
    const BASE_T_MIN = Math.max(0, T_FULL_MIN - T_FULL_PAD);
    const BASE_T_MAX = T_FULL_MAX + T_FULL_PAD;

    const ALL_LANES = [
      { key: "K", name: "Ctrl (1w)", shortName: "Controller", weight: 0.75 },
      { key: "L", name: "Loader (1w)", shortName: "Loader", weight: 1.0 },
      { key: "M", name: "Launcher (1w)", shortName: "Launcher", weight: 0.85 },
      { key: "C", name: "Consumer (16w)", shortName: "Consumer", weight: 2.6 },
      { key: "S", name: "Storer (1w)", shortName: "Storer", weight: 1.0 }
    ];
    const gwaitLaneForOp = (op) => (op === 2 || op === 3) ? "M" : "C";

    function computeLaneLayout(lanes, rowH) {
      const totalW = lanes.reduce((acc, l) => acc + (l.weight || 1), 0) || 1;
      let accW = 0;
      return lanes.map((l) => {
        const w = l.weight || 1;
        const yRel = accW / totalW;
        const hRel = w / totalW;
        accW += w;
        const yOff = yRel * rowH;
        const h = hRel * rowH;
        const barH = Math.max(0.9, h - (h >= 7 ? 1.8 : (h >= 3 ? 0.5 : 0.2)));
        return { ...l, yRel, hRel, yOff, h, barH };
      });
    }

    const hasSeqLen = META.seqLen !== null && META.seqLen !== undefined;
    const hasPosId = META.posId !== null && META.posId !== undefined;
    const seqBadgeStr = hasSeqLen
      ? ` · seq_len=${META.seqLen} (pos=${META.posId}, ${META.kvBlocks} KV blk${META.kvBlocks === 1 ? "" : "s"})`
      : (hasPosId ? ` · pos=${META.posId}` : " · seq_len=unknown");
    const metaBadgesEl = document.getElementById("meta-badges");
    document.getElementById("doc-title").textContent = META.title;
    metaBadgesEl.textContent =
      `${NUM_SMS} SMs · ${META.totalOps.toLocaleString()} ops · ${META.layers.length} groups` +
      (META.clockMhz ? ` · ${META.clockMhz} MHz (${META.clockSource})` : ` · ${META.clockSource}`) +
      seqBadgeStr +
      (META.totalBytes ? ` · ${(META.totalBytes / 1e9).toFixed(2)} GB` : "");
    if (hasSeqLen || hasPosId) {
      const seqTipParts = [];
      if (hasSeqLen) seqTipParts.push(`seq_len=${META.seqLen}`);
      if (hasPosId) seqTipParts.push(`pos_id=${META.posId}`);
      if (META.kvBlocks !== null && META.kvBlocks !== undefined) seqTipParts.push(`kv_blocks=${META.kvBlocks}`);
      if (META.promptLen !== null && META.promptLen !== undefined && META.ntok !== null && META.ntok !== undefined) {
        seqTipParts.push(`prompt_len=${META.promptLen} + ntok=${META.ntok}`);
      }
      if (META.seqLenSource) seqTipParts.push(`source=${META.seqLenSource}`);
      metaBadgesEl.title = seqTipParts.join(" · ");
    }

    const OP_META = {};
    const bySm = Array.from({ length: NUM_SMS }, () => []);
    DATA.ops.forEach((o) => { OP_META[o.op] = o; });
    DATA.rows.forEach((r) => {
      if (r[R_SM] >= 0 && r[R_SM] < NUM_SMS) bySm[r[R_SM]].push(r);
    });

    function consumerSpan(r) {
      const s = r[R_CS] > 0 ? r[R_CS] : r[R_CMINS];
      const e = r[R_CMAXE] > 0 ? r[R_CMAXE] : r[R_CE];
      return [s, e];
    }

    function rowBounds(r) {
      let lo = Infinity, hi = -Infinity;
      const check = (a, b) => { if (b > a) { if (a < lo) lo = a; if (b > hi) hi = b; } };
      check(r[R_KS], r[R_KE]);
      check(r[R_LS], r[R_LE]);
      check(r[R_MS], r[R_ME]);
      const [cS, cE] = consumerSpan(r);
      check(cS, cE);
      check(r[R_SS], r[R_SE]);
      return lo < hi ? [lo, hi] : [0, 0];
    }

    function rowSmSpan(r) {
      let lo = Infinity, hi = -Infinity;
      const check = (a, b) => { if (b > a) { if (a < lo) lo = a; if (b > hi) hi = b; } };
      check(r[R_LS], r[R_LE]);
      check(r[R_MS], r[R_ME]);
      const [cS, cE] = consumerSpan(r);
      check(cS, cE);
      check(r[R_SS], r[R_SE]);
      if (lo < hi) return [lo, hi];
      return rowBounds(r);
    }

    for (let sm = 0; sm < NUM_SMS; sm++) {
      bySm[sm].sort((a, b) => rowBounds(a)[0] - rowBounds(b)[0]);
    }

    // Theme & pattern cache (avoids per-frame getComputedStyle & pattern allocation)
    const THEME = { opColors: {} };
    const _patCanvas = document.createElement("canvas");
    _patCanvas.width = 8;
    _patCanvas.height = 8;
    const _patCtx = _patCanvas.getContext("2d");

    function makePattern(baseCol, stripeCol, flipDiag) {
      const tile = document.createElement("canvas");
      tile.width = 8;
      tile.height = 8;
      const tctx = tile.getContext("2d");
      if (baseCol) {
        tctx.fillStyle = baseCol;
        tctx.fillRect(0, 0, 8, 8);
      }
      tctx.strokeStyle = stripeCol;
      tctx.lineWidth = baseCol ? 2.6 : 1.6;
      tctx.beginPath();
      if (flipDiag) {
        tctx.moveTo(-2, 2); tctx.lineTo(6, 10);
        tctx.moveTo(0, 0); tctx.lineTo(8, 8);
        tctx.moveTo(2, -2); tctx.lineTo(10, 6);
      } else {
        tctx.moveTo(-2, 6); tctx.lineTo(6, -2);
        tctx.moveTo(0, 8); tctx.lineTo(8, 0);
        tctx.moveTo(2, 10); tctx.lineTo(10, 2);
      }
      tctx.stroke();
      return _patCtx.createPattern(tile, "repeat");
    }

    function refreshTheme() {
      THEME.bg = cssVar("--bg");
      THEME.surface = cssVar("--surface");
      THEME.surf2 = cssVar("--surface-2");
      THEME.border = cssVar("--border");
      THEME.fg = cssVar("--fg");
      THEME.muted = cssVar("--muted");
      THEME.accent = cssVar("--accent");
      THEME.accentFg = cssVar("--accent-fg");
      THEME.gwait = cssVar("--gwait");
      THEME.gwaitStripe = cssVar("--gwait-stripe");
      THEME.gstore = cssVar("--gstore");
      THEME.bwLine = cssVar("--bw-line");
      THEME.utilFill = cssVar("--util-fill");
      THEME.gwaitFill = cssVar("--gwait-fill");
      THEME.opColors = {};
      DATA.ops.forEach((o) => { THEME.opColors[o.op] = cssVar(o.colorVar); });
      THEME.gwaitPattern = makePattern(THEME.gwait, THEME.gwaitStripe, false);
    }

    // State
    let viewMode = META.defaultView === "sm" ? "sm" : "warp";
    let visibleOps = new Set(DATA.ops.map((o) => o.op));
    let visibleGwait = true;
    // Launcher (M) enabled by default so PartialAttention / AttnReduction gwait stalls are visible
    let visibleLanes = new Set(["L", "M", "C", "S"]);
    let ghostHidden = false;
    let showSubphases = true;
    let showMetrics = true;
    let drawerOpen = false;
    let drawerScope = "view";
    let dragMode = "pan"; // "pan" | "box" | "measure"

    let tViewMin = BASE_T_MIN;
    let tViewMax = BASE_T_MAX;
    let smViewMin = 0;
    let smViewMax = NUM_SMS;

    let hoverSm = null;
    let hoverLane = null;
    let hoverRow = null;
    let hoverTime = null;
    let pinnedRow = null;
    let pinnedLane = null;
    let measureRange = null; // { t0, t1 }
    let dragState = null;

    function activeLaneList() {
      return ALL_LANES.filter((l) => visibleLanes.has(l.key));
    }

    function fmtNum(v, span) {
      if (span < 2) return v.toFixed(2);
      if (span < 25) return v.toFixed(1);
      return v.toFixed(0);
    }

    function layerLabel(lyr) {
      return lyr === -1 ? "LM_Head" : `Layer ${lyr}`;
    }

    function layerShort(lyr) {
      return lyr === -1 ? "LM" : `L${lyr}`;
    }

    function clampView() {
      const minTSpan = UNIT === "µs" ? 0.4 : 200;
      const fullSpan = BASE_T_MAX - BASE_T_MIN;
      let tSpan = Math.max(minTSpan, Math.min(fullSpan, tViewMax - tViewMin));
      if (tViewMin < BASE_T_MIN) {
        tViewMin = BASE_T_MIN;
        tViewMax = Math.min(BASE_T_MAX, tViewMin + tSpan);
      }
      if (tViewMax > BASE_T_MAX) {
        tViewMax = BASE_T_MAX;
        tViewMin = Math.max(BASE_T_MIN, tViewMax - tSpan);
      }

      const minSmSpan = Math.min(NUM_SMS, viewMode === "warp" ? 4 : 6);
      let smSpan = Math.max(minSmSpan, Math.min(NUM_SMS, smViewMax - smViewMin));
      if (smViewMin < 0) {
        smViewMin = 0;
        smViewMax = Math.min(NUM_SMS, smSpan);
      }
      if (smViewMax > NUM_SMS) {
        smViewMax = NUM_SMS;
        smViewMin = Math.max(0, NUM_SMS - smSpan);
      }
    }

    function updateViewBadge() {
      const s0 = Math.max(0, Math.floor(smViewMin));
      const s1 = Math.min(NUM_SMS - 1, Math.ceil(smViewMax) - 1);
      document.getElementById("view-badge").textContent =
        `View: ${tViewMin.toFixed(1)} → ${tViewMax.toFixed(1)} ${UNIT} · SM ${s0}–${s1}`;
      const viewBtn = document.getElementById("btn-view");
      viewBtn.textContent = viewMode === "warp" ? "View: Warp (K/L/M/C/S)" : "View: SM (1-lane)";
      viewBtn.className = viewMode === "warp" ? "btn btn-active" : "btn";
    }

    function syncDragButtons() {
      const boxBtn = document.getElementById("btn-box");
      const msrBtn = document.getElementById("btn-measure");
      const tl = document.getElementById("timeline");
      boxBtn.textContent = dragMode === "box" ? "Drag: Box Zoom" : "Drag: Pan";
      boxBtn.className = dragMode === "box" ? "btn btn-active" : "btn";
      msrBtn.className = dragMode === "measure" ? "btn btn-active" : "btn";
      tl.classList.toggle("mode-box", dragMode === "box");
      tl.classList.toggle("mode-measure", dragMode === "measure");
    }

    // --- Clickable Operator & Warp-Lane Pills ---
    function renderOpChips() {
      const container = document.getElementById("op-chips");
      const allSelected = visibleOps.size === DATA.ops.length && visibleGwait;
      const gwaitSolo = visibleOps.size === 0 && visibleGwait;

      const opHtml = DATA.ops.map((o) => {
        const active = visibleOps.has(o.op);
        const solo = active && visibleOps.size === 1 && !allSelected;
        return `
          <button type="button" class="op-chip ${active ? "" : "is-off"} ${solo ? "is-solo" : ""}"
                  data-op="${o.op}" title="Click to toggle ${o.name} · Double-click to solo">
            <span class="swatch" style="background: var(${o.colorVar})"></span>
            <span>${o.name}</span>
            <span class="op-count">${o.count.toLocaleString()}</span>
          </button>
        `;
      }).join("");

      const gwaitHtml = `
        <button type="button" class="op-chip ${visibleGwait ? "" : "is-off"} ${gwaitSolo ? "is-solo" : ""}"
                id="chip-gwait" title="Click to toggle dashed gwait stalls · Double-click to solo gwait stalls only">
          <span class="swatch-gwait"></span>
          <span>gwait Stall (Dashed)</span>
        </button>
      `;
      container.innerHTML = opHtml + gwaitHtml;

      container.querySelectorAll("button[data-op]").forEach((btn) => {
        const op = Number(btn.dataset.op);
        btn.addEventListener("click", () => {
          if (visibleOps.has(op)) visibleOps.delete(op);
          else visibleOps.add(op);
          renderOpChips();
          scheduleDrawMain();
        });
        btn.addEventListener("dblclick", (e) => {
          e.preventDefault();
          if (visibleOps.size === 1 && visibleOps.has(op)) {
            visibleOps = new Set(DATA.ops.map((o) => o.op));
            visibleGwait = true;
          } else {
            visibleOps = new Set([op]);
          }
          renderOpChips();
          scheduleDrawMain();
        });
      });

      const gwBtn = document.getElementById("chip-gwait");
      gwBtn.addEventListener("click", () => {
        visibleGwait = !visibleGwait;
        renderOpChips();
        scheduleDrawMain();
      });
      gwBtn.addEventListener("dblclick", (e) => {
        e.preventDefault();
        if (visibleOps.size === 0 && visibleGwait) {
          visibleOps = new Set(DATA.ops.map((o) => o.op));
          visibleGwait = true;
        } else {
          visibleOps = new Set();
          visibleGwait = true;
        }
        renderOpChips();
        scheduleDrawMain();
      });

      renderLaneChips();
    }

    function renderLaneChips() {
      const group = document.getElementById("lane-group");
      group.style.display = viewMode === "warp" ? "flex" : "none";
      const container = document.getElementById("lane-chips");
      const allLanesOn = visibleLanes.size === ALL_LANES.length;
      container.innerHTML = ALL_LANES.map((l) => {
        const active = visibleLanes.has(l.key);
        const solo = active && visibleLanes.size === 1 && !allLanesOn;
        return `
          <button type="button" class="op-chip ${active ? "" : "is-off"} ${solo ? "is-solo" : ""}"
                  data-lane="${l.key}" title="Click to toggle ${l.shortName} warp · Double-click to solo">
            <span>${l.name}</span>
          </button>
        `;
      }).join("");

      container.querySelectorAll("button[data-lane]").forEach((btn) => {
        const lane = btn.dataset.lane;
        btn.addEventListener("click", () => {
          if (visibleLanes.has(lane)) visibleLanes.delete(lane);
          else visibleLanes.add(lane);
          renderLaneChips();
          scheduleDrawMain();
        });
        btn.addEventListener("dblclick", (e) => {
          e.preventDefault();
          if (visibleLanes.size === 1 && visibleLanes.has(lane)) {
            visibleLanes = new Set(["L", "M", "C", "S"]);
          } else {
            visibleLanes = new Set([lane]);
          }
          renderLaneChips();
          scheduleDrawMain();
        });
      });
    }

    // --- Minimap ---
    function drawMinimap() {
      const canvas = document.getElementById("minimap");
      const wrap = canvas.parentElement;
      const cssW = Math.max(300, wrap.clientWidth);
      const cssH = Math.max(32, wrap.clientHeight);
      const dpr = window.devicePixelRatio || 1;
      if (canvas.width !== Math.floor(cssW * dpr) || canvas.height !== Math.floor(cssH * dpr)) {
        canvas.width = Math.floor(cssW * dpr);
        canvas.height = Math.floor(cssH * dpr);
      }
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      ctx.fillStyle = THEME.bg;
      ctx.fillRect(0, 0, cssW, cssH);

      const mainMeta = document.getElementById("timeline")._meta;
      const padL = mainMeta ? mainMeta.padL : 64;
      const padR = 14;
      const plotW = Math.max(10, cssW - padL - padR);
      const xOf = (t) => padL + ((t - BASE_T_MIN) / (BASE_T_MAX - BASE_T_MIN)) * plotW;

      ctx.font = "10px sans-serif";
      ctx.textBaseline = "middle";
      let lastLblX = -Infinity;
      DATA.layerBounds.forEach(([lyr, t0, t1], idx) => {
        const x0 = xOf(t0);
        const x1 = xOf(t1);
        ctx.fillStyle = idx % 2 === 0 ? THEME.surf2 : THEME.bg;
        ctx.fillRect(x0, 4, Math.max(1, x1 - x0), cssH - 8);
        ctx.strokeStyle = THEME.border;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(Math.round(x1) + 0.5, 4);
        ctx.lineTo(Math.round(x1) + 0.5, cssH - 4);
        ctx.stroke();

        const cx = (x0 + x1) / 2;
        if (cx - lastLblX >= 22) {
          ctx.fillStyle = THEME.muted;
          ctx.textAlign = "center";
          ctx.fillText(layerShort(lyr), cx, cssH / 2);
          lastLblX = cx;
        }
      });

      const vx0 = xOf(tViewMin);
      const vx1 = xOf(tViewMax);
      ctx.fillStyle = THEME.fg;
      ctx.globalAlpha = 0.08;
      if (vx0 > padL) ctx.fillRect(padL, 2, vx0 - padL, cssH - 4);
      if (vx1 < padL + plotW) ctx.fillRect(vx1, 2, padL + plotW - vx1, cssH - 4);
      ctx.globalAlpha = 1.0;

      ctx.strokeStyle = THEME.accent;
      ctx.lineWidth = 2;
      ctx.strokeRect(vx0, 2, Math.max(4, vx1 - vx0), cssH - 4);

      ctx.fillStyle = THEME.muted;
      ctx.textAlign = "right";
      ctx.fillText("Overview", padL - 6, cssH / 2);

      canvas._meta = { padL, plotW };
    }

    function niceTickStep(span, targetTicks) {
      const raw = span / Math.max(2, targetTicks);
      const pow = Math.pow(10, Math.floor(Math.log10(raw)));
      const norm = raw / pow;
      let mult = 1;
      if (norm > 5) mult = 10;
      else if (norm > 2) mult = 5;
      else if (norm > 1) mult = 2;
      return mult * pow;
    }

    function drawBarLabel(ctx, txt, x0, x1, y, barH, padL, plotW) {
      const visX0 = Math.max(padL, x0);
      const visX1 = Math.min(padL + plotW, x1);
      if (visX1 - visX0 >= 42) {
        ctx.globalAlpha = 0.95;
        ctx.fillStyle = THEME.fg;
        ctx.fillText(txt, (visX0 + visX1) / 2, y + barH / 2);
      }
    }

    function drawGwaitSeg(ctx, xg0, xg1, y, barH, gwOn, gwaitSoloMode) {
      const gwAlpha = gwOn ? 1.0 : (ghostHidden ? 0.06 : 0);
      if (gwAlpha <= 0) return;
      const gwW = Math.max(1.2, xg1 - xg0);
      ctx.globalAlpha = gwAlpha;
      ctx.fillStyle = THEME.gwaitPattern;
      ctx.fillRect(xg0, y, gwW, barH);
      if ((gwaitSoloMode || barH >= 6.5) && gwW >= 2) {
        ctx.strokeStyle = THEME.gwait;
        ctx.lineWidth = 0.75;
        ctx.strokeRect(xg0, y, gwW, barH);
      }
    }

    function drawSubphaseConsumer(ctx, xOf, y, barH, r, col, opOn, gwOn, gwaitSoloMode, txt, showText, padL, plotW) {
      const [barS, barE] = consumerSpan(r);
      if (barE <= barS) return;

      const gwS = r[R_GWS], gwE = r[R_GWE];
      const hasGw = gwaitLaneForOp(r[R_OP]) === "C" && gwE > gwS && gwS >= barS && gwE <= barE + 0.05;
      const fUse = r[R_FU];
      const opAlpha = opOn ? 0.95 : (ghostHidden ? 0.06 : 0);

      const x0 = xOf(barS);
      const x1 = xOf(barE);
      const fullW = Math.max(1, x1 - x0);

      if (!showSubphases) {
        if (hasGw) {
          const xg0 = xOf(gwS), xg1 = xOf(gwE);
          if (opAlpha > 0) {
            ctx.globalAlpha = opAlpha;
            ctx.fillStyle = col;
            if (xg0 > x0) ctx.fillRect(x0, y, Math.max(1, xg0 - x0), barH);
            if (x1 > xg1) ctx.fillRect(xg1, y, Math.max(1, x1 - xg1), barH);
          }
          drawGwaitSeg(ctx, xg0, xg1, y, barH, gwOn, gwaitSoloMode);
        } else if (opAlpha > 0) {
          ctx.globalAlpha = opAlpha;
          ctx.fillStyle = col;
          ctx.fillRect(x0, y, fullW, barH);
        }
        if (showText && opOn && fullW >= 42) {
          drawBarLabel(ctx, txt, x0, x1, y, barH, padL, plotW);
        }
        return;
      }

      // 3-state Consumer rendering: [gwait] [setup / wait] [compute]
      if (opAlpha > 0) {
        ctx.fillStyle = col;
        const setupAlpha = opOn ? 0.45 : 0.06;
        let curT = barS;
        if (hasGw) {
          if (gwS > curT) {
            ctx.globalAlpha = setupAlpha;
            const xGwS = xOf(gwS);
            ctx.fillRect(xOf(curT), y, Math.max(1, xGwS - xOf(curT)), barH);
          }
          curT = Math.min(barE, gwE);
        }

        const hasSetup = fUse > curT && fUse < barE;
        if (hasSetup) {
          ctx.globalAlpha = setupAlpha;
          const xCur = xOf(curT), xFu = xOf(fUse);
          ctx.fillRect(xCur, y, Math.max(1, xFu - xCur), barH);
          curT = fUse;
        }

        if (barE > curT) {
          ctx.globalAlpha = opAlpha;
          const xCur = xOf(curT);
          ctx.fillRect(xCur, y, Math.max(1, x1 - xCur), barH);
        }

        // Crisp tick at fUse
        if (hasSetup && opOn && fullW >= 10 && barH >= 4) {
          ctx.globalAlpha = 0.7;
          ctx.fillStyle = THEME.bg;
          ctx.fillRect(Math.round(xOf(fUse)), y, 1, barH);
          ctx.fillStyle = col;
        }
      }

      if (hasGw) {
        drawGwaitSeg(ctx, xOf(gwS), xOf(gwE), y, barH, gwOn, gwaitSoloMode);
      }

      if (showText && opOn && fullW >= 42) {
        drawBarLabel(ctx, txt, x0, x1, y, barH, padL, plotW);
      }
    }

    function drawSimpleWithGw(ctx, xOf, y, barH, sVal, eVal, gwS, gwE, col, opOn, gwOn, gwaitSoloMode, txt, showText, padL, plotW, gsS, gsE) {
      const x0 = xOf(sVal), x1 = xOf(eVal);
      const fullW = Math.max(1, x1 - x0);
      const hasGw = gwE > gwS && gwS >= sVal && gwE <= eVal + 0.05;
      const opAlpha = opOn ? 0.94 : (ghostHidden ? 0.06 : 0);

      if (hasGw) {
        const xg0 = xOf(gwS), xg1 = xOf(gwE);
        if (opAlpha > 0) {
          ctx.globalAlpha = opAlpha;
          ctx.fillStyle = col;
          if (xg0 > x0) ctx.fillRect(x0, y, Math.max(1, xg0 - x0), barH);
          if (x1 > xg1) ctx.fillRect(xg1, y, Math.max(1, x1 - xg1), barH);
        }
        drawGwaitSeg(ctx, xg0, xg1, y, barH, gwOn, gwaitSoloMode);
      } else if (opAlpha > 0) {
        ctx.globalAlpha = opAlpha;
        ctx.fillStyle = col;
        ctx.fillRect(x0, y, fullW, barH);
      }

      if (showSubphases && opOn && gsE > gsS && gsS >= sVal && gsE <= eVal + 0.05) {
        const xgs0 = xOf(gsS), xgs1 = xOf(gsE);
        ctx.globalAlpha = 0.95;
        ctx.fillStyle = THEME.gstore;
        ctx.fillRect(xgs0, y, Math.max(1.5, xgs1 - xgs0), barH);
      }

      if (showText && opOn && fullW >= 42) {
        drawBarLabel(ctx, txt, x0, x1, y, barH, padL, plotW);
      }
    }

    // --- Main Timeline Canvas ---
    function drawMain() {
      clampView();
      updateViewBadge();

      const canvas = document.getElementById("timeline");
      const wrap = canvas.parentElement;
      const cssW = Math.max(320, wrap.clientWidth);
      const cssH = Math.max(200, wrap.clientHeight);
      const dpr = window.devicePixelRatio || 1;
      if (canvas.width !== Math.floor(cssW * dpr) || canvas.height !== Math.floor(cssH * dpr)) {
        canvas.width = Math.floor(cssW * dpr);
        canvas.height = Math.floor(cssH * dpr);
      }
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      ctx.fillStyle = THEME.bg;
      ctx.fillRect(0, 0, cssW, cssH);

      const padT = 26, padB = 26, padR = 14;
      const plotH = Math.max(10, cssH - padT - padB);
      const tSpan = tViewMax - tViewMin;
      const smSpan = smViewMax - smViewMin;
      const rowH = plotH / smSpan;
      const showLaneAxisLabels = viewMode === "warp" && rowH >= 24 && activeLaneList().length > 0;
      const padL = showLaneAxisLabels ? 74 : 56;
      const plotW = Math.max(10, cssW - padL - padR);

      const xOf = (t) => padL + ((t - tViewMin) / tSpan) * plotW;
      const yOfSm = (sm) => padT + ((sm - smViewMin) / smSpan) * plotH;

      // Vertical time gridlines
      const step = niceTickStep(tSpan, Math.floor(plotW / 85));
      const firstTick = Math.ceil(tViewMin / step) * step;
      ctx.font = "11px sans-serif";
      ctx.textBaseline = "middle";
      for (let t = firstTick; t <= tViewMax + step * 1e-6; t += step) {
        const x = Math.round(xOf(t)) + 0.5;
        if (x < padL || x > padL + plotW) continue;
        ctx.strokeStyle = THEME.border;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x, padT);
        ctx.lineTo(x, padT + plotH);
        ctx.stroke();

        ctx.fillStyle = THEME.muted;
        ctx.textAlign = "center";
        ctx.fillText(`${fmtNum(t, step)} ${UNIT}`, x, padT + plotH + 14);
      }

      // Layer boundary lines + top labels
      ctx.save();
      ctx.font = "bold 11px sans-serif";
      let lastLayerX = -Infinity;
      DATA.layerBounds.forEach(([lyr, t0, t1]) => {
        const xb = xOf(t1);
        if (xb >= padL && xb <= padL + plotW) {
          ctx.strokeStyle = THEME.accent;
          ctx.globalAlpha = 0.55;
          ctx.lineWidth = 1;
          ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.moveTo(Math.round(xb) + 0.5, padT);
          ctx.lineTo(Math.round(xb) + 0.5, padT + plotH);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.globalAlpha = 1.0;
        }
        const visA = Math.max(padL, xOf(t0));
        const visB = Math.min(padL + plotW, xOf(t1));
        if (visB > visA + 12) {
          const cx = (visA + visB) / 2;
          const lbl = tSpan < 180 ? `${layerShort(lyr)} (${fmtNum(t1, tSpan)}${UNIT})` : layerShort(lyr);
          const wLbl = ctx.measureText(lbl).width + 10;
          if (cx - lastLayerX >= Math.max(26, wLbl * 0.7)) {
            ctx.fillStyle = THEME.fg;
            ctx.textAlign = "center";
            ctx.fillText(lbl, cx, 13);
            lastLayerX = cx;
          }
        }
      });
      ctx.restore();

      // Clip plot area for SM bands & bars
      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, padT, plotW, plotH);
      ctx.clip();

      const smLo = Math.max(0, Math.floor(smViewMin));
      const smHi = Math.min(NUM_SMS - 1, Math.ceil(smViewMax) - 1);
      const gwaitSoloMode = visibleOps.size === 0 && visibleGwait;
      const lanes = activeLaneList();

      ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textBaseline = "middle";
      ctx.textAlign = "center";

      if (viewMode === "warp") {
        for (let sm = smLo; sm <= smHi; sm++) {
          const y0 = yOfSm(sm);
          if (sm % 2 === 1 && rowH >= 4) {
            ctx.fillStyle = THEME.surf2;
            ctx.globalAlpha = 0.35;
            ctx.fillRect(padL, y0, plotW, rowH);
            ctx.globalAlpha = 1.0;
          }
          if (rowH >= 6 && sm > smLo) {
            const yy = Math.round(y0) + 0.5;
            ctx.strokeStyle = THEME.border;
            ctx.globalAlpha = 0.55;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(padL, yy);
            ctx.lineTo(padL + plotW, yy);
            ctx.stroke();
            ctx.globalAlpha = 1.0;
          }
        }

        if (lanes.length > 0) {
          const laneLayout = computeLaneLayout(lanes, rowH);

          for (let sm = smLo; sm <= smHi; sm++) {
            const smY = yOfSm(sm);
            const rows = bySm[sm];
            for (let idx = 0; idx < rows.length; idx++) {
              const r = rows[idx];
              const [bLo, bHi] = rowBounds(r);
              if (bHi < tViewMin) continue;
              if (bLo > tViewMax) break;

              const op = r[R_OP], iters = r[R_ITERS];
              const opOn = visibleOps.has(op);
              const gwLane = gwaitLaneForOp(op);
              const gwOn = visibleGwait && (opOn || visibleOps.size === 0);
              const col = THEME.opColors[op] || THEME.muted;
              const txt = `${OP_META[op] ? OP_META[op].short : op} ${iters}`;

              for (let li = 0; li < laneLayout.length; li++) {
                const ll = laneLayout[li];
                const lane = ll.key;
                const barH = ll.barH;
                const showText = ll.h >= 10;
                const y = smY + ll.yOff + (ll.h - barH) / 2;

                if (lane === "K") {
                  const kS = r[R_KS], kE = r[R_KE];
                  if (kE > kS) {
                    const opAlpha = opOn ? 0.85 : (ghostHidden ? 0.06 : 0);
                    if (opAlpha > 0) {
                      const x0 = xOf(kS), x1 = xOf(kE), w = Math.max(1, x1 - x0);
                      ctx.globalAlpha = opAlpha;
                      ctx.fillStyle = col;
                      ctx.fillRect(x0, y, w, barH);
                      if (showSubphases && opOn && w >= 8 && barH >= 3.5) {
                        ctx.fillStyle = THEME.bg;
                        ctx.globalAlpha = 0.75;
                        const kIf = r[R_KIF], kPg = r[R_KPG];
                        if (kIf > kS && kIf < kE) ctx.fillRect(Math.round(xOf(kIf)), y, 1, barH);
                        if (kPg > kS && kPg < kE) ctx.fillRect(Math.round(xOf(kPg)), y, 1, barH);
                      }
                    }
                  }
                } else if (lane === "L") {
                  const lS = r[R_LS], lE = r[R_LE];
                  if (lE > lS) {
                    const opAlpha = opOn ? 0.94 : (ghostHidden ? 0.06 : 0);
                    if (opAlpha > 0) {
                      const x0 = xOf(lS), x1 = xOf(lE), w = Math.max(1, x1 - x0);
                      const fL = r[R_FL], lL = r[R_LL];
                      if (showSubphases && fL > lS && fL <= lE) {
                        ctx.fillStyle = col;
                        const xf = xOf(fL);
                        ctx.globalAlpha = opOn ? 0.35 : 0.05;
                        ctx.fillRect(x0, y, Math.max(1, xf - x0), barH);
                        const activeEnd = (lL > fL && lL <= lE) ? lL : lE;
                        const xae = xOf(activeEnd);
                        ctx.globalAlpha = opAlpha;
                        ctx.fillRect(xf, y, Math.max(1, xae - xf), barH);
                        if (activeEnd < lE) {
                          ctx.globalAlpha = opOn ? 0.65 : 0.05;
                          ctx.fillRect(xae, y, Math.max(1, x1 - xae), barH);
                        }
                      } else {
                        ctx.globalAlpha = opAlpha;
                        ctx.fillStyle = col;
                        ctx.fillRect(x0, y, w, barH);
                      }
                      if (showText && opOn && w >= 42) {
                        drawBarLabel(ctx, txt, x0, x1, y, barH, padL, plotW);
                      }
                    }
                  }
                } else if (lane === "M") {
                  const mS = r[R_MS], mE = r[R_ME];
                  if (mE > mS) {
                    const gwS = r[R_GWS], gwE = r[R_GWE];
                    const hasGwM = gwLane === "M" && gwE > gwS && gwS >= mS;
                    if (opOn || (hasGwM && gwOn) || ghostHidden) {
                      drawSimpleWithGw(
                        ctx, xOf, y, barH, mS, mE, hasGwM ? gwS : 0, hasGwM ? gwE : 0,
                        col, opOn, gwOn, gwaitSoloMode, txt, showText, padL, plotW, 0, 0
                      );
                    }
                  }
                } else if (lane === "C") {
                  const [cS, cE] = consumerSpan(r);
                  if (cE > cS) {
                    const gwS = r[R_GWS], gwE = r[R_GWE];
                    const hasGwC = gwLane === "C" && gwE > gwS && gwS >= cS;
                    if (opOn || (hasGwC && gwOn) || ghostHidden) {
                      drawSubphaseConsumer(
                        ctx, xOf, y, barH, r, col, opOn, gwOn, gwaitSoloMode,
                        txt, showText, padL, plotW
                      );
                    }
                  }
                } else if (lane === "S") {
                  const sS = r[R_SS], sE = r[R_SE];
                  if (sE > sS) {
                    const opAlpha = opOn ? 0.94 : (ghostHidden ? 0.06 : 0);
                    if (opAlpha > 0) {
                      const x0 = xOf(sS), x1 = xOf(sE), w = Math.max(1, x1 - x0);
                      const fS = r[R_FS], gsS = r[R_GSS], gsE = r[R_GSE];
                      if (showSubphases) {
                        const hasWait = fS > sS && fS <= sE;
                        const hasGs = gsE > gsS && gsS >= sS && gsE <= sE + 0.05;
                        let curT = sS;
                        ctx.fillStyle = col;
                        if (hasWait) {
                          ctx.globalAlpha = opOn ? 0.26 : 0.04;
                          const xfs = xOf(fS);
                          ctx.fillRect(x0, y, Math.max(1, xfs - x0), barH);
                          curT = fS;
                        }
                        const actEnd = hasGs ? Math.max(curT, gsS) : sE;
                        if (actEnd > curT) {
                          ctx.globalAlpha = opAlpha;
                          const xac = xOf(curT), xae = xOf(actEnd);
                          ctx.fillRect(xac, y, Math.max(1, xae - xac), barH);
                        }
                        if (hasGs && opOn) {
                          const xgs0 = xOf(gsS), xgs1 = xOf(gsE);
                          const gsw = Math.max(1.5, xgs1 - xgs0);
                          ctx.globalAlpha = 0.96;
                          ctx.fillStyle = THEME.gstore;
                          ctx.fillRect(xgs0, y, gsw, barH);
                        }
                      } else {
                        ctx.globalAlpha = opAlpha;
                        ctx.fillStyle = col;
                        ctx.fillRect(x0, y, w, barH);
                      }
                      if (showText && opOn && w >= 42) {
                        drawBarLabel(ctx, txt, x0, x1, y, barH, padL, plotW);
                      }
                    }
                  }
                }
              }
            }
          }
          ctx.globalAlpha = 1.0;
        }
      } else {
        // 1-lane SM view
        const barH = Math.max(1.2, rowH - (rowH >= 6 ? 2 : (rowH >= 3 ? 0.6 : 0.25)));
        const showText = rowH >= 11;
        for (let sm = smLo; sm <= smHi; sm++) {
          const y = yOfSm(sm) + (rowH - barH) / 2;
          const rows = bySm[sm];
          for (let idx = 0; idx < rows.length; idx++) {
            const r = rows[idx];
            const op = r[R_OP], gwS = r[R_GWS], gwE = r[R_GWE];
            const [sVal, eVal] = rowSmSpan(r);
            if (eVal < tViewMin) continue;
            if (sVal > tViewMax) break;

            const opOn = visibleOps.has(op);
            const hasGw = gwE > gwS && gwS >= sVal;
            const gwOn = visibleGwait && (opOn || visibleOps.size === 0);
            if (!opOn && !(hasGw && gwOn) && !ghostHidden) continue;

            const col = THEME.opColors[op] || THEME.muted;
            const txt = `${OP_META[op] ? OP_META[op].short : op} ${r[R_ITERS]}`;
            drawSimpleWithGw(
              ctx, xOf, y, barH, sVal, eVal, gwS, gwE, col, opOn, gwOn,
              gwaitSoloMode, txt, showText, padL, plotW, r[R_GSS], r[R_GSE]
            );
          }
        }
        ctx.globalAlpha = 1.0;
      }
      ctx.restore();

      // Y-axis SM & warp-lane labels without overlap
      ctx.fillStyle = THEME.muted;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      if (showLaneAxisLabels) {
        const laneLayout = computeLaneLayout(lanes, rowH);
        for (let sm = smLo; sm <= smHi; sm++) {
          const cy = yOfSm(sm) + rowH / 2;
          if (cy >= padT && cy <= padT + plotH) {
            ctx.font = "bold 11px sans-serif";
            ctx.fillStyle = THEME.fg;
            ctx.fillText(`SM ${sm}`, padL - 22, cy);
          }
          for (let li = 0; li < laneLayout.length; li++) {
            const ll = laneLayout[li];
            const ly = yOfSm(sm) + ll.yOff + ll.h * 0.5;
            if (ly >= padT + 4 && ly <= padT + plotH - 4) {
              ctx.font = (ll.key === "C" ? "bold " : "") + "10px ui-monospace, SFMono-Regular, Menlo, monospace";
              ctx.fillStyle = ll.key === "C" ? THEME.fg : THEME.muted;
              ctx.fillText(ll.key, padL - 6, ly);
            }
          }
        }
      } else {
        ctx.font = "11px sans-serif";
        const minGapPx = 14;
        const smStep = Math.max(1, Math.ceil(minGapPx / rowH));
        const cleanStep = smStep <= 1 ? 1 : (smStep <= 2 ? 2 : (smStep <= 5 ? 5 : (smStep <= 10 ? 10 : 20)));
        const smStartLbl = Math.ceil(smLo / cleanStep) * cleanStep;
        for (let sm = smStartLbl; sm <= smHi; sm += cleanStep) {
          const cy = yOfSm(sm) + rowH / 2;
          if (cy >= padT && cy <= padT + plotH) {
            ctx.fillText(`SM ${sm}`, padL - 6, cy);
          }
        }
      }

      // Plot frame
      ctx.strokeStyle = THEME.border;
      ctx.lineWidth = 1;
      ctx.strokeRect(padL + 0.5, padT + 0.5, plotW - 1, plotH - 1);

      canvas._meta = { padL, padT, padR, padB, plotW, plotH, tSpan, smSpan, rowH, smLo, smHi };
    }

    // --- Synchronized Top Metrics Strip (SM Utilization & Est. HBM BW) ---
    function accumulateSpan(bins, diff, B, t0, dt, a, b, val) {
      if (b <= a || val === 0) return;
      const fa = (a - t0) / dt;
      const fb = (b - t0) / dt;
      if (fb <= 0 || fa >= B) return;
      const ia = Math.floor(fa);
      const ib = Math.floor(fb);
      if (ia === ib) {
        if (ia >= 0 && ia < B) bins[ia] += (fb - fa) * val;
        return;
      }
      if (ia >= 0 && ia < B) bins[ia] += (ia + 1 - fa) * val;
      const s = Math.max(0, ia + 1);
      const e = Math.min(B, ib);
      if (s < e) {
        diff[s] += val;
        if (e < B) diff[e] -= val;
      }
      if (ib >= 0 && ib < B && fb > ib) bins[ib] += (fb - ib) * val;
    }

    function drawMetrics() {
      const wrap = document.getElementById("metrics-wrap");
      if (!showMetrics) {
        wrap.classList.add("is-hidden");
        return;
      }
      wrap.classList.remove("is-hidden");

      const canvas = document.getElementById("metrics");
      const mMain = document.getElementById("timeline")._meta;
      if (!mMain) return;
      const cssW = Math.max(320, wrap.clientWidth);
      const cssH = Math.max(48, wrap.clientHeight);
      const dpr = window.devicePixelRatio || 1;
      if (canvas.width !== Math.floor(cssW * dpr) || canvas.height !== Math.floor(cssH * dpr)) {
        canvas.width = Math.floor(cssW * dpr);
        canvas.height = Math.floor(cssH * dpr);
      }
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      ctx.fillStyle = THEME.bg;
      ctx.fillRect(0, 0, cssW, cssH);

      const padL = mMain.padL, padR = mMain.padR;
      const padT = 14, padB = 6;
      const plotW = Math.max(10, cssW - padL - padR);
      const plotH = Math.max(10, cssH - padT - padB);
      const tSpan = tViewMax - tViewMin;
      const smLo = mMain.smLo, smHi = mMain.smHi;
      const visSmCount = Math.max(1, smHi - smLo + 1);

      const B = Math.max(80, Math.min(320, Math.floor(plotW / 3)));
      const dt = tSpan / B;
      const actBins = new Float64Array(B);
      const actDiff = new Float64Array(B);
      const gwBins = new Float64Array(B);
      const gwDiff = new Float64Array(B);
      const bwBins = new Float64Array(B);
      const bwDiff = new Float64Array(B);

      const useBw = UNIT === "µs";
      for (let sm = smLo; sm <= smHi; sm++) {
        const rows = bySm[sm];
        for (let idx = 0; idx < rows.length; idx++) {
          const r = rows[idx];
          const [bLo, bHi] = rowBounds(r);
          if (bHi < tViewMin) continue;
          if (bLo > tViewMax) break;

          const op = r[R_OP];
          const opOn = visibleOps.has(op);
          const gwOn = visibleGwait && (opOn || visibleOps.size === 0);
          const gwS = r[R_GWS], gwE = r[R_GWE];
          const [cS, cE] = consumerSpan(r);
          const hasGw = gwE > gwS;

          if (hasGw && gwOn) {
            accumulateSpan(gwBins, gwDiff, B, tViewMin, dt, gwS, gwE, 1.0);
          }
          if (opOn && cE > cS) {
            if (hasGw && gwOn && gwS < cE && gwE > cS) {
              if (gwS > cS) accumulateSpan(actBins, actDiff, B, tViewMin, dt, cS, gwS, 1.0);
              if (cE > gwE) accumulateSpan(actBins, actDiff, B, tViewMin, dt, gwE, cE, 1.0);
            } else {
              accumulateSpan(actBins, actDiff, B, tViewMin, dt, cS, cE, 1.0);
            }
          }

          const bytes = r[R_BYTES];
          if (useBw && opOn && bytes > 0) {
            const mLo = r[R_FL] > 0 ? r[R_FL] : (r[R_LS] > 0 ? r[R_LS] : r[R_CS]);
            const mHiRaw = Math.max(r[R_LE], r[R_LU] > 0 ? r[R_LU] : (r[R_FU] > 0 ? r[R_FU] : r[R_CE]));
            const span = Math.max(0.5, mHiRaw - mLo);
            const rateTbs = bytes / (span * 1e6);
            accumulateSpan(bwBins, bwDiff, B, tViewMin, dt, mLo, mLo + span, rateTbs);
          }
        }
      }

      let aAcc = 0, gAcc = 0, bAcc = 0;
      let maxBw = 0, sumAct = 0, sumGw = 0, sumBw = 0;
      for (let j = 0; j < B; j++) {
        aAcc += actDiff[j];
        gAcc += gwDiff[j];
        bAcc += bwDiff[j];
        actBins[j] = Math.min(visSmCount, actBins[j] + aAcc);
        gwBins[j] = Math.min(visSmCount, gwBins[j] + gAcc);
        bwBins[j] = Math.max(0, bwBins[j] + bAcc);
        if (bwBins[j] > maxBw) maxBw = bwBins[j];
        sumAct += actBins[j];
        sumGw += gwBins[j];
        sumBw += bwBins[j];
      }

      const avgActPct = (sumAct / (B * visSmCount)) * 100;
      const avgGwPct = (sumGw / (B * visSmCount)) * 100;
      const avgBw = sumBw / B;
      const bwScaleMax = useBw
        ? Math.max(META.peakBwTbs ? META.peakBwTbs * 1.08 : 1.0, maxBw * 1.12, 0.5)
        : 1.0;

      // Grid & 50%/100% guides
      ctx.strokeStyle = THEME.border;
      ctx.lineWidth = 1;
      [0.5, 1.0].forEach((frac) => {
        const y = Math.round(padT + plotH * (1 - frac)) + 0.5;
        ctx.globalAlpha = frac === 1.0 ? 0.5 : 0.3;
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(padL + plotW, y);
        ctx.stroke();
      });
      ctx.globalAlpha = 1.0;

      // Stacked areas: Active Compute (bottom) + gwait Stall (top)
      const binW = plotW / B;
      ctx.fillStyle = THEME.utilFill;
      ctx.beginPath();
      ctx.moveTo(padL, padT + plotH);
      for (let j = 0; j < B; j++) {
        const f = Math.min(1, actBins[j] / visSmCount);
        ctx.lineTo(padL + (j + 0.5) * binW, padT + plotH * (1 - f));
      }
      ctx.lineTo(padL + plotW, padT + plotH);
      ctx.closePath();
      ctx.fill();

      ctx.fillStyle = THEME.gwaitFill;
      ctx.beginPath();
      for (let j = 0; j < B; j++) {
        const fBase = Math.min(1, actBins[j] / visSmCount);
        const fTop = Math.min(1, fBase + gwBins[j] / visSmCount);
        const x = padL + (j + 0.5) * binW;
        if (j === 0) ctx.moveTo(x, padT + plotH * (1 - fTop));
        else ctx.lineTo(x, padT + plotH * (1 - fTop));
      }
      for (let j = B - 1; j >= 0; j--) {
        const fBase = Math.min(1, actBins[j] / visSmCount);
        const x = padL + (j + 0.5) * binW;
        ctx.lineTo(x, padT + plotH * (1 - fBase));
      }
      ctx.closePath();
      ctx.fill();

      // Peak BW dashed reference
      if (useBw && META.peakBwTbs) {
        const yPeak = Math.round(padT + plotH * (1 - META.peakBwTbs / bwScaleMax)) + 0.5;
        ctx.save();
        ctx.strokeStyle = THEME.bwLine;
        ctx.globalAlpha = 0.55;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(padL, yPeak);
        ctx.lineTo(padL + plotW, yPeak);
        ctx.stroke();
        ctx.restore();
      }

      // HBM Bandwidth line
      if (useBw) {
        ctx.strokeStyle = THEME.bwLine;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        for (let j = 0; j < B; j++) {
          const x = padL + (j + 0.5) * binW;
          const y = padT + plotH * (1 - Math.min(1, bwBins[j] / bwScaleMax));
          if (j === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }

      // Left axis label & top legend
      ctx.font = "10px sans-serif";
      ctx.textBaseline = "middle";
      ctx.fillStyle = THEME.muted;
      ctx.textAlign = "right";
      ctx.fillText("100%", padL - 6, padT + 4);
      ctx.fillText("Util", padL - 6, padT + plotH / 2);

      ctx.textAlign = "left";
      ctx.fillStyle = THEME.fg;
      const bwTxt = useBw
        ? ` · Est. HBM BW ${avgBw.toFixed(2)} TB/s (peak ${maxBw.toFixed(2)}` + (META.peakBwTbs ? ` / ${META.peakBwTbs} TB/s)` : ")")
        : "";
      ctx.fillText(
        `SM Active ${avgActPct.toFixed(1)}% · gwait ${avgGwPct.toFixed(1)}%${bwTxt}`,
        padL + 6,
        8
      );

      ctx.strokeStyle = THEME.border;
      ctx.lineWidth = 1;
      ctx.strokeRect(padL + 0.5, padT + 0.5, plotW - 1, plotH - 1);

      canvas._meta = { padL, padT, plotW, plotH, tSpan };
    }

    // --- Fast Overlay Canvas (hover crosshair, pinned outlines, delta-T caliper, box zoom) ---
    function drawOverlay() {
      const mainCanvas = document.getElementById("timeline");
      const ovCanvas = document.getElementById("overlay");
      const m = mainCanvas._meta;
      if (!m) return;

      const wrap = mainCanvas.parentElement;
      const cssW = Math.max(320, wrap.clientWidth);
      const cssH = Math.max(200, wrap.clientHeight);
      const dpr = window.devicePixelRatio || 1;
      if (ovCanvas.width !== Math.floor(cssW * dpr) || ovCanvas.height !== Math.floor(cssH * dpr)) {
        ovCanvas.width = Math.floor(cssW * dpr);
        ovCanvas.height = Math.floor(cssH * dpr);
      }
      const ctx = ovCanvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cssW, cssH);

      const xOf = (t) => m.padL + ((t - tViewMin) / m.tSpan) * m.plotW;
      const yOfSm = (sm) => m.padT + ((sm - smViewMin) / m.smSpan) * m.rowH * m.smSpan;

      const drawRowHighlight = (row, color, lineW) => {
        const sm = row[R_SM];
        if (sm < m.smLo || sm > m.smHi) return;
        if (viewMode === "warp") {
          const lanes = activeLaneList();
          const laneLayout = computeLaneLayout(lanes, m.rowH);
          const smY = m.padT + (sm - smViewMin) * m.rowH;
          ctx.strokeStyle = color;
          ctx.lineWidth = lineW;
          for (let li = 0; li < laneLayout.length; li++) {
            const ll = laneLayout[li];
            const k = ll.key;
            let sT = 0, eT = 0;
            if (k === "K") { sT = row[R_KS]; eT = row[R_KE]; }
            else if (k === "L") { sT = row[R_LS]; eT = row[R_LE]; }
            else if (k === "M") { sT = row[R_MS]; eT = row[R_ME]; }
            else if (k === "C") { [sT, eT] = consumerSpan(row); }
            else if (k === "S") { sT = row[R_SS]; eT = row[R_SE]; }
            if (eT > sT) {
              const y = smY + ll.yOff + (ll.h - ll.barH) / 2;
              const x0 = xOf(sT), x1 = xOf(eT);
              ctx.strokeRect(x0, y, Math.max(2, x1 - x0), ll.barH);
            }
          }
        } else {
          const [sVal, eVal] = rowSmSpan(row);
          const barH = Math.max(1.2, m.rowH - (m.rowH >= 6 ? 2 : (m.rowH >= 3 ? 0.6 : 0.25)));
          const y = m.padT + (sm - smViewMin) * m.rowH + (m.rowH - barH) / 2;
          ctx.strokeStyle = color;
          ctx.lineWidth = lineW;
          ctx.strokeRect(xOf(sVal), y, Math.max(2, xOf(eVal) - xOf(sVal)), barH);
        }
      };

      ctx.save();
      ctx.beginPath();
      ctx.rect(m.padL, m.padT, m.plotW, m.plotH);
      ctx.clip();

      // Active or persistent Delta-T caliper
      let activeCal = measureRange;
      if (dragState && dragState.kind === "measure") {
        const tA = tViewMin + ((dragState.x0 - m.padL) / m.plotW) * m.tSpan;
        const tB = tViewMin + ((dragState.x1 - m.padL) / m.plotW) * m.tSpan;
        activeCal = { t0: Math.min(tA, tB), t1: Math.max(tA, tB) };
      }
      if (activeCal && activeCal.t1 > activeCal.t0) {
        const cx0 = xOf(activeCal.t0);
        const cx1 = xOf(activeCal.t1);
        ctx.fillStyle = THEME.accent;
        ctx.globalAlpha = 0.12;
        ctx.fillRect(cx0, m.padT, Math.max(1, cx1 - cx0), m.plotH);
        ctx.globalAlpha = 0.9;
        ctx.strokeStyle = THEME.accent;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(cx0, m.padT); ctx.lineTo(cx0, m.padT + m.plotH);
        ctx.moveTo(cx1, m.padT); ctx.lineTo(cx1, m.padT + m.plotH);
        ctx.stroke();
        ctx.globalAlpha = 1.0;
      }

      // Pinned row vertical guides + accent outline
      if (pinnedRow !== null) {
        const [pLo, pHi] = rowBounds(pinnedRow);
        if (pHi > pLo) {
          ctx.save();
          ctx.strokeStyle = THEME.accent;
          ctx.globalAlpha = 0.35;
          ctx.setLineDash([3, 3]);
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(xOf(pLo), m.padT); ctx.lineTo(xOf(pLo), m.padT + m.plotH);
          ctx.moveTo(xOf(pHi), m.padT); ctx.lineTo(xOf(pHi), m.padT + m.plotH);
          ctx.stroke();
          ctx.restore();
        }
        drawRowHighlight(pinnedRow, THEME.accent, 2.0);
      }

      // Hovered SM row & linked bars
      if (hoverSm !== null && hoverSm >= smViewMin - 1 && hoverSm <= smViewMax) {
        const hy = m.padT + (hoverSm - smViewMin) * m.rowH;
        ctx.strokeStyle = THEME.fg;
        ctx.globalAlpha = 0.32;
        ctx.lineWidth = 1;
        ctx.strokeRect(m.padL, hy, m.plotW, Math.max(2, m.rowH));
        ctx.globalAlpha = 1.0;
      }
      if (hoverRow !== null) {
        drawRowHighlight(hoverRow, THEME.fg, 1.5);
      }

      // Vertical hover crosshair
      if (hoverTime !== null && hoverTime >= tViewMin && hoverTime <= tViewMax) {
        const hx = Math.round(xOf(hoverTime)) + 0.5;
        ctx.strokeStyle = THEME.fg;
        ctx.globalAlpha = 0.38;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(hx, m.padT);
        ctx.lineTo(hx, m.padT + m.plotH);
        ctx.stroke();
        ctx.globalAlpha = 1.0;
      }

      // Active box-zoom rubber band
      if (dragState && dragState.kind === "box") {
        const bx = Math.min(dragState.x0, dragState.x1);
        const by = Math.min(dragState.y0, dragState.y1);
        const bw = Math.abs(dragState.x1 - dragState.x0);
        const bh = Math.abs(dragState.y1 - dragState.y0);
        ctx.fillStyle = THEME.accent;
        ctx.globalAlpha = 0.14;
        ctx.fillRect(bx, by, bw, bh);
        ctx.globalAlpha = 1.0;
        ctx.strokeStyle = THEME.accent;
        ctx.lineWidth = 1.5;
        ctx.strokeRect(bx, by, bw, bh);
      }
      ctx.restore();

      // Floating Delta-T caliper HUD pill (unclipped at top of plot)
      if (activeCal && activeCal.t1 - activeCal.t0 > 0.01) {
        const dtVal = activeCal.t1 - activeCal.t0;
        let calOps = 0, calBytes = 0;
        for (let sm = m.smLo; sm <= m.smHi; sm++) {
          const rows = bySm[sm];
          for (let i = 0; i < rows.length; i++) {
            const r = rows[i];
            const [bLo, bHi] = rowBounds(r);
            if (bHi < activeCal.t0) continue;
            if (bLo > activeCal.t1) break;
            if (!visibleOps.has(r[R_OP])) continue;
            calOps++;
            const bytes = r[R_BYTES];
            if (bytes > 0) {
              const mLo = r[R_FL] > 0 ? r[R_FL] : (r[R_LS] > 0 ? r[R_LS] : r[R_CS]);
              const mHi = Math.max(r[R_LE], r[R_LU] > 0 ? r[R_LU] : (r[R_FU] > 0 ? r[R_FU] : r[R_CE]));
              const span = Math.max(0.5, mHi - mLo);
              const ov = Math.max(0, Math.min(activeCal.t1, mLo + span) - Math.max(activeCal.t0, mLo));
              calBytes += bytes * (ov / span);
            }
          }
        }
        const cycTxt = (UNIT === "µs" && META.clockMhz) ? ` (${Math.round(dtVal * META.clockMhz)} cyc)` : "";
        const bwTxt = (UNIT === "µs" && calBytes > 0)
          ? ` · ${(calBytes / 1e6).toFixed(1)} MB · ${(calBytes / (dtVal * 1e6)).toFixed(2)} TB/s`
          : "";
        const hud = `Δt = ${dtVal.toFixed(2)} ${UNIT}${cycTxt} · ${calOps} ops${bwTxt}`;
        ctx.font = "bold 11px ui-monospace, SFMono-Regular, Menlo, monospace";
        const tw = ctx.measureText(hud).width + 16;
        const cx = Math.max(m.padL + tw / 2 + 4, Math.min(m.padL + m.plotW - tw / 2 - 4, (xOf(activeCal.t0) + xOf(activeCal.t1)) / 2));
        const hy = m.padT + 6;
        ctx.fillStyle = THEME.accent;
        ctx.fillRect(cx - tw / 2, hy, tw, 20);
        ctx.fillStyle = THEME.accentFg;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(hud, cx, hy + 10);
      }

      // Synced crosshair on metrics-overlay
      const mOv = document.getElementById("metrics-overlay");
      const mWrap = document.getElementById("metrics-wrap");
      if (showMetrics && !mWrap.classList.contains("is-hidden")) {
        const mw = Math.max(320, mWrap.clientWidth);
        const mh = Math.max(48, mWrap.clientHeight);
        if (mOv.width !== Math.floor(mw * dpr) || mOv.height !== Math.floor(mh * dpr)) {
          mOv.width = Math.floor(mw * dpr);
          mOv.height = Math.floor(mh * dpr);
        }
        const mctx = mOv.getContext("2d");
        mctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        mctx.clearRect(0, 0, mw, mh);
        if (hoverTime !== null && hoverTime >= tViewMin && hoverTime <= tViewMax) {
          const hx = Math.round(xOf(hoverTime)) + 0.5;
          mctx.strokeStyle = THEME.fg;
          mctx.globalAlpha = 0.45;
          mctx.lineWidth = 1;
          mctx.beginPath();
          mctx.moveTo(hx, 14);
          mctx.lineTo(hx, mh - 6);
          mctx.stroke();
          mctx.globalAlpha = 1.0;
        }
      }
    }

    // --- Inspector (hover or pinned) ---
    function describeSmemPages(op, iters, pidHex) {
      if (!pidHex || pidHex.length !== 13) return null;
      const roleByLid = new Array(13).fill(null);
      if (op === 2) {
        roleByLid[0] = "QOL";
        roleByLid[1] = "KV";
      } else if (op === 3) {
        roleByLid[0] = "Shr";
      } else {
        roleByLid[0] = "Act";
        const stages = Math.min(3, Math.max(1, iters));
        for (let st = 0; st < stages; st++) {
          for (let j = 0; j < 4; j++) roleByLid[1 + st * 4 + j] = `W${st}`;
        }
      }

      const byPid = new Array(13);
      const roleGroups = new Map();
      let usedCount = 0;
      for (let lid = 0; lid < 13; lid++) {
        const pid = parseInt(pidHex[lid], 16);
        const role = roleByLid[lid];
        byPid[pid] = { pid, lid, role };
        if (role) {
          usedCount++;
          if (!roleGroups.has(role)) roleGroups.set(role, []);
          roleGroups.get(role).push(`P${pid}`);
        }
      }
      const summary = Array.from(roleGroups.entries())
        .map(([role, pgs]) => `${role}=${pgs.join(",")}`)
        .join(" · ");
      return { byPid, usedCount, usedKiB: usedCount * 16, summary };
    }

    function updateInspector() {
      const el = document.getElementById("inspector");
      const targetRow = pinnedRow || hoverRow;
      const isPinned = pinnedRow !== null;

      if (!targetRow && (hoverSm === null || hoverTime === null)) {
        el.innerHTML = "Hover any bar to inspect · Click to pin · Alt+Drag to measure Δt · Double-click minimap layer to zoom";
        return;
      }

      const activeLane = isPinned ? pinnedLane : hoverLane;
      const laneBadge = activeLane
        ? ` · <strong>${ALL_LANES.find((l) => l.key === activeLane)?.shortName || activeLane}</strong>`
        : "";

      if (targetRow) {
        const r = targetRow;
        const sm = r[R_SM], op = r[R_OP], iters = r[R_ITERS], layer = r[R_LYR], pidHex = r[R_PID];
        const lS = r[R_LS], lE = r[R_LE], mS = r[R_MS], mE = r[R_ME];
        const [cS, cE] = consumerSpan(r);
        const sS = r[R_SS], sE = r[R_SE], gwS = r[R_GWS], gwE = r[R_GWE];
        const kS = r[R_KS], kE = r[R_KE], gsS = r[R_GSS], gsE = r[R_GSE];
        const fL = r[R_FL], fU = r[R_FU], fS = r[R_FS];
        const skew = (r[R_CMAXE] > r[R_CMINE] && r[R_CMINE] > 0) ? (r[R_CMAXE] - r[R_CMINE]) : 0;

        const meta = OP_META[op];
        const name = meta ? meta.name : `Op_${op}`;
        const opCol = meta ? `var(${meta.colorVar})` : "var(--accent)";
        const gwDur = gwE > gwS ? (gwE - gwS).toFixed(2) : "0.00";
        const gwLane = gwaitLaneForOp(op);
        const gwTag = gwE > gwS ? ` [<strong style="color:var(--gwait)">gw ${gwDur}${UNIT}</strong>]` : "";
        const fmtSpan = (a, b) => (b > a ? `${a.toFixed(1)}→${b.toFixed(1)} (${(b - a).toFixed(2)}${UNIT})` : "—");

        const lExtra = (fL > lS && fL <= lE) ? ` [wait ${(fL - lS).toFixed(2)}]` : "";
        const cExtra = [
          gwLane === "C" && gwE > gwS ? `<strong style="color:var(--gwait)">gw ${gwDur}</strong>` : "",
          fU > cS && fU < cE ? `setup ${(fU - Math.max(cS, gwLane === "C" && gwE > gwS ? gwE : cS)).toFixed(2)}` : "",
          skew > 0.05 ? `skew Δ${skew.toFixed(2)}` : ""
        ].filter(Boolean).join(", ");
        const sExtra = [
          fS > sS && fS <= sE ? `wait ${(fS - sS).toFixed(2)}` : "",
          gsE > gsS ? `<strong style="color:var(--gstore)">gstore ${(gsE - gsS).toFixed(2)}</strong>` : ""
        ].filter(Boolean).join(", ");

        const bytesTxt = r[R_BYTES] > 0 ? ` · ${(r[R_BYTES] / 1024).toFixed(0)} KiB` : "";
        const pinBadge = isPinned
          ? `<span class="pin-pill">PINNED<button type="button" class="pin-close" id="btn-unpin" title="Unpin (Esc)">×</button></span>`
          : "";
        const smem = describeSmemPages(op, iters, pidHex);
        const pageRow = smem ? `
          <div class="page-strip">
            <span class="mono" style="font-weight:700;">SMEM (${smem.usedCount}/13 · ${smem.usedKiB} KiB):</span>
            ${smem.byPid.map((p) => p.role
              ? `<span class="pg-pill is-used" style="border-color:${opCol}; box-shadow: inset 2px 0 0 ${opCol};" title="Physical Page ${p.pid} (16 KiB) ← lid ${p.lid} (${p.role})">P${p.pid}:${p.role}</span>`
              : `<span class="pg-pill is-free" title="Physical Page ${p.pid} unused pass-through (lid ${p.lid})">P${p.pid}</span>`
            ).join("")}
            <span class="mono hint" style="margin-left:4px;">${smem.summary}</span>
          </div>
        ` : "";

        el.innerHTML = `
          <div>
            ${pinBadge}<span class="mono"><strong>SM ${sm}</strong>${laneBadge} · ${layerLabel(layer)} · <strong>${name}</strong> (${iters} it${bytesTxt})</span>
            <span class="mono"> · <strong>K:</strong> ${kE > kS ? `${(kE - kS).toFixed(2)}${UNIT}` : "—"}</span>
            <span class="mono"> · <strong>L:</strong> ${fmtSpan(lS, lE)}${lExtra}</span>
            <span class="mono"> · <strong>M:</strong> ${fmtSpan(mS, mE)}${gwLane === "M" ? gwTag : ""}</span>
            <span class="mono"> · <strong>C:</strong> ${fmtSpan(cS, cE)}${cExtra ? ` [${cExtra}]` : ""}</span>
            <span class="mono"> · <strong>S:</strong> ${fmtSpan(sS, sE)}${sExtra ? ` [${sExtra}]` : ""}</span>
            ${hoverTime !== null ? `<span class="mono hint"> · @ ${hoverTime.toFixed(2)}${UNIT}</span>` : ""}
          </div>
          ${pageRow}
        `;
        const unpinBtn = document.getElementById("btn-unpin");
        if (unpinBtn) {
          unpinBtn.addEventListener("click", () => {
            pinnedRow = null;
            pinnedLane = null;
            drawOverlay();
            updateInspector();
          });
        }
      } else {
        const count = bySm[hoverSm] ? bySm[hoverSm].length : 0;
        el.innerHTML = `
          <span class="mono"><strong>SM ${hoverSm}</strong>${laneBadge} (${count} ops total) · Cursor ${hoverTime.toFixed(2)} ${UNIT}</span>
        `;
      }
    }

    // --- Viewport-Scoped Analytics & Breakdown Drawer ---
    function computeStats(scope) {
      const t0 = scope === "full" ? T_FULL_MIN : Math.max(T_FULL_MIN, tViewMin);
      const t1 = scope === "full" ? T_FULL_MAX : Math.min(T_FULL_MAX, tViewMax);
      const winSpan = Math.max(0.01, t1 - t0);
      const smLo = scope === "full" ? 0 : Math.max(0, Math.floor(smViewMin));
      const smHi = scope === "full" ? (NUM_SMS - 1) : Math.min(NUM_SMS - 1, Math.ceil(smViewMax) - 1);
      const nSms = Math.max(1, smHi - smLo + 1);

      const opMap = new Map();
      const lyrMap = new Map();
      const smBusy = new Float64Array(NUM_SMS);
      const smGw = new Float64Array(NUM_SMS);
      const smOps = new Int32Array(NUM_SMS);
      let totalBusy = 0, totalActCompute = 0, totalGw = 0, totalBytes = 0;
      const skews = [];

      for (let sm = smLo; sm <= smHi; sm++) {
        const rows = bySm[sm];
        let prevBusyEnd = -Infinity;
        for (let i = 0; i < rows.length; i++) {
          const r = rows[i];
          const [bLo, bHi] = rowBounds(r);
          if (bHi <= t0) continue;
          if (bLo >= t1) break;

          const op = r[R_OP];
          if (scope === "view" && !visibleOps.has(op)) continue;

          const [wLo, wHi] = rowSmSpan(r);
          const cwLo = Math.max(t0, wLo), cwHi = Math.min(t1, wHi);
          if (cwHi > cwLo) {
            const mLo = Math.max(cwLo, prevBusyEnd);
            if (cwHi > mLo) {
              const inc = cwHi - mLo;
              smBusy[sm] += inc;
              totalBusy += inc;
              prevBusyEnd = cwHi;
            }
          }

          const [cS, cE] = consumerSpan(r);
          const ccS = Math.max(t0, cS), ccE = Math.min(t1, cE);
          const cDur = Math.max(0, ccE - ccS);

          const gwS = r[R_GWS], gwE = r[R_GWE];
          const cgwS = Math.max(t0, gwS), cgwE = Math.min(t1, gwE);
          const gwDur = Math.max(0, cgwE - cgwS);
          smGw[sm] += gwDur;
          totalGw += gwDur;
          smOps[sm]++;

          const gwOv = (gwDur > 0 && cDur > 0) ? Math.max(0, Math.min(ccE, cgwE) - Math.max(ccS, cgwS)) : 0;
          totalActCompute += Math.max(0, cDur - gwOv);

          const sS = r[R_SS], sE = r[R_SE], fS = r[R_FS];
          const sWait = (fS > sS && fS <= sE) ? Math.max(0, Math.min(t1, fS) - Math.max(t0, sS)) : 0;

          const skew = (r[R_CMAXE] > r[R_CMINE] && r[R_CMINE] > 0) ? (r[R_CMAXE] - r[R_CMINE]) : 0;
          if (skew > 0) skews.push(skew);

          const bytes = r[R_BYTES];
          let ovBytes = 0;
          if (bytes > 0) {
            const mLoB = r[R_FL] > 0 ? r[R_FL] : (r[R_LS] > 0 ? r[R_LS] : r[R_CS]);
            const mHiB = Math.max(r[R_LE], r[R_LU] > 0 ? r[R_LU] : (r[R_FU] > 0 ? r[R_FU] : r[R_CE]));
            const spanB = Math.max(0.5, mHiB - mLoB);
            const ov = Math.max(0, Math.min(t1, mLoB + spanB) - Math.max(t0, mLoB));
            ovBytes = bytes * (ov / spanB);
            totalBytes += ovBytes;
          }

          if (!opMap.has(op)) {
            opMap.set(op, { op, count: 0, dur: 0, gw: 0, sWait: 0, skewSum: 0, skewN: 0, bytes: 0 });
          }
          const oRec = opMap.get(op);
          const opSpanDur = Math.max(0, cwHi - cwLo);
          oRec.count++;
          oRec.dur += opSpanDur;
          oRec.gw += gwDur;
          oRec.sWait += sWait;
          if (skew > 0) { oRec.skewSum += skew; oRec.skewN++; }
          oRec.bytes += ovBytes;

          const lyr = r[R_LYR];
          if (!lyrMap.has(lyr)) {
            lyrMap.set(lyr, { layer: lyr, t0: Infinity, t1: -Infinity, dur: 0, gw: 0, bytes: 0 });
          }
          const lRec = lyrMap.get(lyr);
          if (cwLo < lRec.t0) lRec.t0 = cwLo;
          if (cwHi > lRec.t1) lRec.t1 = cwHi;
          lRec.dur += opSpanDur;
          lRec.gw += gwDur;
          lRec.bytes += ovBytes;
        }
      }

      const smTotalCap = winSpan * nSms;
      const utilPct = (totalActCompute / smTotalCap) * 100;
      const gwPct = (totalGw / smTotalCap) * 100;
      const busyPct = (totalBusy / smTotalCap) * 100;
      const avgBwTbs = UNIT === "µs" ? totalBytes / (winSpan * 1e6) : 0;

      skews.sort((a, b) => a - b);
      const medSkew = skews.length ? skews[Math.floor(skews.length / 2)] : 0;
      const maxSkew = skews.length ? skews[skews.length - 1] : 0;

      const smList = [];
      for (let sm = smLo; sm <= smHi; sm++) {
        smList.push({ sm, busy: smBusy[sm], gw: smGw[sm], ops: smOps[sm] });
      }
      const busyVals = smList.map((x) => x.busy);
      const minBusy = busyVals.length ? Math.min(...busyVals) : 0;
      const maxBusy = busyVals.length ? Math.max(...busyVals) : 0;
      const meanBusy = busyVals.length ? busyVals.reduce((a, b) => a + b, 0) / busyVals.length : 0;

      // Cost correlation if costPerSm exists
      let costCorr = null;
      if (DATA.costPerSm && DATA.costPerSm.length >= smHi + 1) {
        const xs = [], ys = [];
        for (let sm = smLo; sm <= smHi; sm++) {
          xs.push(DATA.costPerSm[sm]);
          ys.push(smBusy[sm]);
        }
        const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
        const my = ys.reduce((a, b) => a + b, 0) / ys.length;
        let num = 0, dx2 = 0, dy2 = 0;
        for (let i = 0; i < xs.length; i++) {
          const dx = xs[i] - mx, dy = ys[i] - my;
          num += dx * dy; dx2 += dx * dx; dy2 += dy * dy;
        }
        if (dx2 > 0 && dy2 > 0) costCorr = num / Math.sqrt(dx2 * dy2);
      }

      return {
        t0, t1, winSpan, nSms,
        utilPct, gwPct, busyPct, avgBwTbs, totalBytes,
        medSkew, maxSkew,
        ops: Array.from(opMap.values()).sort((a, b) => b.dur - a.dur),
        layers: Array.from(lyrMap.values()).sort((a, b) => a.t0 - b.t0),
        smList: smList.sort((a, b) => b.busy - a.busy),
        minBusy, maxBusy, meanBusy, costCorr
      };
    }

    function updateKpiBadge() {
      const st = computeStats("view");
      const bwStr = UNIT === "µs" ? ` · ${st.avgBwTbs.toFixed(2)} TB/s` : "";
      document.getElementById("kpi-badge").textContent =
        `Util ${st.utilPct.toFixed(0)}% · gw ${st.gwPct.toFixed(0)}%${bwStr}`;
    }

    function updateDrawer() {
      if (!drawerOpen) return;
      const body = document.getElementById("drawer-body");
      const st = computeStats(drawerScope);
      const peakPct = (META.peakBwTbs && UNIT === "µs")
        ? ` (${((st.avgBwTbs / META.peakBwTbs) * 100).toFixed(0)}% peak)`
        : "";
      const totOpDur = st.ops.reduce((a, o) => a + o.dur, 0) || 1;
      const maxLyrWall = st.layers.reduce((m, l) => Math.max(m, l.t1 - l.t0), 0) || 1;

      const opRowsHtml = st.ops.map((o) => {
        const meta = OP_META[o.op];
        const col = meta ? `var(${meta.colorVar})` : "var(--muted)";
        const share = (o.dur / totOpDur) * 100;
        const gwP = o.dur > 0 ? (o.gw / o.dur) * 100 : 0;
        const swP = o.dur > 0 ? (o.sWait / o.dur) * 100 : 0;
        const avgSk = o.skewN > 0 ? (o.skewSum / o.skewN).toFixed(2) : "—";
        const solo = visibleOps.size === 1 && visibleOps.has(o.op);
        return `
          <tr class="stats-row-click" data-drawer-op="${o.op}" title="Click to ${solo ? "show all" : "solo"} ${meta ? meta.name : o.op}">
            <td><span class="swatch" style="background:${col}; vertical-align:-1px; margin-right:5px;"></span>${meta ? meta.short : o.op}</td>
            <td>${o.count}</td>
            <td>${(o.dur / o.count).toFixed(2)}</td>
            <td>${share.toFixed(1)}%</td>
            <td style="color:var(--gwait)">${gwP.toFixed(1)}%</td>
            <td>${swP.toFixed(0)}%</td>
            <td>${avgSk}</td>
          </tr>
        `;
      }).join("");

      const lyrRowsHtml = st.layers.map((l) => {
        const wall = Math.max(0, l.t1 - l.t0);
        const gwP = l.dur > 0 ? (l.gw / l.dur) * 100 : 0;
        const barW = Math.max(4, (wall / maxLyrWall) * 100);
        return `
          <tr class="stats-row-click" data-drawer-lyr="${l.layer}" title="Click to zoom timeline to ${layerLabel(l.layer)}">
            <td><strong>${layerShort(l.layer)}</strong></td>
            <td>${wall.toFixed(2)}</td>
            <td style="color:var(--gwait)">${gwP.toFixed(1)}%</td>
            <td>${(l.bytes / 1e6).toFixed(1)}</td>
            <td><span class="mini-bar-wrap"><span class="mini-bar" style="width:${barW.toFixed(0)}%; background:var(--accent); display:block;"></span></span></td>
          </tr>
        `;
      }).join("");

      const topStragglers = st.smList.slice(0, 8);
      const stragglerHtml = topStragglers.map((s) => `
        <tr class="stats-row-click" data-drawer-sm="${s.sm}" title="Click to zoom Y-axis around SM ${s.sm}">
          <td><strong>SM ${s.sm}</strong></td>
          <td>${s.ops}</td>
          <td>${s.busy.toFixed(2)}</td>
          <td style="color:var(--gwait)">${s.gw.toFixed(2)}</td>
          <td>${st.maxBusy > 0 ? ((s.busy / st.maxBusy) * 100).toFixed(0) : 0}%</td>
        </tr>
      `).join("");

      const minMaxRatio = st.maxBusy > 0 ? (st.minBusy / st.maxBusy).toFixed(2) : "—";
      const meanMaxRatio = st.maxBusy > 0 ? (st.meanBusy / st.maxBusy).toFixed(2) : "—";
      const corrTxt = st.costCorr !== null ? ` · cost r=${st.costCorr.toFixed(2)}` : "";
      const drawerSeqTxt = hasSeqLen
        ? `seq_len=${META.seqLen} (pos=${META.posId}, ${META.kvBlocks} KV blk${META.kvBlocks === 1 ? "" : "s"})`
          + (META.promptLen !== null && META.promptLen !== undefined && META.ntok !== null && META.ntok !== undefined
            ? ` · prompt_len=${META.promptLen} + ntok=${META.ntok}`
            : "")
          + (META.seqLenSource ? ` · ${META.seqLenSource}` : "")
        : (hasPosId ? `pos=${META.posId}` : "seq_len=unknown");

      body.innerHTML = `
        <div class="drawer-sec">
          <div class="drawer-sec-title"><span>Summary (${st.nSms} SMs)</span><span class="mono">${st.winSpan.toFixed(1)} ${UNIT}</span></div>
          <div class="mono" style="font-size:11px; color:var(--muted); margin:-2px 0 6px 0;">${drawerSeqTxt}</div>
          <div class="kpi-grid">
            <div class="kpi-card">
              <div class="kpi-val">${st.utilPct.toFixed(1)}% <span style="font-size:11px;font-weight:500;color:var(--muted)">(${st.busyPct.toFixed(0)}% busy)</span></div>
              <div class="kpi-lbl">Consumer Active Util</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-val" style="color:var(--gwait)">${st.gwPct.toFixed(1)}%</div>
              <div class="kpi-lbl">gwait Barrier Stall</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-val">${UNIT === "µs" ? st.avgBwTbs.toFixed(2) + " TB/s" : "—"}</div>
              <div class="kpi-lbl">Est. HBM BW${peakPct}</div>
            </div>
            <div class="kpi-card">
              <div class="kpi-val">${st.medSkew.toFixed(2)} / ${st.maxSkew.toFixed(2)}</div>
              <div class="kpi-lbl">C0..15 Skew med/max (${UNIT})</div>
            </div>
          </div>
        </div>

        <div class="drawer-sec">
          <div class="drawer-sec-title"><span>By Operator (click to solo)</span></div>
          <table class="stats-table">
            <thead><tr><th>Op</th><th>N</th><th>Avg</th><th>SM%</th><th>gw%</th><th>Sw%</th><th>Skew</th></tr></thead>
            <tbody>${opRowsHtml}</tbody>
          </table>
        </div>

        <div class="drawer-sec">
          <div class="drawer-sec-title"><span>By Layer (click to zoom)</span></div>
          <table class="stats-table">
            <thead><tr><th>Lyr</th><th>Wall</th><th>gw%</th><th>MB</th><th>Span</th></tr></thead>
            <tbody>${lyrRowsHtml}</tbody>
          </table>
        </div>

        <div class="drawer-sec">
          <div class="drawer-sec-title"><span>SM Balance (${minMaxRatio} / ${meanMaxRatio}${corrTxt})</span></div>
          <table class="stats-table">
            <thead><tr><th>SM</th><th>Ops</th><th>Busy</th><th>gw</th><th>/Max</th></tr></thead>
            <tbody>${stragglerHtml}</tbody>
          </table>
        </div>
      `;

      body.querySelectorAll("tr[data-drawer-op]").forEach((tr) => {
        const op = Number(tr.dataset.drawerOp);
        tr.addEventListener("click", () => {
          if (visibleOps.size === 1 && visibleOps.has(op)) {
            visibleOps = new Set(DATA.ops.map((o) => o.op));
            visibleGwait = true;
          } else {
            visibleOps = new Set([op]);
          }
          renderOpChips();
          scheduleDrawMain();
        });
      });
      body.querySelectorAll("tr[data-drawer-lyr]").forEach((tr) => {
        const lyr = Number(tr.dataset.drawerLyr);
        const found = DATA.layerBounds.find((b) => b[0] === lyr);
        if (found) {
          tr.addEventListener("click", () => {
            const pad = Math.max(0.5, (found[2] - found[1]) * 0.05);
            tViewMin = found[1] - pad;
            tViewMax = found[2] + pad;
            scheduleDrawMain();
          });
        }
      });
      body.querySelectorAll("tr[data-drawer-sm]").forEach((tr) => {
        const sm = Number(tr.dataset.drawerSm);
        tr.addEventListener("click", () => {
          smViewMin = Math.max(0, sm - 6);
          smViewMax = Math.min(NUM_SMS, smViewMin + Math.min(NUM_SMS, 14));
          scheduleDrawMain();
        });
      });
    }

    // --- rAF Batched Redraw ---
    let _rafId = 0;
    function scheduleDrawMain() {
      if (_rafId) return;
      _rafId = requestAnimationFrame(() => {
        _rafId = 0;
        drawMain();
        drawMetrics();
        drawMinimap();
        drawOverlay();
        updateKpiBadge();
        if (drawerOpen) updateDrawer();
      });
    }

    // --- Hit-testing helper ---
    function hitTestAt(px, py) {
      const m = canvasEl._meta;
      if (!m || px < m.padL || px > m.padL + m.plotW || py < m.padT || py > m.padT + m.plotH) {
        return { sm: null, laneKey: null, row: null, t: null };
      }
      const t = tViewMin + ((px - m.padL) / m.plotW) * m.tSpan;
      const smFloat = smViewMin + ((py - m.padT) / m.plotH) * m.smSpan;
      const sm = Math.floor(smFloat);
      const lanes = activeLaneList();
      let laneKey = null;
      if (viewMode === "warp" && lanes.length > 0) {
        const frac = Math.min(0.999999, Math.max(0, smFloat - sm));
        const laneLayout = computeLaneLayout(lanes, 1);
        const found = laneLayout.find((ll) => frac >= ll.yRel && frac < ll.yRel + ll.hRel);
        laneKey = (found || laneLayout[laneLayout.length - 1]).key;
      }

      let hit = null;
      if (sm >= 0 && sm < NUM_SMS) {
        const rows = bySm[sm];
        for (let i = 0; i < rows.length; i++) {
          const r = rows[i];
          const [bLo, bHi] = rowBounds(r);
          if (bHi < t) continue;
          if (bLo > t) break;

          const opOn = visibleOps.has(r[R_OP]);
          if (viewMode === "warp") {
            if (!laneKey) continue;
            let sT = 0, eT = 0;
            if (laneKey === "K") { sT = r[R_KS]; eT = r[R_KE]; }
            else if (laneKey === "L") { sT = r[R_LS]; eT = r[R_LE]; }
            else if (laneKey === "M") { sT = r[R_MS]; eT = r[R_ME]; }
            else if (laneKey === "C") { [sT, eT] = consumerSpan(r); }
            else if (laneKey === "S") { sT = r[R_SS]; eT = r[R_SE]; }
            if (eT > sT && t >= sT && t <= eT) {
              const hasGw = r[R_GWE] > r[R_GWS] && r[R_GWS] >= sT;
              if (opOn || (laneKey === gwaitLaneForOp(r[R_OP]) && visibleGwait && hasGw && t >= r[R_GWS] && t <= r[R_GWE])) {
                hit = r;
                break;
              }
            }
          } else {
            const [sT, eT] = rowSmSpan(r);
            if (t >= sT && t <= eT) {
              const hasGw = r[R_GWE] > r[R_GWS];
              if (opOn || (visibleGwait && hasGw && t >= r[R_GWS] && t <= r[R_GWE])) {
                hit = r;
                break;
              }
            }
          }
        }
        return { sm, laneKey, row: hit, t };
      }
      return { sm: null, laneKey: null, row: null, t };
    }

    // --- Canvas Mouse & Wheel Interactions ---
    const canvasEl = document.getElementById("timeline");

    canvasEl.addEventListener("wheel", (e) => {
      e.preventDefault();
      const m = canvasEl._meta;
      if (!m) return;
      const rect = canvasEl.getBoundingClientRect();
      const px = e.clientX - rect.left;
      const py = e.clientY - rect.top;
      const factor = Math.exp(e.deltaY * 0.0016);

      if (e.ctrlKey || e.metaKey || e.altKey) {
        const fy = Math.max(0, Math.min(1, (py - m.padT) / m.plotH));
        const anchorSm = smViewMin + fy * m.smSpan;
        const newSpan = m.smSpan * factor;
        smViewMin = anchorSm - fy * newSpan;
        smViewMax = anchorSm + (1 - fy) * newSpan;
      } else {
        const fx = Math.max(0, Math.min(1, (px - m.padL) / m.plotW));
        const anchorT = tViewMin + fx * m.tSpan;
        const newSpan = m.tSpan * factor;
        tViewMin = anchorT - fx * newSpan;
        tViewMax = anchorT + (1 - fx) * newSpan;
      }
      scheduleDrawMain();
    }, { passive: false });

    canvasEl.addEventListener("mousedown", (e) => {
      if (e.button !== 0) return;
      const m = canvasEl._meta;
      if (!m) return;
      const rect = canvasEl.getBoundingClientRect();
      const px = e.clientX - rect.left;
      const py = e.clientY - rect.top;
      if (e.altKey || dragMode === "measure") {
        const cx = Math.max(m.padL, Math.min(m.padL + m.plotW, px));
        dragState = { kind: "measure", x0: cx, x1: cx, y0: py, moved: false };
      } else if (dragMode === "box" || e.shiftKey) {
        dragState = { kind: "box", x0: px, y0: py, x1: px, y1: py, moved: false };
      } else {
        dragState = {
          kind: "pan",
          startX: px,
          startY: py,
          origTMin: tViewMin,
          origTMax: tViewMax,
          origSmMin: smViewMin,
          origSmMax: smViewMax,
          moved: false,
        };
        canvasEl.classList.add("dragging");
      }
    });

    window.addEventListener("mousemove", (e) => {
      const m = canvasEl._meta;
      if (!m) return;
      const rect = canvasEl.getBoundingClientRect();
      const px = e.clientX - rect.left;
      const py = e.clientY - rect.top;

      if (dragState) {
        if (dragState.kind === "pan") {
          if (Math.hypot(px - dragState.startX, py - dragState.startY) >= 4) dragState.moved = true;
          if (dragState.moved) {
            const dt = -((px - dragState.startX) / m.plotW) * (dragState.origTMax - dragState.origTMin);
            const dsm = -((py - dragState.startY) / m.plotH) * (dragState.origSmMax - dragState.origSmMin);
            tViewMin = dragState.origTMin + dt;
            tViewMax = dragState.origTMax + dt;
            smViewMin = dragState.origSmMin + dsm;
            smViewMax = dragState.origSmMax + dsm;
            scheduleDrawMain();
          }
        } else if (dragState.kind === "measure") {
          dragState.x1 = Math.max(m.padL, Math.min(m.padL + m.plotW, px));
          if (Math.abs(dragState.x1 - dragState.x0) >= 4) dragState.moved = true;
          drawOverlay();
        } else {
          dragState.x1 = Math.max(m.padL, Math.min(m.padL + m.plotW, px));
          dragState.y1 = Math.max(m.padT, Math.min(m.padT + m.plotH, py));
          if (Math.hypot(dragState.x1 - dragState.x0, dragState.y1 - dragState.y0) >= 4) dragState.moved = true;
          drawOverlay();
        }
        return;
      }

      // Check hover over metrics strip too
      const metEl = document.getElementById("metrics");
      const metMeta = metEl._meta;
      if (showMetrics && metMeta) {
        const mRect = metEl.getBoundingClientRect();
        if (e.clientY >= mRect.top && e.clientY <= mRect.bottom && e.clientX >= mRect.left && e.clientX <= mRect.right) {
          const mpx = e.clientX - mRect.left;
          if (mpx >= metMeta.padL && mpx <= metMeta.padL + metMeta.plotW) {
            hoverTime = tViewMin + ((mpx - metMeta.padL) / metMeta.plotW) * metMeta.tSpan;
            hoverSm = null;
            hoverLane = null;
            hoverRow = null;
            drawOverlay();
            updateInspector();
            return;
          }
        }
      }

      const res = hitTestAt(px, py);
      hoverSm = res.sm;
      hoverLane = res.laneKey;
      hoverRow = res.row;
      hoverTime = res.t;
      drawOverlay();
      updateInspector();
    });

    window.addEventListener("mouseup", (e) => {
      if (!dragState) return;
      const m = canvasEl._meta;
      const rect = canvasEl.getBoundingClientRect();
      const px = e.clientX - rect.left;
      const py = e.clientY - rect.top;

      if (dragState.kind === "measure" && m) {
        if (dragState.moved) {
          const tA = tViewMin + ((dragState.x0 - m.padL) / m.plotW) * m.tSpan;
          const tB = tViewMin + ((dragState.x1 - m.padL) / m.plotW) * m.tSpan;
          measureRange = { t0: Math.min(tA, tB), t1: Math.max(tA, tB) };
        } else {
          measureRange = null;
        }
        dragState = null;
        drawOverlay();
        return;
      }

      if (dragState.kind === "box" && m && dragState.moved) {
        const bx0 = Math.min(dragState.x0, dragState.x1);
        const bx1 = Math.max(dragState.x0, dragState.x1);
        const by0 = Math.min(dragState.y0, dragState.y1);
        const by1 = Math.max(dragState.y0, dragState.y1);
        if (bx1 - bx0 >= 8) {
          tViewMin = tViewMin + ((bx0 - m.padL) / m.plotW) * m.tSpan;
          tViewMax = tViewMin + ((bx1 - bx0) / m.plotW) * m.tSpan;
        }
        if (by1 - by0 >= 10) {
          smViewMin = smViewMin + ((by0 - m.padT) / m.plotH) * m.smSpan;
          smViewMax = smViewMin + ((by1 - by0) / m.plotH) * m.smSpan;
        }
        dragState = null;
        scheduleDrawMain();
        return;
      }

      const wasClick = !dragState.moved;
      canvasEl.classList.remove("dragging");
      dragState = null;
      if (wasClick) {
        const res = hitTestAt(px, py);
        if (res.row) {
          pinnedRow = (pinnedRow === res.row) ? null : res.row;
          pinnedLane = pinnedRow ? res.laneKey : null;
        } else if (res.t !== null) {
          pinnedRow = null;
          pinnedLane = null;
        }
        drawOverlay();
        updateInspector();
      } else {
        scheduleDrawMain();
      }
    });

    // --- Minimap Pan & Double-click Layer Jump ---
    const miniEl = document.getElementById("minimap");
    let miniDragging = false;
    function panToMinimapX(clientX) {
      const m = miniEl._meta;
      if (!m) return;
      const rect = miniEl.getBoundingClientRect();
      const fx = Math.max(0, Math.min(1, (clientX - rect.left - m.padL) / m.plotW));
      const targetT = BASE_T_MIN + fx * (BASE_T_MAX - BASE_T_MIN);
      const span = tViewMax - tViewMin;
      tViewMin = targetT - span / 2;
      tViewMax = targetT + span / 2;
      scheduleDrawMain();
    }
    miniEl.addEventListener("mousedown", (e) => { miniDragging = true; panToMinimapX(e.clientX); });
    miniEl.addEventListener("dblclick", (e) => {
      const m = miniEl._meta;
      if (!m) return;
      const rect = miniEl.getBoundingClientRect();
      const fx = Math.max(0, Math.min(1, (e.clientX - rect.left - m.padL) / m.plotW));
      const targetT = BASE_T_MIN + fx * (BASE_T_MAX - BASE_T_MIN);
      const found = DATA.layerBounds.find((b) => targetT >= b[1] && targetT <= b[2]);
      if (found) {
        const pad = Math.max(0.5, (found[2] - found[1]) * 0.05);
        tViewMin = found[1] - pad;
        tViewMax = found[2] + pad;
        scheduleDrawMain();
      }
    });
    window.addEventListener("mousemove", (e) => { if (miniDragging) panToMinimapX(e.clientX); });
    window.addEventListener("mouseup", () => { miniDragging = false; });

    // --- Toolbar & Keyboard ---
    function zoomTime(factor) {
      const mid = (tViewMin + tViewMax) / 2;
      const half = ((tViewMax - tViewMin) / 2) * factor;
      tViewMin = mid - half;
      tViewMax = mid + half;
      scheduleDrawMain();
    }
    function zoomSms(factor) {
      const mid = (smViewMin + smViewMax) / 2;
      const half = ((smViewMax - smViewMin) / 2) * factor;
      smViewMin = mid - half;
      smViewMax = mid + half;
      scheduleDrawMain();
    }
    function resetView() {
      tViewMin = BASE_T_MIN;
      tViewMax = BASE_T_MAX;
      smViewMin = 0;
      smViewMax = NUM_SMS;
      scheduleDrawMain();
    }
    function toggleDrawer() {
      drawerOpen = !drawerOpen;
      document.getElementById("drawer").classList.toggle("is-open", drawerOpen);
      document.getElementById("btn-drawer").className = drawerOpen ? "btn btn-active" : "btn";
      scheduleDrawMain();
    }

    document.getElementById("btn-view").addEventListener("click", () => {
      viewMode = viewMode === "warp" ? "sm" : "warp";
      hoverRow = null;
      hoverLane = null;
      renderLaneChips();
      scheduleDrawMain();
      updateInspector();
    });
    document.getElementById("btn-zoom-in").addEventListener("click", () => zoomTime(0.6));
    document.getElementById("btn-zoom-out").addEventListener("click", () => zoomTime(1 / 0.6));
    document.getElementById("btn-sm-in").addEventListener("click", () => zoomSms(0.65));
    document.getElementById("btn-sm-out").addEventListener("click", () => zoomSms(1 / 0.65));
    document.getElementById("btn-reset").addEventListener("click", resetView);
    document.getElementById("btn-box").addEventListener("click", () => {
      dragMode = dragMode === "box" ? "pan" : "box";
      syncDragButtons();
    });
    document.getElementById("btn-measure").addEventListener("click", () => {
      dragMode = dragMode === "measure" ? "pan" : "measure";
      syncDragButtons();
    });
    document.getElementById("btn-metrics").addEventListener("click", (e) => {
      showMetrics = !showMetrics;
      e.currentTarget.className = showMetrics ? "btn btn-active" : "btn";
      scheduleDrawMain();
    });
    document.getElementById("btn-drawer").addEventListener("click", toggleDrawer);
    document.getElementById("kpi-badge").addEventListener("click", toggleDrawer);

    document.getElementById("seg-scope-view").addEventListener("click", () => {
      drawerScope = "view";
      document.getElementById("seg-scope-view").className = "seg-btn is-active";
      document.getElementById("seg-scope-full").className = "seg-btn";
      updateDrawer();
    });
    document.getElementById("seg-scope-full").addEventListener("click", () => {
      drawerScope = "full";
      document.getElementById("seg-scope-full").className = "seg-btn is-active";
      document.getElementById("seg-scope-view").className = "seg-btn";
      updateDrawer();
    });

    document.getElementById("btn-theme").addEventListener("click", () => {
      const root = document.documentElement;
      const isDark = root.dataset.theme === "dark" ||
        (!root.dataset.theme && window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
      root.dataset.theme = isDark ? "light" : "dark";
      refreshTheme();
      scheduleDrawMain();
    });

    document.getElementById("btn-ops-all").addEventListener("click", () => {
      visibleOps = new Set(DATA.ops.map((o) => o.op));
      visibleGwait = true;
      visibleLanes = new Set(["L", "M", "C", "S"]);
      renderOpChips();
      scheduleDrawMain();
    });
    document.getElementById("btn-ops-none").addEventListener("click", () => {
      visibleOps = new Set();
      visibleGwait = false;
      renderOpChips();
      scheduleDrawMain();
    });
    document.getElementById("chk-subphases").addEventListener("change", (e) => {
      showSubphases = e.target.checked;
      document.getElementById("subphase-legend").style.display = showSubphases ? "inline-flex" : "none";
      scheduleDrawMain();
    });
    document.getElementById("chk-ghost").addEventListener("change", (e) => {
      ghostHidden = e.target.checked;
      scheduleDrawMain();
    });

    window.addEventListener("keydown", (e) => {
      if (e.target && e.target.tagName === "INPUT") return;
      const tStep = (tViewMax - tViewMin) * 0.15;
      const smStep = Math.max(1, (smViewMax - smViewMin) * 0.15);
      if (e.key === "Escape") {
        pinnedRow = null;
        pinnedLane = null;
        measureRange = null;
        drawOverlay();
        updateInspector();
      }
      else if (e.key === "+" || e.key === "=") zoomTime(0.65);
      else if (e.key === "-") zoomTime(1 / 0.65);
      else if (e.key === "0" || e.key === "r" || e.key === "R") resetView();
      else if (e.key === "ArrowLeft") { tViewMin -= tStep; tViewMax -= tStep; scheduleDrawMain(); }
      else if (e.key === "ArrowRight") { tViewMin += tStep; tViewMax += tStep; scheduleDrawMain(); }
      else if (e.key === "ArrowUp") { smViewMin -= smStep; smViewMax -= smStep; scheduleDrawMain(); }
      else if (e.key === "ArrowDown") { smViewMin += smStep; smViewMax += smStep; scheduleDrawMain(); }
    });

    window.addEventListener("resize", scheduleDrawMain);
    if (window.matchMedia) {
      window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
        refreshTheme();
        scheduleDrawMain();
      });
    }

    refreshTheme();
    syncDragButtons();
    renderOpChips();
    drawMain();
    drawMetrics();
    drawMinimap();
    drawOverlay();
    updateKpiBadge();
  </script>
</body>
</html>
"""


def render_html(payload: dict[str, Any]) -> str:
    """Inject the extracted timeline JSON into the standalone HTML viewer."""
    json_str = json.dumps(payload, separators=(",", ":"))
    title_escaped = html_lib.escape(payload["meta"]["title"])
    return HTML_TEMPLATE.replace("__PAGE_TITLE__", title_escaped).replace("__DATA_JSON__", json_str)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a standalone zoomable color-blind-friendly megakernel warp/SM execution timeline HTML."
    )
    parser.add_argument("input", type=Path, help="Path to timings pickle (e.g., timings.pkl or timings_fine.pkl)")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output HTML path (default: <input_stem>_timeline.html beside input)",
    )
    parser.add_argument(
        "--clock-mhz",
        type=float,
        default=None,
        help="SM clock in MHz (default: auto-calibrate via %%globaltimer / CUDA events; pass 0 for raw clock64 cycles)",
    )
    parser.add_argument(
        "--layers",
        type=str,
        default=None,
        help="Optional layer filter like '1:2' or '0,1,-1' (default: all layers + LM head)",
    )
    parser.add_argument(
        "--view",
        choices=["warp", "sm"],
        default="warp",
        help="Initial view mode: 3-lane 'warp' (Loader/Consumer/Storer) or 1-lane 'sm' (default: warp)",
    )
    parser.add_argument("--title", type=str, default=None, help="Custom report title")
    parser.add_argument(
        "--seq-len",
        type=int,
        default=None,
        help="Override sequence length (seq_len = pos_id + 1) when not stored in the pickle",
    )
    parser.add_argument("--loader-start-slot", type=int, default=DEFAULT_LOADER_START, help="Loader start slot (default: 5)")
    parser.add_argument("--loader-end-slot", type=int, default=DEFAULT_LOADER_END, help="Loader end slot (default: 6)")
    parser.add_argument("--launcher-start-slot", type=int, default=DEFAULT_LAUNCHER_START, help="Launcher start slot (default: 7)")
    parser.add_argument("--launcher-end-slot", type=int, default=DEFAULT_LAUNCHER_END, help="Launcher end slot (default: 8)")
    parser.add_argument("--consumer-start-slot", type=int, default=DEFAULT_C0_START, help="Consumer start slot (default: 11)")
    parser.add_argument("--consumer-end-slot", type=int, default=DEFAULT_C0_END, help="Consumer end slot (default: 12)")
    parser.add_argument("--storer-start-slot", type=int, default=DEFAULT_STORER_START, help="Storer start slot (default: 9)")
    parser.add_argument("--storer-end-slot", type=int, default=DEFAULT_STORER_END, help="Storer end slot (default: 10)")
    parser.add_argument("--gwait-start-slot", type=int, default=DEFAULT_AT_GMEM_WAIT, help="gwait start slot (default: 44)")
    parser.add_argument("--gwait-end-slot", type=int, default=DEFAULT_DONE_GMEM_WAIT, help="gwait end slot (default: 45)")
    args = parser.parse_args()

    out_path = args.output or args.input.with_name(f"{args.input.stem}_timeline.html")
    data = load_timings_pickle(args.input)
    payload = extract_timeline(
        data=data,
        clock_mhz_arg=args.clock_mhz,
        layers_arg=args.layers,
        default_view=args.view,
        loader_start_slot=args.loader_start_slot,
        loader_end_slot=args.loader_end_slot,
        launcher_start_slot=args.launcher_start_slot,
        launcher_end_slot=args.launcher_end_slot,
        consumer_start_slot=args.consumer_start_slot,
        consumer_end_slot=args.consumer_end_slot,
        storer_start_slot=args.storer_start_slot,
        storer_end_slot=args.storer_end_slot,
        gw_start_slot=args.gwait_start_slot,
        gw_end_slot=args.gwait_end_slot,
        title=args.title,
        seq_len_arg=args.seq_len,
    )
    html_text = render_html(payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_text, encoding="utf-8")

    meta = payload["meta"]
    print(
        f"Exported {meta['totalOps']} ops across {meta['numSms']} SMs "
        f"({len(meta['layers'])} layer groups, view={meta['defaultView']}, seq_len={meta['seqLen']} (pos={meta['posId']}), "
        f"span {meta['tMin']:.2f} -> {meta['tMax']:.2f} {meta['unit']}, "
        f"clock={meta['clockMhz']} MHz [{meta['clockSource']}]) -> {out_path} ({len(html_text)} bytes)"
    )


if __name__ == "__main__":
    main()
