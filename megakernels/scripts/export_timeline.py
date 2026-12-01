#!/usr/bin/env python3
"""Export a standalone, zoomable, color-blind-friendly megakernel execution timeline HTML.

Reads a megakernel timing pickle produced by ``diff_test.py outfile=...`` or
custom timing scripts (both with and without ``torch`` installed) and writes a
zero-dependency HTML5 ``<canvas>`` timeline viewer with:
- Full multi-layer timeline by default (or filtered via ``--layers``)
- Continuous X/Y zoom, pan, rubber-band box zoom, and overview minimap
- Okabe-Ito / Paul Tol color-blind-friendly light & dark palettes
- Distinctive 45-degree dashed/hatched ``gwait`` stall pattern
- Click-to-toggle and double-click-to-solo operator pills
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
DEFAULT_CTRL_END = 4
DEFAULT_STORER_END = 10
DEFAULT_C0_START = 11
DEFAULT_AT_GMEM_WAIT = 44
DEFAULT_DONE_GMEM_WAIT = 45
DEFAULT_GLOBAL_NS = 68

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


def resolve_clock_mhz(
    data: dict[str, Any],
    timings: np.ndarray,
    instructions: np.ndarray,
    clock_mhz_arg: Optional[float],
    global_ns_slot: int = DEFAULT_GLOBAL_NS,
) -> tuple[float, str, Optional[float], str]:
    """Return ``(scale_divisor, unit, clock_mhz, clock_source)`` for timestamp conversion."""
    if clock_mhz_arg is not None:
        if clock_mhz_arg <= 0:
            return 1.0, "cyc", None, "raw clock64() cycles"
        return float(clock_mhz_arg), "µs", float(clock_mhz_arg), "explicit --clock-mhz"

    # Prefer built-in/custom %globaltimer slot if populated alongside clock64()
    if timings.shape[-1] > global_ns_slot:
        ratios: list[float] = []
        num_sms = instructions.shape[0]
        for sm in range(num_sms):
            valid = np.where(instructions[sm, :, 0] != 0)[0]
            if len(valid) == 0:
                continue
            li = int(valid[-1])
            c_last = int(timings[sm, li, DEFAULT_CTRL_END])
            ns_last = int(timings[sm, li, global_ns_slot])
            if c_last > 0 and ns_last > 0:
                ratios.append(c_last / (ns_last * 1e-3))
            for idx in valid:
                c2 = int(timings[sm, int(idx), DEFAULT_CTRL_END])
                n2 = int(timings[sm, int(idx), global_ns_slot])
                if c2 > 100_000 and n2 > 0:
                    ratios.append(c2 / (n2 * 1e-3))
        if ratios:
            mhz = float(np.median(ratios))
            return mhz, "µs", round(mhz, 2), "calibrated via %globaltimer"

    # Fall back to CUDA event total duration if recorded
    ev_us = data.get("event_times_us")
    if ev_us:
        max_cyc = int(timings[:, :, DEFAULT_CTRL_END].max())
        last_us = float(ev_us[-1])
        if max_cyc > 0 and last_us > 0:
            mhz = max_cyc / last_us
            return mhz, "µs", round(mhz, 2), "estimated via CUDA event"

    return 1.0, "cyc", None, "raw clock64() cycles"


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


def extract_timeline(
    data: dict[str, Any],
    clock_mhz_arg: Optional[float] = None,
    layers_arg: Optional[str] = None,
    start_slot: int = DEFAULT_C0_START,
    end_slot: int = DEFAULT_STORER_END,
    gw_start_slot: int = DEFAULT_AT_GMEM_WAIT,
    gw_end_slot: int = DEFAULT_DONE_GMEM_WAIT,
    title: Optional[str] = None,
) -> dict[str, Any]:
    """Extract normalized timeline payload for the standalone HTML viewer."""
    timings = np.asarray(data["timings"], dtype=np.int64)
    instructions = np.asarray(data["instructions"], dtype=np.int64)
    scale, unit, clock_mhz, clock_source = resolve_clock_mhz(
        data, timings, instructions, clock_mhz_arg
    )
    selected_layers = parse_layers_arg(layers_arg)

    num_sms, max_instrs, _ = instructions.shape
    rows: list[list[Any]] = []
    op_counts: Counter[int] = Counter()
    layer_spans: dict[int, list[float]] = defaultdict(lambda: [float("inf"), float("-inf")])

    for sm in range(num_sms):
        for i in range(max_instrs):
            ins_row = instructions[sm, i]
            op = int(ins_row[0])
            if op == 0:
                continue
            iters, layer = instr_iters_and_layer(ins_row)
            if selected_layers is not None and layer not in selected_layers:
                continue

            r = timings[sm, i]
            s_raw = int(r[start_slot]) if int(r[start_slot]) > 0 else int(r[DEFAULT_CTRL_START])
            e_raw = int(r[end_slot]) if int(r[end_slot]) > 0 else int(r[DEFAULT_CTRL_END])
            if e_raw <= s_raw:
                continue

            gw_s_raw = int(r[gw_start_slot])
            gw_e_raw = int(r[gw_end_slot])
            if gw_s_raw > 0 and gw_e_raw > gw_s_raw:
                gw_s = round(gw_s_raw / scale, 2)
                gw_e = round(gw_e_raw / scale, 2)
            else:
                gw_s = 0.0
                gw_e = 0.0

            s_val = round(s_raw / scale, 2)
            e_val = round(e_raw / scale, 2)
            rows.append([sm, op, iters, s_val, gw_s, gw_e, e_val, layer])
            op_counts[op] += 1

            if s_val < layer_spans[layer][0]:
                layer_spans[layer][0] = s_val
            if e_val > layer_spans[layer][1]:
                layer_spans[layer][1] = e_val

    if not rows:
        raise ValueError("No valid timed non-noop instructions matched the filter.")

    t_min = min(r[3] for r in rows)
    t_max = max(r[6] for r in rows)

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

    return {
        "meta": {
            "title": title or "Megakernel Execution Timeline",
            "numSms": int(num_sms),
            "totalOps": len(rows),
            "unit": unit,
            "clockMhz": clock_mhz,
            "clockSource": clock_source,
            "tMin": round(t_min, 2),
            "tMax": round(t_max, 2),
            "posId": data.get("pos_id"),
            "layers": [b[0] for b in layer_bounds],
        },
        "ops": present_ops,
        "layerBounds": layer_bounds,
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
    .title-group { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; min-width: 0; }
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
    .op-count { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; color: var(--muted); font-weight: 500; }

    .toggle-inline {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-size: 12px;
      color: var(--muted);
      cursor: pointer;
      user-select: none;
      margin-left: auto;
    }

    .minimap-wrap {
      height: 44px;
      background: var(--bg);
      border-bottom: 1px solid var(--border);
      flex-shrink: 0;
      position: relative;
    }
    #minimap { width: 100%; height: 100%; display: block; cursor: pointer; }

    .main-wrap {
      flex: 1;
      min-height: 0;
      position: relative;
      background: var(--bg);
    }
    #timeline { width: 100%; height: 100%; display: block; cursor: grab; }
    #timeline.mode-box { cursor: crosshair; }
    #timeline.dragging { cursor: grabbing; }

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
      min-height: 34px;
    }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
    .hint { color: var(--muted); font-size: 11px; }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="title-group">
      <h1 class="title" id="doc-title"></h1>
      <span class="badge" id="meta-badges"></span>
      <span class="badge" id="view-badge"></span>
    </div>
    <div class="controls">
      <button class="btn" id="btn-zoom-in" title="Zoom in time (+)">Zoom +</button>
      <button class="btn" id="btn-zoom-out" title="Zoom out time (-)">Zoom −</button>
      <button class="btn" id="btn-sm-in" title="Zoom in SMs (fewer rows)">SM +</button>
      <button class="btn" id="btn-sm-out" title="Zoom out SMs (more rows)">SM −</button>
      <button class="btn" id="btn-box" title="Toggle Drag Pan vs. Rubber-band Box Zoom">Drag: Pan</button>
      <button class="btn" id="btn-reset" title="Reset X & Y zoom (0 / r)">Reset View</button>
      <button class="btn" id="btn-theme" title="Toggle Light / Dark theme">Light / Dark</button>
    </div>
  </header>

  <div class="opbar" id="opbar">
    <span class="opbar-label">Operators:</span>
    <div id="op-chips" style="display:flex; flex-wrap:wrap; align-items:center; gap:5px;"></div>
    <button class="btn" id="btn-ops-all" style="padding:3px 8px;">All</button>
    <button class="btn" id="btn-ops-none" style="padding:3px 8px;">Clear</button>
    <label class="toggle-inline" title="Show toggled-off operators faintly at 6% opacity for context">
      <input type="checkbox" id="chk-ghost" />
      <span>Ghost hidden</span>
    </label>
  </div>

  <div class="minimap-wrap">
    <canvas id="minimap"></canvas>
  </div>

  <div class="main-wrap">
    <canvas id="timeline"></canvas>
  </div>

  <footer class="statusbar">
    <div id="inspector">Hover any bar or SM row to inspect timings · Click an operator pill above to toggle · Double-click to solo</div>
    <div class="hint">Wheel: Zoom Time · Ctrl/Alt+Wheel: Zoom SMs · Drag: Pan (or Box Zoom w/ Shift / Drag toggle) · Keys: +/-/Arrows/0</div>
  </footer>

  <script>
    const DATA = __DATA_JSON__;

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

    document.getElementById("doc-title").textContent = META.title;
    document.getElementById("meta-badges").textContent =
      `${NUM_SMS} SMs · ${META.totalOps.toLocaleString()} ops · ${META.layers.length} groups` +
      (META.clockMhz ? ` · ${META.clockMhz} MHz (${META.clockSource})` : ` · ${META.clockSource}`) +
      (META.posId !== null && META.posId !== undefined ? ` · pos=${META.posId}` : "");

    const OP_META = {};
    const bySm = Array.from({ length: NUM_SMS }, () => []);
    DATA.ops.forEach((o) => { OP_META[o.op] = o; });
    DATA.rows.forEach((r) => {
      if (r[0] >= 0 && r[0] < NUM_SMS) bySm[r[0]].push(r);
    });

    // State
    let visibleOps = new Set(DATA.ops.map((o) => o.op));
    let visibleGwait = true;
    let ghostHidden = false;
    let boxZoomMode = false;

    let tViewMin = BASE_T_MIN;
    let tViewMax = BASE_T_MAX;
    let smViewMin = 0;
    let smViewMax = NUM_SMS; // exclusive float [0..NUM_SMS]

    let hoverSm = null;
    let hoverRow = null;
    let hoverTime = null;
    let dragState = null;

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

    function makeGwaitPattern(ctx, baseCol, stripeCol) {
      const tile = document.createElement("canvas");
      tile.width = 8;
      tile.height = 8;
      const tctx = tile.getContext("2d");
      tctx.fillStyle = baseCol;
      tctx.fillRect(0, 0, 8, 8);
      tctx.strokeStyle = stripeCol;
      tctx.lineWidth = 2.6;
      tctx.beginPath();
      tctx.moveTo(-2, 6); tctx.lineTo(6, -2);
      tctx.moveTo(0, 8); tctx.lineTo(8, 0);
      tctx.moveTo(2, 10); tctx.lineTo(10, 2);
      tctx.stroke();
      return ctx.createPattern(tile, "repeat");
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

      const minSmSpan = Math.min(NUM_SMS, 6);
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
    }

    // --- Clickable Operator Pills ---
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
          drawMain();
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
          drawMain();
        });
      });

      const gwBtn = document.getElementById("chip-gwait");
      gwBtn.addEventListener("click", () => {
        visibleGwait = !visibleGwait;
        renderOpChips();
        drawMain();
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
        drawMain();
      });
    }

    // --- Minimap ---
    function drawMinimap() {
      const canvas = document.getElementById("minimap");
      const wrap = canvas.parentElement;
      const cssW = Math.max(300, wrap.clientWidth);
      const cssH = Math.max(36, wrap.clientHeight);
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.floor(cssW * dpr);
      canvas.height = Math.floor(cssH * dpr);
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const bg = cssVar("--bg");
      const fg = cssVar("--fg");
      const muted = cssVar("--muted");
      const border = cssVar("--border");
      const accent = cssVar("--accent");
      const surf2 = cssVar("--surface-2");

      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, cssW, cssH);

      const padL = 56, padR = 14;
      const plotW = Math.max(10, cssW - padL - padR);
      const xOf = (t) => padL + ((t - BASE_T_MIN) / (BASE_T_MAX - BASE_T_MIN)) * plotW;

      ctx.font = "10px sans-serif";
      ctx.textBaseline = "middle";
      let lastLblX = -Infinity;
      DATA.layerBounds.forEach(([lyr, t0, t1], idx) => {
        const x0 = xOf(t0);
        const x1 = xOf(t1);
        ctx.fillStyle = idx % 2 === 0 ? surf2 : bg;
        ctx.fillRect(x0, 4, Math.max(1, x1 - x0), cssH - 8);
        ctx.strokeStyle = border;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(Math.round(x1) + 0.5, 4);
        ctx.lineTo(Math.round(x1) + 0.5, cssH - 4);
        ctx.stroke();

        const cx = (x0 + x1) / 2;
        if (cx - lastLblX >= 22) {
          ctx.fillStyle = muted;
          ctx.textAlign = "center";
          ctx.fillText(layerShort(lyr), cx, cssH / 2);
          lastLblX = cx;
        }
      });

      // Dim outside current viewport
      const vx0 = xOf(tViewMin);
      const vx1 = xOf(tViewMax);
      ctx.fillStyle = fg;
      ctx.globalAlpha = 0.08;
      if (vx0 > padL) ctx.fillRect(padL, 2, vx0 - padL, cssH - 4);
      if (vx1 < padL + plotW) ctx.fillRect(vx1, 2, padL + plotW - vx1, cssH - 4);
      ctx.globalAlpha = 1.0;

      // Active viewport frame
      ctx.strokeStyle = accent;
      ctx.lineWidth = 2;
      ctx.strokeRect(vx0, 2, Math.max(4, vx1 - vx0), cssH - 4);

      ctx.fillStyle = muted;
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

    // --- Main Timeline Canvas ---
    function drawMain() {
      clampView();
      updateViewBadge();
      drawMinimap();

      const canvas = document.getElementById("timeline");
      const wrap = canvas.parentElement;
      const cssW = Math.max(320, wrap.clientWidth);
      const cssH = Math.max(200, wrap.clientHeight);
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.floor(cssW * dpr);
      canvas.height = Math.floor(cssH * dpr);
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const bg = cssVar("--bg");
      const fg = cssVar("--fg");
      const muted = cssVar("--muted");
      const border = cssVar("--border");
      const accent = cssVar("--accent");
      const gwaitCol = cssVar("--gwait");
      const gwaitStripe = cssVar("--gwait-stripe");
      const gwaitPattern = makeGwaitPattern(ctx, gwaitCol, gwaitStripe);
      const opColors = {};
      DATA.ops.forEach((o) => { opColors[o.op] = cssVar(o.colorVar); });

      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, cssW, cssH);

      const padL = 56, padR = 14, padT = 26, padB = 26;
      const plotW = Math.max(10, cssW - padL - padR);
      const plotH = Math.max(10, cssH - padT - padB);
      const tSpan = tViewMax - tViewMin;
      const smSpan = smViewMax - smViewMin;
      const rowH = plotH / smSpan;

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
        ctx.strokeStyle = border;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x, padT);
        ctx.lineTo(x, padT + plotH);
        ctx.stroke();

        ctx.fillStyle = muted;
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
          ctx.strokeStyle = accent;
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
            ctx.fillStyle = fg;
            ctx.textAlign = "center";
            ctx.fillText(lbl, cx, 13);
            lastLayerX = cx;
          }
        }
      });
      ctx.restore();

      // Clip bars strictly to plot area
      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, padT, plotW, plotH);
      ctx.clip();

      const smLo = Math.max(0, Math.floor(smViewMin));
      const smHi = Math.min(NUM_SMS - 1, Math.ceil(smViewMax) - 1);
      const barH = Math.max(1.2, rowH - (rowH >= 6 ? 2 : (rowH >= 3 ? 0.6 : 0.25)));
      const gwaitSoloMode = visibleOps.size === 0 && visibleGwait;
      const showText = rowH >= 11;

      ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textBaseline = "middle";
      ctx.textAlign = "center";

      for (let sm = smLo; sm <= smHi; sm++) {
        const y = yOfSm(sm) + (rowH - barH) / 2;
        const rows = bySm[sm];
        for (let idx = 0; idx < rows.length; idx++) {
          const r = rows[idx];
          const op = r[1], sVal = r[3], gwS = r[4], gwE = r[5], eVal = r[6];
          if (eVal < tViewMin || sVal > tViewMax) continue;

          const opOn = visibleOps.has(op);
          const hasGw = gwE > gwS && gwS >= sVal;
          const gwOn = visibleGwait && (opOn || visibleOps.size === 0);

          if (!opOn && !(hasGw && gwOn) && !ghostHidden) continue;

          const x0 = xOf(sVal);
          const x1 = xOf(eVal);
          const fullW = Math.max(1, x1 - x0);
          const col = opColors[op] || muted;

          if (hasGw) {
            const xg0 = xOf(gwS);
            const xg1 = xOf(gwE);
            const opAlpha = opOn ? 0.94 : (ghostHidden ? 0.06 : 0);
            if (opAlpha > 0) {
              ctx.globalAlpha = opAlpha;
              ctx.fillStyle = col;
              if (xg0 > x0) ctx.fillRect(x0, y, Math.max(1, xg0 - x0), barH);
              if (x1 > xg1) ctx.fillRect(xg1, y, Math.max(1, x1 - xg1), barH);
            }

            const gwAlpha = gwOn ? 1.0 : (ghostHidden ? 0.06 : 0);
            if (gwAlpha > 0) {
              const gwW = Math.max(1.2, xg1 - xg0);
              ctx.globalAlpha = gwAlpha;
              ctx.fillStyle = gwaitPattern;
              ctx.fillRect(xg0, y, gwW, barH);
              if ((gwaitSoloMode || rowH >= 7) && gwW >= 2) {
                ctx.strokeStyle = gwaitCol;
                ctx.lineWidth = 0.75;
                ctx.strokeRect(xg0, y, gwW, barH);
              }
            }
          } else {
            const opAlpha = opOn ? 0.94 : (ghostHidden ? 0.06 : 0);
            if (opAlpha > 0) {
              ctx.globalAlpha = opAlpha;
              ctx.fillStyle = col;
              ctx.fillRect(x0, y, fullW, barH);
            }
          }

          if (showText && opOn && fullW >= 44) {
            const visX0 = Math.max(padL, x0);
            const visX1 = Math.min(padL + plotW, x1);
            if (visX1 - visX0 >= 44) {
              ctx.globalAlpha = 0.95;
              ctx.fillStyle = fg;
              const txt = `${OP_META[op] ? OP_META[op].short : op} ${r[2]}`;
              ctx.fillText(txt, (visX0 + visX1) / 2, y + barH / 2);
            }
          }
        }
      }
      ctx.globalAlpha = 1.0;

      // Hovered SM row outline
      if (hoverSm !== null && hoverSm >= smViewMin - 1 && hoverSm <= smViewMax) {
        const hy = yOfSm(hoverSm);
        ctx.strokeStyle = fg;
        ctx.lineWidth = 1.25;
        ctx.strokeRect(padL, hy, plotW, Math.max(2, rowH));
      }

      // Active box-zoom rubber band
      if (dragState && dragState.kind === "box") {
        const bx = Math.min(dragState.x0, dragState.x1);
        const by = Math.min(dragState.y0, dragState.y1);
        const bw = Math.abs(dragState.x1 - dragState.x0);
        const bh = Math.abs(dragState.y1 - dragState.y0);
        ctx.fillStyle = accent;
        ctx.globalAlpha = 0.14;
        ctx.fillRect(bx, by, bw, bh);
        ctx.globalAlpha = 1.0;
        ctx.strokeStyle = accent;
        ctx.lineWidth = 1.5;
        ctx.strokeRect(bx, by, bw, bh);
      }
      ctx.restore();

      // Y-axis SM labels without overlap
      ctx.fillStyle = muted;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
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

      // Plot frame
      ctx.strokeStyle = border;
      ctx.lineWidth = 1;
      ctx.strokeRect(padL + 0.5, padT + 0.5, plotW - 1, plotH - 1);

      canvas._meta = { padL, padT, padR, padB, plotW, plotH, tSpan, smSpan, rowH };
    }

    function updateInspector() {
      const el = document.getElementById("inspector");
      if (hoverSm === null || hoverTime === null) {
        el.innerHTML = "Hover any bar or SM row to inspect timings · Click an operator pill above to toggle · Double-click to solo";
        return;
      }
      if (hoverRow) {
        const [sm, op, iters, sVal, gwS, gwE, eVal, layer] = hoverRow;
        const name = OP_META[op] ? OP_META[op].name : `Op_${op}`;
        const dur = (eVal - sVal).toFixed(2);
        const gwDur = gwE > gwS ? (gwE - gwS).toFixed(2) : "0.00";
        const gwDetail = gwE > gwS ? ` (${gwS.toFixed(2)}→${gwE.toFixed(2)})` : "";
        el.innerHTML = `
          <span class="mono"><strong>SM ${sm}</strong> · ${layerLabel(layer)} · <strong>${name}</strong> (${iters} it)</span>
          <span class="mono"> · ${sVal.toFixed(2)} → ${eVal.toFixed(2)} ${UNIT} (dur <strong>${dur} ${UNIT}</strong>)</span>
          <span class="mono"> · <strong style="color:var(--gwait)">gwait ${gwDur} ${UNIT}</strong>${gwDetail}</span>
          <span class="mono muted"> · Cursor ${hoverTime.toFixed(2)} ${UNIT}</span>
        `;
      } else {
        const count = bySm[hoverSm] ? bySm[hoverSm].length : 0;
        el.innerHTML = `
          <span class="mono"><strong>SM ${hoverSm}</strong> (${count} ops total) · Cursor ${hoverTime.toFixed(2)} ${UNIT}</span>
        `;
      }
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
      drawMain();
    }, { passive: false });

    canvasEl.addEventListener("mousedown", (e) => {
      if (e.button !== 0) return;
      const m = canvasEl._meta;
      if (!m) return;
      const rect = canvasEl.getBoundingClientRect();
      const px = e.clientX - rect.left;
      const py = e.clientY - rect.top;
      if (boxZoomMode || e.shiftKey) {
        dragState = { kind: "box", x0: px, y0: py, x1: px, y1: py };
      } else {
        dragState = {
          kind: "pan",
          startX: px,
          startY: py,
          origTMin: tViewMin,
          origTMax: tViewMax,
          origSmMin: smViewMin,
          origSmMax: smViewMax,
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
          const dt = -((px - dragState.startX) / m.plotW) * (dragState.origTMax - dragState.origTMin);
          const dsm = -((py - dragState.startY) / m.plotH) * (dragState.origSmMax - dragState.origSmMin);
          tViewMin = dragState.origTMin + dt;
          tViewMax = dragState.origTMax + dt;
          smViewMin = dragState.origSmMin + dsm;
          smViewMax = dragState.origSmMax + dsm;
          drawMain();
        } else {
          dragState.x1 = Math.max(m.padL, Math.min(m.padL + m.plotW, px));
          dragState.y1 = Math.max(m.padT, Math.min(m.padT + m.plotH, py));
          drawMain();
        }
        return;
      }

      if (px < m.padL || px > m.padL + m.plotW || py < m.padT || py > m.padT + m.plotH) {
        if (hoverSm !== null) {
          hoverSm = null;
          hoverRow = null;
          hoverTime = null;
          drawMain();
          updateInspector();
        }
        return;
      }

      const t = tViewMin + ((px - m.padL) / m.plotW) * m.tSpan;
      const sm = Math.floor(smViewMin + ((py - m.padT) / m.plotH) * m.smSpan);
      let hit = null;
      if (sm >= 0 && sm < NUM_SMS) {
        const rows = bySm[sm];
        for (let i = 0; i < rows.length; i++) {
          const r = rows[i];
          if (t >= r[3] && t <= r[6]) {
            const opOn = visibleOps.has(r[1]);
            const hasGw = r[5] > r[4];
            if (opOn || (visibleGwait && hasGw && t >= r[4] && t <= r[5])) {
              hit = r;
              break;
            }
          }
        }
        hoverSm = sm;
      } else {
        hoverSm = null;
      }
      hoverRow = hit;
      hoverTime = t;
      drawMain();
      updateInspector();
    });

    window.addEventListener("mouseup", () => {
      if (!dragState) return;
      const m = canvasEl._meta;
      if (dragState.kind === "box" && m) {
        const bx0 = Math.min(dragState.x0, dragState.x1);
        const bx1 = Math.max(dragState.x0, dragState.x1);
        const by0 = Math.min(dragState.y0, dragState.y1);
        const by1 = Math.max(dragState.y0, dragState.y1);
        if (bx1 - bx0 >= 8) {
          const newT0 = tViewMin + ((bx0 - m.padL) / m.plotW) * m.tSpan;
          const newT1 = tViewMin + ((bx1 - m.padL) / m.plotW) * m.tSpan;
          tViewMin = newT0;
          tViewMax = newT1;
        }
        if (by1 - by0 >= 10) {
          const newSm0 = smViewMin + ((by0 - m.padT) / m.plotH) * m.smSpan;
          const newSm1 = smViewMin + ((by1 - m.padT) / m.plotH) * m.smSpan;
          smViewMin = newSm0;
          smViewMax = newSm1;
        }
      }
      canvasEl.classList.remove("dragging");
      dragState = null;
      drawMain();
    });

    // --- Minimap Pan ---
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
      drawMain();
    }
    miniEl.addEventListener("mousedown", (e) => { miniDragging = true; panToMinimapX(e.clientX); });
    window.addEventListener("mousemove", (e) => { if (miniDragging) panToMinimapX(e.clientX); });
    window.addEventListener("mouseup", () => { miniDragging = false; });

    // --- Toolbar & Keyboard ---
    function zoomTime(factor) {
      const mid = (tViewMin + tViewMax) / 2;
      const half = ((tViewMax - tViewMin) / 2) * factor;
      tViewMin = mid - half;
      tViewMax = mid + half;
      drawMain();
    }
    function zoomSms(factor) {
      const mid = (smViewMin + smViewMax) / 2;
      const half = ((smViewMax - smViewMin) / 2) * factor;
      smViewMin = mid - half;
      smViewMax = mid + half;
      drawMain();
    }
    function resetView() {
      tViewMin = BASE_T_MIN;
      tViewMax = BASE_T_MAX;
      smViewMin = 0;
      smViewMax = NUM_SMS;
      drawMain();
    }

    document.getElementById("btn-zoom-in").addEventListener("click", () => zoomTime(0.6));
    document.getElementById("btn-zoom-out").addEventListener("click", () => zoomTime(1 / 0.6));
    document.getElementById("btn-sm-in").addEventListener("click", () => zoomSms(0.65));
    document.getElementById("btn-sm-out").addEventListener("click", () => zoomSms(1 / 0.65));
    document.getElementById("btn-reset").addEventListener("click", resetView);
    document.getElementById("btn-box").addEventListener("click", (e) => {
      boxZoomMode = !boxZoomMode;
      e.currentTarget.textContent = boxZoomMode ? "Drag: Box Zoom" : "Drag: Pan";
      e.currentTarget.className = boxZoomMode ? "btn btn-active" : "btn";
      canvasEl.classList.toggle("mode-box", boxZoomMode);
    });
    document.getElementById("btn-theme").addEventListener("click", () => {
      const root = document.documentElement;
      const isDark = root.dataset.theme === "dark" ||
        (!root.dataset.theme && window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
      root.dataset.theme = isDark ? "light" : "dark";
      drawMain();
    });

    document.getElementById("btn-ops-all").addEventListener("click", () => {
      visibleOps = new Set(DATA.ops.map((o) => o.op));
      visibleGwait = true;
      renderOpChips();
      drawMain();
    });
    document.getElementById("btn-ops-none").addEventListener("click", () => {
      visibleOps = new Set();
      visibleGwait = false;
      renderOpChips();
      drawMain();
    });
    document.getElementById("chk-ghost").addEventListener("change", (e) => {
      ghostHidden = e.target.checked;
      drawMain();
    });

    window.addEventListener("keydown", (e) => {
      if (e.target && e.target.tagName === "INPUT") return;
      const tStep = (tViewMax - tViewMin) * 0.15;
      const smStep = Math.max(1, (smViewMax - smViewMin) * 0.15);
      if (e.key === "+" || e.key === "=") zoomTime(0.65);
      else if (e.key === "-") zoomTime(1 / 0.65);
      else if (e.key === "0" || e.key === "r" || e.key === "R") resetView();
      else if (e.key === "ArrowLeft") { tViewMin -= tStep; tViewMax -= tStep; drawMain(); }
      else if (e.key === "ArrowRight") { tViewMin += tStep; tViewMax += tStep; drawMain(); }
      else if (e.key === "ArrowUp") { smViewMin -= smStep; smViewMax -= smStep; drawMain(); }
      else if (e.key === "ArrowDown") { smViewMin += smStep; smViewMax += smStep; drawMain(); }
    });

    window.addEventListener("resize", drawMain);
    if (window.matchMedia) {
      window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", drawMain);
    }

    renderOpChips();
    drawMain();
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
        description="Export a standalone zoomable color-blind-friendly megakernel execution timeline HTML from a timing pickle."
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
    parser.add_argument("--title", type=str, default=None, help="Custom report title")
    parser.add_argument("--start-slot", type=int, default=DEFAULT_C0_START, help="Start timing slot (default: 11 = C0_START)")
    parser.add_argument("--end-slot", type=int, default=DEFAULT_STORER_END, help="End timing slot (default: 10 = STORER_END)")
    parser.add_argument("--gwait-start-slot", type=int, default=DEFAULT_AT_GMEM_WAIT, help="gwait start slot (default: 44)")
    parser.add_argument("--gwait-end-slot", type=int, default=DEFAULT_DONE_GMEM_WAIT, help="gwait end slot (default: 45)")
    args = parser.parse_args()

    out_path = args.output or args.input.with_name(f"{args.input.stem}_timeline.html")
    data = load_timings_pickle(args.input)
    payload = extract_timeline(
        data=data,
        clock_mhz_arg=args.clock_mhz,
        layers_arg=args.layers,
        start_slot=args.start_slot,
        end_slot=args.end_slot,
        gw_start_slot=args.gwait_start_slot,
        gw_end_slot=args.gwait_end_slot,
        title=args.title,
    )
    html_text = render_html(payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_text, encoding="utf-8")

    meta = payload["meta"]
    print(
        f"Exported {meta['totalOps']} ops across {meta['numSms']} SMs "
        f"({len(meta['layers'])} layer groups, span {meta['tMin']:.2f} -> {meta['tMax']:.2f} {meta['unit']}, "
        f"clock={meta['clockMhz']} MHz [{meta['clockSource']}]) -> {out_path} ({len(html_text)} bytes)"
    )


if __name__ == "__main__":
    main()
