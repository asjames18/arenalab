#!/usr/bin/env python3
"""ArenaLab v0.1 Core Engine — Zero-dependency ML Memory Arena Optimizer.

Chains compiled C++20 `minpeak` (exact/anytime minimum-peak-memory DAG scheduler)
and `fast_minimalloc` (exact static memory arena offset packer), with:
  - Pure-Python `.onnx` binary protobuf wire parser (zero pip dependencies)
  - `.dag` (MODel_opt / minpeak) and `.json` graph parsers
  - Realistic built-in ML presets (Inception Edge, UNet Skip, MoE Transformer, ICML'24)
  - Independent topological + logical-peak + 2D overlap + alignment verifier
  - Exporters: C99/C++20 `arena_plan.h`, `schedule.json`, standalone SVG comparison
"""

from __future__ import annotations

import base64
import csv
import html
import json
import os
import struct
import subprocess
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parent
MINPEAK_BIN = APP_ROOT / "bin" / "minpeak"
FAST_MINIMALLOC_BIN = APP_ROOT / "bin" / "fast_minimalloc"
ICML24_DAG = APP_ROOT / "examples" / "rand_graph_sparse_1000_1.dag"

# ONNX TensorProto.DataType -> bytes per element
ONNX_DTYPE_BYTES: dict[int, int] = {
    1: 4,   # FLOAT (fp32)
    2: 1,   # UINT8
    3: 1,   # INT8
    4: 2,   # UINT16
    5: 2,   # INT16
    6: 4,   # INT32
    7: 8,   # INT64
    9: 1,   # BOOL
    10: 2,  # FLOAT16
    11: 8,  # DOUBLE
    12: 4,  # UINT32
    13: 8,  # UINT64
    16: 2,  # BFLOAT16
}


@dataclass
class GraphModel:
    name: str
    description: str
    unit: str  # "bytes" or "units"
    n_nodes: int
    node_names: list[str]
    # Each tensor: (src_node, size, dst_nodes, tensor_name)
    tensors: list[tuple[int, int, list[int], str]]
    default_budget: int = 0


# ---------------------------------------------------------------------------
# Built-in realistic ML presets
# ---------------------------------------------------------------------------

def _build_inception_edge() -> GraphModel:
    """Multi-branch Inception/MobileNet-style edge vision CNN (bytes)."""
    KB = 1024
    node_names: list[str] = ["Stem_Conv3x3"]
    tensors: list[tuple[int, int, list[int], str]] = []
    prev = 0
    prev_size = 128 * KB
    prev_name = "stem_act"

    for stage in range(4):
        scale = max(16, 128 // (2**stage))
        branch_outs: list[tuple[int, int, str]] = []
        branch_starts: list[int] = []
        for b in range(4):
            b_depth = 2 + (b % 3)
            cur = len(node_names)
            node_names.append(f"S{stage}_B{b}_Conv0")
            branch_starts.append(cur)
            for d in range(b_depth - 1):
                nxt = len(node_names)
                op_kind = "DWConv" if d == 0 else "PWConv"
                node_names.append(f"S{stage}_B{b}_{op_kind}{d+1}")
                sz = scale * (2 if b >= 2 else 1) * (2 if d == 0 else 1) * KB
                tensors.append((cur, sz, [nxt], f"s{stage}_b{b}_act{d}"))
                cur = nxt
            branch_outs.append((cur, scale * (2 if b == 3 else 1) * KB, f"s{stage}_b{b}_out"))

        tensors.append((prev, prev_size, branch_starts, prev_name))
        concat = len(node_names)
        node_names.append(f"S{stage}_Concat")
        for bo, bsz, bname in branch_outs:
            tensors.append((bo, bsz, [concat], bname))
        prev = concat
        prev_size = scale * 4 * KB
        prev_name = f"s{stage}_concat_act"

    head = len(node_names)
    node_names.append("Classifier_Head")
    tensors.append((prev, prev_size, [head], prev_name))
    return GraphModel(
        name="inception_edge",
        description="Edge Multi-Branch Vision CNN (4 Inception stages, parallel conv branches, FP16/INT8 activations)",
        unit="bytes",
        n_nodes=len(node_names),
        node_names=node_names,
        tensors=tensors,
        default_budget=1280 * KB,
    )


def _build_unet_skip_edge() -> GraphModel:
    """Multi-scale UNet with dual-path skip connections (bytes)."""
    KB = 1024
    node_names: list[str] = ["Input_Norm"]
    tensors: list[tuple[int, int, list[int], str]] = []
    enc_nodes: list[tuple[int, int]] = []
    enc_sizes = [256, 192, 128, 96, 64]
    prev = 0

    for i, sz in enumerate(enc_sizes):
        c1 = len(node_names); node_names.append(f"Enc{i}_ConvA")
        c2 = len(node_names); node_names.append(f"Enc{i}_ConvB")
        fuse = len(node_names); node_names.append(f"Enc{i}_Fuse")
        tensors.append((prev, sz * KB, [c1, c2], f"enc{i}_in"))
        tensors.append((c1, sz * KB, [fuse], f"enc{i}_convA"))
        tensors.append((c2, sz * KB, [fuse], f"enc{i}_convB"))
        enc_nodes.append((fuse, sz))
        prev = fuse

    bn = len(node_names); node_names.append("Bottleneck_Attn")
    tensors.append((prev, 64 * KB, [bn], "bottleneck_in"))
    prev = bn

    for i in reversed(range(len(enc_sizes))):
        up = len(node_names); node_names.append(f"Dec{i}_Upsample")
        d1 = len(node_names); node_names.append(f"Dec{i}_ConvA")
        d2 = len(node_names); node_names.append(f"Dec{i}_ConvB")
        out = len(node_names); node_names.append(f"Dec{i}_Merge")
        sz = enc_sizes[i]
        tensors.append((prev, max(64, sz // 2) * KB, [up], f"dec{i}_prev"))
        enc_id, enc_sz = enc_nodes[i]
        tensors.append((enc_id, enc_sz * KB, [d1, d2], f"skip_enc{i}"))
        tensors.append((up, sz * KB, [d1, d2], f"dec{i}_up"))
        tensors.append((d1, sz * KB, [out], f"dec{i}_convA"))
        tensors.append((d2, sz * KB, [out], f"dec{i}_convB"))
        prev = out

    return GraphModel(
        name="unet_skip_edge",
        description="Multi-Scale UNet + Dual-Path Skip Decoder (long-lived skip tensors create classic fragmentation)",
        unit="bytes",
        n_nodes=len(node_names),
        node_names=node_names,
        tensors=tensors,
        default_budget=1088 * KB,
    )


def _build_transformer_moe() -> GraphModel:
    """3-Layer Multi-Head Attention + 4-Expert MoE Transformer (bytes)."""
    KB = 1024
    node_names: list[str] = ["Token_Embed"]
    tensors: list[tuple[int, int, list[int], str]] = []
    prev = 0

    for layer in range(3):
        ln = len(node_names); node_names.append(f"L{layer}_LayerNorm")
        tensors.append((prev, 256 * KB, [ln], f"l{layer}_hidden_in"))

        heads: list[int] = []
        head_starts: list[int] = []
        for h in range(4):
            qkv = len(node_names); node_names.append(f"L{layer}_H{h}_QKV")
            attn = len(node_names); node_names.append(f"L{layer}_H{h}_SDPA")
            head_starts.append(qkv)
            tensors.append((qkv, 192 * KB, [attn], f"l{layer}_h{h}_qkv"))
            heads.append(attn)

        proj = len(node_names); node_names.append(f"L{layer}_OutProj")
        tensors.append((ln, 256 * KB, head_starts + [proj], f"l{layer}_res_attn"))
        for h_idx, a in enumerate(heads):
            tensors.append((a, 128 * KB, [proj], f"l{layer}_h{h_idx}_out"))

        experts: list[int] = []
        exp_starts: list[int] = []
        for e in range(4):
            e1 = len(node_names); node_names.append(f"L{layer}_Exp{e}_Up")
            e2 = len(node_names); node_names.append(f"L{layer}_Exp{e}_Down")
            exp_starts.append(e1)
            tensors.append((e1, 384 * KB, [e2], f"l{layer}_exp{e}_mid"))
            experts.append(e2)

        merge = len(node_names); node_names.append(f"L{layer}_MoE_Merge")
        tensors.append((proj, 256 * KB, exp_starts + [merge], f"l{layer}_res_moe"))
        for e_idx, e2 in enumerate(experts):
            tensors.append((e2, 256 * KB, [merge], f"l{layer}_exp{e_idx}_out"))
        prev = merge

    return GraphModel(
        name="transformer_moe_3l",
        description="3-Layer Multi-Head Attention + 4-Expert MoE Transformer (parallel expert peaks + residual skips)",
        unit="bytes",
        n_nodes=len(node_names),
        node_names=node_names,
        tensors=tensors,
        default_budget=1792 * KB,
    )


def _load_icml24_preset() -> GraphModel | None:
    if not ICML24_DAG.exists():
        return None
    gm = parse_dag_text(ICML24_DAG.read_text(), name="icml24_sparse_1k")
    gm.description = "Public ICML'24 Sparse 1,000-Node Benchmark (810 active ops, 378 tensors — extreme 13.2x arena compression)"
    gm.default_budget = 600_000
    return gm


def get_presets() -> dict[str, GraphModel]:
    presets: dict[str, GraphModel] = {}
    for gm in (_build_inception_edge(), _build_unet_skip_edge(), _build_transformer_moe()):
        presets[gm.name] = gm
    icml = _load_icml24_preset()
    if icml is not None:
        presets[icml.name] = icml
    return presets


# ---------------------------------------------------------------------------
# Parsers: .dag, .json, and zero-dependency binary .onnx protobuf wire parser
# ---------------------------------------------------------------------------

def parse_dag_text(text: str, name: str = "uploaded_dag") -> GraphModel:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        raise ValueError("Empty .dag input")
    header = lines[0].split()
    if len(header) < 2:
        raise ValueError("Invalid .dag header: expected '<n_nodes> <n_tensors>'")
    n_nodes, n_tensors = int(header[0]), int(header[1])
    if n_nodes <= 0 or n_nodes > 50_000:
        raise ValueError(f"Unsupported node count: {n_nodes}")
    tensors: list[tuple[int, int, list[int], str]] = []
    for idx, ln in enumerate(lines[1:]):
        parts = [int(x) for x in ln.split()]
        if len(parts) < 3:
            raise ValueError(f"Malformed tensor line {idx + 2}: {ln}")
        src, size, k = parts[0], parts[1], parts[2]
        dsts = parts[3 : 3 + k]
        if len(dsts) != k:
            raise ValueError(f"Tensor line {idx + 2}: expected {k} consumers, got {len(dsts)}")
        tensors.append((src, size, dsts, f"t{idx}"))
    if len(tensors) != n_tensors:
        raise ValueError(f"Header declared {n_tensors} tensors, found {len(tensors)}")
    return GraphModel(
        name=name,
        description=f"Imported .dag graph ({n_nodes} ops, {n_tensors} tensors)",
        unit="bytes",
        n_nodes=n_nodes,
        node_names=[f"Op_{i}" for i in range(n_nodes)],
        tensors=tensors,
    )


def parse_json_graph(text: str, name: str = "uploaded_json") -> GraphModel:
    data = json.loads(text)
    nodes_raw = data.get("nodes")
    tensors_raw = data.get("tensors")
    if not isinstance(tensors_raw, list) or not tensors_raw:
        raise ValueError("JSON graph must contain a non-empty 'tensors' list")
    if isinstance(nodes_raw, list):
        node_names = [str(x) for x in nodes_raw]
        n_nodes = len(node_names)
    elif isinstance(nodes_raw, int):
        n_nodes = nodes_raw
        node_names = [f"Op_{i}" for i in range(n_nodes)]
    else:
        raise ValueError("JSON graph must specify 'nodes' (int or list of names)")

    tensors: list[tuple[int, int, list[int], str]] = []
    for idx, t in enumerate(tensors_raw):
        src = int(t["src"])
        size = int(t["size"])
        dsts = [int(d) for d in t.get("dsts", [])]
        tname = str(t.get("name", f"t{idx}"))
        tensors.append((src, size, dsts, tname))

    return GraphModel(
        name=str(data.get("name", name)),
        description=str(data.get("description", f"Imported JSON graph ({n_nodes} ops, {len(tensors)} tensors)")),
        unit=str(data.get("unit", "bytes")),
        n_nodes=n_nodes,
        node_names=node_names,
        tensors=tensors,
        default_budget=int(data.get("default_budget", 0)),
    )


# --- Minimal zero-dependency Protobuf wire decoder for ONNX ---

def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < len(buf):
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift > 64:
            raise ValueError("Corrupt protobuf varint")
    raise ValueError("Truncated protobuf varint")


def _iter_pb_fields(buf: bytes):
    """Yield (field_number, wire_type, raw_value) from a serialized protobuf message."""
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:  # varint
            val, pos = _read_varint(buf, pos)
            yield field_num, wire_type, val
        elif wire_type == 1:  # 64-bit
            yield field_num, wire_type, buf[pos : pos + 8]
            pos += 8
        elif wire_type == 2:  # length-delimited
            length, pos = _read_varint(buf, pos)
            yield field_num, wire_type, buf[pos : pos + length]
            pos += length
        elif wire_type == 5:  # 32-bit
            yield field_num, wire_type, buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type}")


def _parse_onnx_value_info(raw: bytes, default_dim: int = 1) -> tuple[str, int]:
    """Parse ValueInfoProto -> (name, estimated_bytes). Returns 0 bytes if shape unknown."""
    name = ""
    elem_type = 1  # default FP32
    dims: list[int] = []
    for fnum, wtype, val in _iter_pb_fields(raw):
        if fnum == 1 and wtype == 2:
            name = val.decode("utf-8", errors="replace")
        elif fnum == 2 and wtype == 2:  # TypeProto
            for tf, tw, tv in _iter_pb_fields(val):
                if tf == 1 and tw == 2:  # TypeProto.Tensor
                    for sf, sw, sv in _iter_pb_fields(tv):
                        if sf == 1 and sw == 0:
                            elem_type = sv
                        elif sf == 2 and sw == 2:  # TensorShapeProto
                            for df, dw, dv in _iter_pb_fields(sv):
                                if df == 1 and dw == 2:  # Dimension
                                    dim_val = default_dim
                                    for ddf, ddw, ddv in _iter_pb_fields(dv):
                                        if ddf == 1 and ddw == 0 and ddv > 0:
                                            dim_val = ddv
                                    dims.append(dim_val)
    if not dims:
        return name, 0
    bpe = ONNX_DTYPE_BYTES.get(elem_type, 4)
    numel = 1
    for d in dims:
        numel *= d
    return name, numel * bpe


def _parse_onnx_node(raw: bytes) -> tuple[list[str], list[str], str, str]:
    inputs: list[str] = []
    outputs: list[str] = []
    name = ""
    op_type = ""
    for fnum, wtype, val in _iter_pb_fields(raw):
        if fnum == 1 and wtype == 2:
            inputs.append(val.decode("utf-8", errors="replace"))
        elif fnum == 2 and wtype == 2:
            outputs.append(val.decode("utf-8", errors="replace"))
        elif fnum == 3 and wtype == 2:
            name = val.decode("utf-8", errors="replace")
        elif fnum == 4 and wtype == 2:
            op_type = val.decode("utf-8", errors="replace")
    return inputs, outputs, name, op_type


def parse_onnx_bytes(raw_bytes: bytes, name: str = "uploaded_onnx", fallback_bytes: int = 65536) -> GraphModel:
    """Zero-dependency ONNX ModelProto parser extracting activation DAG + tensor sizes."""
    graph_raw: bytes | None = None
    for fnum, wtype, val in _iter_pb_fields(raw_bytes):
        if fnum == 7 and wtype == 2:  # ModelProto.graph
            graph_raw = val
            break
    if graph_raw is None:
        raise ValueError("Invalid ONNX file: missing GraphProto (field 7)")

    nodes: list[tuple[list[str], list[str], str, str]] = []
    initializers: set[str] = set()
    value_sizes: dict[str, int] = {}
    graph_name = name

    for fnum, wtype, val in _iter_pb_fields(graph_raw):
        if fnum == 1 and wtype == 2:  # node
            nodes.append(_parse_onnx_node(val))
        elif fnum == 2 and wtype == 2:  # graph.name
            g = val.decode("utf-8", errors="replace")
            if g:
                graph_name = g
        elif fnum == 5 and wtype == 2:  # initializer (weights - static, not activation arena)
            for inf, inw, inv in _iter_pb_fields(val):
                if inf == 8 and inw == 2:  # TensorProto.name
                    initializers.add(inv.decode("utf-8", errors="replace"))
        elif fnum in (11, 12, 13) and wtype == 2:  # input, output, value_info
            vname, vsize = _parse_onnx_value_info(val)
            if vname and vsize > 0:
                value_sizes[vname] = vsize

    if not nodes:
        raise ValueError("ONNX GraphProto contains 0 operator nodes")

    # Build node list and map tensor -> producer node id & consumer node ids
    node_names: list[str] = []
    producer: dict[str, int] = {}
    consumers: dict[str, list[int]] = {}

    for idx, (inps, outs, nname, op_type) in enumerate(nodes):
        label = nname if nname else f"{op_type}_{idx}"
        node_names.append(label)
        for o in outs:
            if o:
                producer[o] = idx
        for inp in inps:
            if inp and inp not in initializers:
                consumers.setdefault(inp, []).append(idx)

    # Check if there are graph-level inputs consumed by nodes (add a virtual Input node if needed)
    graph_inputs = [t for t in consumers if t not in producer]
    offset = 0
    if graph_inputs:
        node_names = ["Graph_Input"] + node_names
        offset = 1

    tensors: list[tuple[int, int, list[int], str]] = []
    if graph_inputs:
        for tname in graph_inputs:
            dsts = sorted({c + offset for c in consumers[tname]})
            sz = value_sizes.get(tname, fallback_bytes)
            tensors.append((0, sz, dsts, tname))

    for tname, prod_idx in producer.items():
        dsts = sorted({c + offset for c in consumers.get(tname, []) if c != prod_idx})
        sz = value_sizes.get(tname, fallback_bytes)
        tensors.append((prod_idx + offset, sz, dsts, tname))

    return GraphModel(
        name=graph_name,
        description=f"Imported ONNX model ({len(node_names)} ops, {len(tensors)} activation tensors, {len(initializers)} weights excluded)",
        unit="bytes",
        n_nodes=len(node_names),
        node_names=node_names,
        tensors=tensors,
    )


# ---------------------------------------------------------------------------
# Verification, Baseline, and Compiled Solver Pipeline
# ---------------------------------------------------------------------------

def bfs_topological_order(n_nodes: int, tensors: list[tuple[int, int, list[int], str]]) -> list[int]:
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    indeg = [0] * n_nodes
    seen: set[tuple[int, int]] = set()
    for src, _sz, dsts, _name in tensors:
        for dst in dsts:
            if (src, dst) not in seen:
                seen.add((src, dst))
                adj[src].append(dst)
                indeg[dst] += 1
    q = deque(i for i in range(n_nodes) if indeg[i] == 0)
    order: list[int] = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) != n_nodes:
        raise ValueError("Computation graph contains a cycle (not a valid DAG)")
    return order


def verify_schedule_and_lifetimes(
    gm: GraphModel,
    order: list[int],
) -> tuple[int, int, list[int], list[dict[str, Any]]]:
    """Independently verify topological validity & compute exact logical peak curve."""
    if len(order) != gm.n_nodes or len(set(order)) != gm.n_nodes:
        raise ValueError("Invalid schedule permutation")
    pos = {u: t for t, u in enumerate(order)}
    buffers: list[dict[str, Any]] = []
    for idx, (src, size, dsts, tname) in enumerate(gm.tensors):
        if size <= 0:
            continue
        birth = pos[src]
        if dsts:
            for d in dsts:
                if pos[src] >= pos[d]:
                    raise ValueError(f"Topological violation: {src}@{pos[src]} -> {d}@{pos[d]}")
            last_use = max(pos[d] for d in dsts)
        else:
            last_use = birth
        buffers.append({
            "id": idx,
            "name": tname,
            "src": src,
            "src_name": gm.node_names[src],
            "dsts": dsts,
            "dst_names": [gm.node_names[d] for d in dsts],
            "lower": birth,
            "upper": last_use + 1,
            "size": size,
        })

    diff = [0] * (gm.n_nodes + 1)
    for b in buffers:
        diff[b["lower"]] += b["size"]
        diff[b["upper"]] -= b["size"]
    curve: list[int] = []
    cur = 0
    peak = 0
    peak_step = 0
    for t in range(gm.n_nodes):
        cur += diff[t]
        curve.append(cur)
        if cur > peak:
            peak = cur
            peak_step = t

    for b in buffers:
        b["at_peak"] = (b["lower"] <= peak_step < b["upper"])

    return peak, peak_step, curve, buffers


def greedy_first_fit_pack(buffers: list[dict[str, Any]], alignment: int = 16) -> tuple[int, dict[int, int]]:
    ordered = sorted(buffers, key=lambda b: (b["lower"], -b["size"]))
    placed: list[tuple[int, int, int, int]] = []
    offsets: dict[int, int] = {}
    max_addr = 0
    for b in ordered:
        lo, hi, sz = b["lower"], b["upper"], b["size"]
        occ = [(off, end) for (plo, phi, off, end) in placed if plo < hi and lo < phi]
        occ.sort()
        cand = 0
        for off, end in occ:
            if cand + sz <= off:
                break
            if end > cand:
                cand = ((end + alignment - 1) // alignment) * alignment
        offsets[b["id"]] = cand
        end_addr = cand + sz
        placed.append((lo, hi, cand, end_addr))
        if end_addr > max_addr:
            max_addr = end_addr
    return max_addr, offsets


def verify_physical_arena(
    buffers: list[dict[str, Any]],
    offsets: dict[int, int],
    alignment: int = 16,
) -> tuple[bool, int]:
    """Independently verify alignment and pairwise 2D (time x address) zero-overlap."""
    if len(offsets) != len(buffers):
        raise ValueError("Missing buffer offset in allocation plan")
    max_end = 0
    rects: list[tuple[int, int, int, int, int]] = []
    for b in buffers:
        off = offsets[b["id"]]
        if off < 0 or (off % alignment) != 0:
            raise ValueError(f"Alignment violation on tensor {b['id']}: offset={off}, align={alignment}")
        end = off + b["size"]
        if end > max_end:
            max_end = end
        rects.append((b["lower"], b["upper"], off, end, b["id"]))

    # Sweep-line / sorted-by-lower overlap check (exact, fast even at 1k tensors)
    rects.sort(key=lambda r: r[0])
    n = len(rects)
    for i in range(n):
        l1, u1, a1, e1, id1 = rects[i]
        for j in range(i + 1, n):
            l2, u2, a2, e2, id2 = rects[j]
            if l2 >= u1:
                break
            if a1 < e2 and a2 < e1:
                raise ValueError(f"2D OVERLAP detected between tensor {id1} and tensor {id2}")
    return True, max_end


def _write_dag_file(path: Path, gm: GraphModel) -> None:
    lines = [f"{gm.n_nodes} {len(gm.tensors)}"]
    for src, size, dsts, _name in gm.tensors:
        dst_str = " ".join(map(str, dsts))
        lines.append(f"{src} {size} {len(dsts)}" + (f" {dst_str}" if dsts else ""))
    path.write_text("\n".join(lines) + "\n")


def _run_minpeak(gm: GraphModel, tmp_dir: Path, timeout_s: float) -> tuple[list[int], float]:
    dag_path = tmp_dir / "graph.dag"
    sched_path = tmp_dir / "sched.txt"
    _write_dag_file(dag_path, gm)
    t0 = time.perf_counter()
    subprocess.run(
        [str(MINPEAK_BIN), str(dag_path), "--timeout", str(timeout_s), "--mode", "full", "--out", str(sched_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    order = [int(x) for x in sched_path.read_text().split()]
    return order, dt_ms


def _run_fast_minimalloc(
    buffers: list[dict[str, Any]],
    tmp_dir: Path,
    cap_hint: int,
    alignment: int,
    timeout_s: float,
) -> tuple[int, dict[int, int], float]:
    csv_in = tmp_dir / "buffers.csv"
    csv_out = tmp_dir / "offsets.csv"
    with csv_in.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "lower", "upper", "size", "alignment"])
        for b in buffers:
            w.writerow([f"t{b['id']}", b["lower"], b["upper"], b["size"], alignment])

    t0 = time.perf_counter()
    subprocess.run(
        [
            str(FAST_MINIMALLOC_BIN),
            "--input", str(csv_in),
            "--capacity", str(cap_hint),
            "--minimize_capacity",
            "--timeout", f"{max(1, int(round(timeout_s)))}s",
            "--output", str(csv_out),
            "--validate",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    offsets: dict[int, int] = {}
    with csv_out.open() as f:
        for row in csv.DictReader(f):
            tid = int(row["id"][1:])
            offsets[tid] = int(row["offset"])
    ok, arena_bytes = verify_physical_arena(buffers, offsets, alignment=alignment)
    assert ok
    return arena_bytes, offsets, dt_ms


def optimize_graph(
    gm: GraphModel,
    alignment: int = 16,
    minpeak_timeout: float = 0.5,
    minimalloc_timeout: float = 2.0,
    budget_bytes: int | None = None,
) -> dict[str, Any]:
    """Run full verified Before vs After pipeline and return structured studio payload."""
    if alignment not in (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096):
        raise ValueError(f"Unsupported alignment: {alignment}")
    minpeak_timeout = max(0.1, min(10.0, float(minpeak_timeout)))
    minimalloc_timeout = max(1.0, min(10.0, float(minimalloc_timeout)))

    # 1. Baseline: BFS topological order + Greedy First-Fit
    t0 = time.perf_counter()
    bfs_order = bfs_topological_order(gm.n_nodes, gm.tensors)
    bfs_peak, bfs_peak_step, bfs_curve, bfs_bufs = verify_schedule_and_lifetimes(gm, bfs_order)
    bfs_arena, bfs_offsets = greedy_first_fit_pack(bfs_bufs, alignment=alignment)
    verify_physical_arena(bfs_bufs, bfs_offsets, alignment=alignment)
    baseline_ms = (time.perf_counter() - t0) * 1000.0

    # 2. ArenaLab Pipeline: minpeak + fast-minimalloc
    with tempfile.TemporaryDirectory(prefix="arenalab_") as td:
        tmp_dir = Path(td)
        opt_order, minpeak_ms = _run_minpeak(gm, tmp_dir, timeout_s=minpeak_timeout)
        opt_peak, opt_peak_step, opt_curve, opt_bufs = verify_schedule_and_lifetimes(gm, opt_order)
        opt_greedy_arena, opt_greedy_offsets = greedy_first_fit_pack(opt_bufs, alignment=alignment)
        verify_physical_arena(opt_bufs, opt_greedy_offsets, alignment=alignment)

        opt_arena, opt_offsets, minimalloc_ms = _run_fast_minimalloc(
            opt_bufs,
            tmp_dir,
            cap_hint=opt_greedy_arena,
            alignment=alignment,
            timeout_s=minimalloc_timeout,
        )

    # Attach offsets to buffer records
    for b in bfs_bufs:
        b["offset"] = bfs_offsets[b["id"]]
    for b in opt_bufs:
        b["offset"] = opt_offsets[b["id"]]

    # Metrics
    arena_cut_pct = (1.0 - opt_arena / bfs_arena) * 100.0 if bfs_arena > 0 else 0.0
    logical_cut_pct = (1.0 - opt_peak / bfs_peak) * 100.0 if bfs_peak > 0 else 0.0
    bfs_frag_pct = ((bfs_arena - bfs_peak) / bfs_peak) * 100.0 if bfs_peak > 0 else 0.0
    opt_frag_pct = ((opt_arena - opt_peak) / opt_peak) * 100.0 if opt_peak > 0 else 0.0
    eff_budget = budget_bytes if (budget_bytes and budget_bytes > 0) else (
        gm.default_budget if gm.default_budget > 0 else int(opt_arena * 1.15)
    )

    return {
        "graph": {
            "name": gm.name,
            "description": gm.description,
            "unit": gm.unit,
            "n_nodes": gm.n_nodes,
            "n_tensors": len(opt_bufs),
            "node_names": gm.node_names,
        },
        "config": {
            "alignment": alignment,
            "minpeak_timeout": minpeak_timeout,
            "minimalloc_timeout": minimalloc_timeout,
            "budget_bytes": eff_budget,
        },
        "metrics": {
            "baseline_logical_peak": bfs_peak,
            "baseline_arena_bytes": bfs_arena,
            "baseline_frag_pct": round(bfs_frag_pct, 2),
            "baseline_fits_budget": bfs_arena <= eff_budget,
            "minpeak_logical_peak": opt_peak,
            "minpeak_greedy_arena_bytes": opt_greedy_arena,
            "optimized_arena_bytes": opt_arena,
            "optimized_frag_pct": round(opt_frag_pct, 2),
            "optimized_fits_budget": opt_arena <= eff_budget,
            "arena_saved_bytes": bfs_arena - opt_arena,
            "arena_reduction_pct": round(arena_cut_pct, 2),
            "logical_peak_reduction_pct": round(logical_cut_pct, 2),
            "baseline_ms": round(baseline_ms, 2),
            "minpeak_ms": round(minpeak_ms, 2),
            "fast_minimalloc_ms": round(minimalloc_ms, 2),
            "total_opt_ms": round(minpeak_ms + minimalloc_ms, 2),
        },
        "verification": {
            "topo_valid": True,
            "overlap_free": True,
            "alignment_valid": True,
            "alignment_bytes": alignment,
        },
        "baseline": {
            "schedule": bfs_order,
            "peak_step": bfs_peak_step,
            "logical_peak": bfs_peak,
            "arena_bytes": bfs_arena,
            "live_curve": bfs_curve,
            "tensors": bfs_bufs,
        },
        "optimized": {
            "schedule": opt_order,
            "peak_step": opt_peak_step,
            "logical_peak": opt_peak,
            "arena_bytes": opt_arena,
            "live_curve": opt_curve,
            "tensors": opt_bufs,
        },
    }


# ---------------------------------------------------------------------------
# Exporters: C99/C++20 arena_plan.h & standalone SVG comparison
# ---------------------------------------------------------------------------

def export_c_header(result: dict[str, Any], which: str = "optimized") -> str:
    plan = result[which]
    graph = result["graph"]
    cfg = result["config"]
    metrics = result["metrics"]
    safe_guard = "".join(c if c.isalnum() else "_" for c in graph["name"].upper())

    lines = [
        f"/* Auto-generated by ArenaLab v0.1 (minpeak + fast-minimalloc)",
        f" * Model:      {graph['name']} ({graph['n_nodes']} ops, {graph['n_tensors']} tensors)",
        f" * Arena:      {plan['arena_bytes']} {graph['unit']} (logical peak: {plan['logical_peak']}, alignment: {cfg['alignment']})",
        f" * Reduction:  -{metrics['arena_reduction_pct']}% vs BFS+Greedy ({metrics['baseline_arena_bytes']} -> {metrics['optimized_arena_bytes']})",
        f" * Verified:   topological_valid=true, overlap_free=true, alignment_valid=true",
        f" */",
        f"#ifndef ARENALAB_{safe_guard}_PLAN_H",
        f"#define ARENALAB_{safe_guard}_PLAN_H",
        "",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        f"#define ARENA_TOTAL_BYTES    ({plan['arena_bytes']}ULL)",
        f"#define ARENA_LOGICAL_PEAK   ({plan['logical_peak']}ULL)",
        f"#define ARENA_ALIGNMENT      ({cfg['alignment']}U)",
        f"#define ARENA_NUM_OPS        ({graph['n_nodes']}U)",
        f"#define ARENA_NUM_TENSORS    ({len(plan['tensors'])}U)",
        "",
        "typedef struct ArenaTensorSlice {",
        "    uint32_t id;",
        "    const char* name;",
        "    size_t offset;",
        "    size_t size;",
        "    uint32_t birth_step;",
        "    uint32_t death_step; /* half-open [birth_step, death_step) */",
        "} ArenaTensorSlice;",
        "",
        "static const ArenaTensorSlice ARENA_TENSORS[ARENA_NUM_TENSORS] = {",
    ]
    for b in sorted(plan["tensors"], key=lambda x: x["id"]):
        cname = b["name"].replace('"', '\\"')
        lines.append(
            f'    {{ {b["id"]}U, "{cname}", {b["offset"]}ULL, {b["size"]}ULL, {b["lower"]}U, {b["upper"]}U }},'
        )
    lines.append("};")
    lines.append("")
    lines.append("static const uint32_t ARENA_EXEC_SCHEDULE[ARENA_NUM_OPS] = {")
    sched = plan["schedule"]
    for i in range(0, len(sched), 12):
        chunk = ", ".join(f"{u}U" for u in sched[i : i + 12])
        lines.append(f"    {chunk},")
    lines.append("};")
    lines.append("")
    lines.append("static inline uint8_t* arena_tensor_ptr(uint8_t* arena_base, uint32_t tensor_idx) {")
    lines.append("    return arena_base + ARENA_TENSORS[tensor_idx].offset;")
    lines.append("}")
    lines.append("")
    lines.append(f"#endif /* ARENALAB_{safe_guard}_PLAN_H */")
    return "\n".join(lines) + "\n"


def _fmt_bytes(n: int, unit: str) -> str:
    if unit != "bytes":
        return f"{n:,} {unit}"
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.2f} MB"
    if n >= 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n} B"


def export_svg(result: dict[str, Any]) -> str:
    """Render crisp standalone dark-mode SVG comparing Before vs After 2D memory arenas."""
    W, H = 1200, 520
    pad_l, pad_r, pad_t, pad_b = 64, 24, 96, 48
    gap = 48
    panel_w = (W - pad_l - pad_r - gap) / 2
    panel_h = H - pad_t - pad_b

    g = result["graph"]
    m = result["metrics"]
    unit = g["unit"]
    max_y = max(result["baseline"]["arena_bytes"], result["optimized"]["arena_bytes"], result["config"]["budget_bytes"], 1)
    n_steps = max(g["n_nodes"], 1)
    budget = result["config"]["budget_bytes"]

    def render_panel(plan: dict[str, Any], x0: float, title: str, accent: str) -> list[str]:
        out = [
            f'<rect x="{x0:.1f}" y="{pad_t}" width="{panel_w:.1f}" height="{panel_h}" rx="8" fill="#0f172a" stroke="#1e293b" stroke-width="1.5"/>',
            f'<text x="{x0:.1f}" y="{pad_t - 14}" fill="#e2e8f0" font-size="14" font-weight="600">{html.escape(title)}</text>',
        ]
        # Tensor rectangles
        for b in plan["tensors"]:
            rx = x0 + (b["lower"] / n_steps) * panel_w
            rw = max(1.5, ((b["upper"] - b["lower"]) / n_steps) * panel_w - 0.5)
            rh = max(1.5, (b["size"] / max_y) * panel_h - 0.5)
            ry = pad_t + panel_h - ((b["offset"] + b["size"]) / max_y) * panel_h
            fill = "#f59e0b" if b["at_peak"] else accent
            opacity = "0.88" if b["at_peak"] else "0.68"
            out.append(
                f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}" '
                f'fill="{fill}" fill-opacity="{opacity}" stroke="#020617" stroke-width="0.5"/>'
            )
        # Arena ceiling line
        cy = pad_t + panel_h - (plan["arena_bytes"] / max_y) * panel_h
        out.append(
            f'<line x1="{x0:.1f}" y1="{cy:.1f}" x2="{x0 + panel_w:.1f}" y2="{cy:.1f}" '
            f'stroke="{accent}" stroke-width="1.5" stroke-dasharray="5,4"/>'
        )
        # Budget line
        by = pad_t + panel_h - (budget / max_y) * panel_h
        bcol = "#10b981" if plan["arena_bytes"] <= budget else "#f43f5e"
        out.append(
            f'<line x1="{x0:.1f}" y1="{by:.1f}" x2="{x0 + panel_w:.1f}" y2="{by:.1f}" '
            f'stroke="{bcol}" stroke-width="1.5" stroke-dasharray="3,3"/>'
        )
        return out

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#020617;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;">',
        f'<text x="{pad_l}" y="34" fill="#f8fafc" font-size="20" font-weight="700">ArenaLab — {html.escape(g["name"])}</text>',
        f'<text x="{pad_l}" y="58" fill="#94a3b8" font-size="13">'
        f'Baseline {_fmt_bytes(m["baseline_arena_bytes"], unit)} → ArenaLab {_fmt_bytes(m["optimized_arena_bytes"], unit)} '
        f'(-{m["arena_reduction_pct"]}% physical arena, {m["optimized_frag_pct"]}% frag, {m["total_opt_ms"]} ms, verified overlap-free)</text>',
    ]
    parts.extend(render_panel(
        result["baseline"],
        pad_l,
        f'BEFORE: BFS + Greedy ({_fmt_bytes(m["baseline_arena_bytes"], unit)}, {m["baseline_frag_pct"]}% frag)',
        "#38bdf8",
    ))
    parts.extend(render_panel(
        result["optimized"],
        pad_l + panel_w + gap,
        f'AFTER: minpeak + fast-minimalloc ({_fmt_bytes(m["optimized_arena_bytes"], unit)}, {m["optimized_frag_pct"]}% frag)',
        "#10b981",
    ))
    parts.append(f'<text x="{pad_l}" y="{H - 16}" fill="#64748b" font-size="11">X-axis: Execution step (0..{n_steps}) · Y-axis: Static arena byte offset (0..{_fmt_bytes(max_y, unit)}) · Amber = peak-step live tensors</text>')
    parts.append("</svg>")
    return "\n".join(parts)
