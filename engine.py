#!/usr/bin/env python3
"""ArenaLab v0.3 Core Engine — Zero-dependency 3-Stage ML Memory Compiler Studio.

Chains three compiled C++20 solvers:
  1. `minpeak`         (exact/anytime minimum-peak-memory DAG scheduler)
  2. `remat_zero`      (exact k-tensor Viterbi DP + LNS activation checkpointing)
  3. `fast_minimalloc` (exact static 2D memory arena offset packer)

With:
  - Pure-Python `.onnx` binary protobuf wire parser (zero pip dependencies)
  - `.dag` (MODel_opt / minpeak) and `.json` graph parsers
  - Realistic Inference + Fwd+Bwd Training presets
  - Independent topological + remat schedule + logical-peak + 2D overlap + alignment verifier
  - Compute-vs-VRAM Pareto frontier scanner
  - Exporters: C99/C++20 `arena_plan.h`, standalone SVG comparison
"""

from __future__ import annotations

import base64
import csv
import html
import json
import os
import random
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
REMAT_ZERO_BIN = APP_ROOT / "bin" / "remat_zero"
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
    node_compute: list[int] | None = None
    is_training: bool = False
    default_remat_budget: int = 0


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


def _dag_to_training_graph(
    name: str,
    description: str,
    node_names: list[str],
    compute: list[int],
    mem_bytes: list[int],
    edges: list[tuple[int, int]],
    default_budget: int,
    default_remat_budget: int,
) -> GraphModel:
    """Build a BFS-indexed GraphModel from a training DAG (1 primary output tensor per node)."""
    n = len(node_names)
    adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    edge_set = sorted(set(edges))
    for u, v in edge_set:
        adj[u].append(v)
        indeg[v] += 1
    q = deque([u for u in range(n) if indeg[u] == 0])
    bfs: list[int] = []
    while q:
        u = q.popleft()
        bfs.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    assert len(bfs) == n, f"Training preset {name} has a cycle"

    pos = [0] * n
    for new_i, old_i in enumerate(bfs):
        pos[old_i] = new_i
    new_names = [node_names[old_i] for old_i in bfs]
    new_comp = [compute[old_i] for old_i in bfs]
    new_mem = [mem_bytes[old_i] for old_i in bfs]
    succs: list[list[int]] = [[] for _ in range(n)]
    for u, v in edge_set:
        succs[pos[u]].append(pos[v])
    tensors: list[tuple[int, int, list[int], str]] = []
    for i in range(n):
        dsts = sorted(set(succs[i]))
        tensors.append((i, new_mem[i], dsts, f"{new_names[i].lower()}_act"))
    return GraphModel(
        name=name,
        description=description,
        unit="bytes",
        n_nodes=n,
        node_names=new_names,
        tensors=tensors,
        default_budget=default_budget,
        node_compute=new_comp,
        is_training=True,
        default_remat_budget=default_remat_budget,
    )


def _build_microbatch_4x_train() -> GraphModel:
    """4-Microbatch Transformer Fwd+Bwd Training DAG (bytes, realistic MB-scale activations)."""
    MB = 1024 * 1024
    rng = random.Random(201)
    node_names: list[str] = []
    comp: list[int] = []
    mem: list[int] = []
    edges: list[tuple[int, int]] = []

    def add_op(label: str, c: int, m_mb: int, preds: list[int]) -> int:
        idx = len(node_names)
        node_names.append(label)
        comp.append(c)
        mem.append(m_mb * MB)
        for p in preds:
            edges.append((p, idx))
        return idx

    w0 = add_op("Weights_Init", 4, 24, [])
    grad_outs: list[int] = []
    layers = 8
    for mb in range(4):
        fwd: list[int] = []
        prev = w0
        for l in range(layers):
            m_mb = rng.randint(36, 72)
            c = rng.randint(12, 26)
            u = add_op(f"MB{mb}_L{l}_Fwd", c, m_mb, [prev])
            fwd.append(u)
            prev = u
        loss = add_op(f"MB{mb}_Loss", 10, 16, [prev])
        bp = loss
        for l in range(layers - 1, -1, -1):
            fi = fwd[l]
            preds = [bp, fi] + ([fwd[l - 1]] if l > 0 else [])
            bp = add_op(f"MB{mb}_L{l}_Bwd", comp[fi] * 2, mem[fi] // MB, preds)
        g_mb = add_op(f"MB{mb}_GradSync", 8, 20, [bp])
        grad_outs.append(g_mb)
    add_op("AdamW_Step", 16, 24, grad_outs)

    return _dag_to_training_graph(
        name="microbatch_4x_train",
        description="4-Microbatch Transformer Fwd+Bwd Training (minpeak auto-discovers 1F1B + remat-zero cuts VRAM further)",
        node_names=node_names,
        compute=comp,
        mem_bytes=mem,
        edges=edges,
        default_budget=480 * MB,
        default_remat_budget=380 * MB,
    )


def _build_multitask_3head_train() -> GraphModel:
    """Multi-Task 3-Head Shared-Trunk Fwd+Bwd Training DAG (bytes)."""
    MB = 1024 * 1024
    rng = random.Random(203)
    node_names: list[str] = []
    comp: list[int] = []
    mem: list[int] = []
    edges: list[tuple[int, int]] = []

    def add_op(label: str, c: int, m_mb: int, preds: list[int]) -> int:
        idx = len(node_names)
        node_names.append(label)
        comp.append(c)
        mem.append(m_mb * MB)
        for p in preds:
            edges.append((p, idx))
        return idx

    trunk: list[int] = []
    prev = add_op("Trunk_L0_Fwd", 10, 40, [])
    trunk.append(prev)
    for l in range(1, 4):
        prev = add_op(f"Trunk_L{l}_Fwd", rng.randint(14, 24), rng.randint(44, 68), [prev])
        trunk.append(prev)

    head_bwd: list[int] = []
    for t in range(3):
        hf: list[int] = []
        hp = trunk[-1]
        for l in range(8):
            hp = add_op(f"Task{t}_H{l}_Fwd", rng.randint(12, 24), rng.randint(40, 72), [hp])
            hf.append(hp)
        loss = add_op(f"Task{t}_Loss", 8, 16, [hp])
        bp = loss
        for l in range(7, -1, -1):
            preds = [bp, hf[l], hf[l - 1] if l > 0 else trunk[-1]]
            bp = add_op(f"Task{t}_H{l}_Bwd", comp[hf[l]] * 2, mem[hf[l]] // MB, preds)
        head_bwd.append(bp)

    bp = add_op("Trunk_L3_Bwd", comp[trunk[-1]] * 2, mem[trunk[-1]] // MB, [trunk[-1]] + head_bwd)
    for l in range(2, -1, -1):
        preds = [bp, trunk[l]] + ([trunk[l - 1]] if l > 0 else [])
        bp = add_op(f"Trunk_L{l}_Bwd", comp[trunk[l]] * 2, mem[trunk[l]] // MB, preds)

    return _dag_to_training_graph(
        name="multitask_3head_train",
        description="Multi-Task 3-Head Shared-Trunk Fwd+Bwd Training (branch-sequential scheduling + activation checkpointing)",
        node_names=node_names,
        compute=comp,
        mem_bytes=mem,
        edges=edges,
        default_budget=640 * MB,
        default_remat_budget=480 * MB,
    )


def _build_unet_skip_train() -> GraphModel:
    """UNet-Skip Encoder-Decoder Fwd+Bwd Training DAG (bytes)."""
    MB = 1024 * 1024
    node_names: list[str] = []
    comp: list[int] = []
    mem: list[int] = []
    edges: list[tuple[int, int]] = []

    def add_op(label: str, c: int, m_mb: int, preds: list[int]) -> int:
        idx = len(node_names)
        node_names.append(label)
        comp.append(c)
        mem.append(m_mb * MB)
        for p in preds:
            edges.append((p, idx))
        return idx

    # Forward UNet: 4 encoder stages -> bottleneck -> 4 decoder stages with skip edges
    enc_sizes = [80, 64, 48, 36]
    enc_nodes: list[int] = []
    prev = add_op("Input_Stem_Fwd", 10, 64, [])
    for i, sz in enumerate(enc_sizes):
        c1 = add_op(f"Enc{i}_ConvA_Fwd", 18, sz, [prev])
        c2 = add_op(f"Enc{i}_ConvB_Fwd", 20, sz, [c1])
        enc_nodes.append(c2)
        prev = c2
    bn = add_op("Bottleneck_Fwd", 28, 32, [prev])
    prev = bn
    dec_nodes: list[int] = []
    for i in reversed(range(len(enc_sizes))):
        sz = enc_sizes[i]
        d1 = add_op(f"Dec{i}_Up_Fwd", 18, sz, [prev, enc_nodes[i]])
        d2 = add_op(f"Dec{i}_Fuse_Fwd", 22, sz, [d1])
        dec_nodes.append(d2)
        prev = d2
    nf = len(node_names)
    loss = add_op("Seg_Loss", 10, 24, [prev])

    # Build backward graph automatically from forward edges
    f_preds: list[list[int]] = [[] for _ in range(nf)]
    f_succs: list[list[int]] = [[] for _ in range(nf)]
    for u, v in list(edges):
        if u < nf and v < nf:
            f_preds[v].append(u)
            f_succs[u].append(v)

    bwd_id: dict[int, int] = {}
    for i in range(nf - 1, -1, -1):
        preds = [loss] if not f_succs[i] else [bwd_id[v] for v in f_succs[i]]
        preds.append(i)
        for u in f_preds[i]:
            preds.append(u)
        b_label = node_names[i].replace("_Fwd", "_Bwd")
        bwd_id[i] = add_op(b_label, comp[i] * 2, mem[i] // MB, preds)

    return _dag_to_training_graph(
        name="unet_skip_train",
        description="UNet-Skip Fwd+Bwd Training DAG (long-lived skip activations + Jacobian recomputation vs fragmentation)",
        node_names=node_names,
        compute=comp,
        mem_bytes=mem,
        edges=edges,
        default_budget=680 * MB,
        default_remat_budget=520 * MB,
    )


def get_presets() -> dict[str, GraphModel]:
    presets: dict[str, GraphModel] = {}
    for gm in (
        _build_microbatch_4x_train(),
        _build_multitask_3head_train(),
        _build_unet_skip_train(),
        _build_inception_edge(),
        _build_unet_skip_edge(),
        _build_transformer_moe(),
    ):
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


def _build_remat_view(
    gm: GraphModel, order: list[int]
) -> tuple[list[int], list[int], list[tuple[int, int]], list[str]]:
    """Map a GraphModel + topological order into (compute, mem, edges, tnames) for remat_zero."""
    n = gm.n_nodes
    pos = [0] * n
    for new_i, old_i in enumerate(order):
        pos[old_i] = new_i

    mem = [0] * n
    tnames = [f"{gm.node_names[order[i]]}_act" for i in range(n)]
    edges_set: set[tuple[int, int]] = set()
    for src, size, dsts, tname in gm.tensors:
        ns = pos[src]
        mem[ns] += size
        tnames[ns] = tname
        for d in dsts:
            nd = pos[d]
            if ns >= nd:
                raise ValueError(f"Topological violation in remat view: {ns} -> {nd}")
            edges_set.add((ns, nd))

    if gm.node_compute is not None and len(gm.node_compute) == n:
        comp = [max(1, int(gm.node_compute[order[i]])) for i in range(n)]
    else:
        # Derive proportional compute cost from activation size if not specified
        unit_div = 1024 if gm.unit == "bytes" else 1
        comp = [max(1, int(round(mem[i] / max(unit_div, 1)))) for i in range(n)]

    return comp, mem, sorted(edges_set), tnames


def _verify_and_extract_remat_intervals(
    n: int,
    order: list[int],
    node_names: list[str],
    tnames: list[str],
    comp: list[int],
    mem: list[int],
    edges: list[tuple[int, int]],
    S: list[list[int]],
    R: list[list[int]],
    budget: int,
) -> tuple[bool, int, int, int, list[int], list[dict[str, Any]], list[dict[str, Any]], str]:
    """Independently verify (S, R) remat schedule AND extract exact multi-interval
    buffer lifetimes + execution trace matching remat_zero's exact memory trace.
    """
    preds: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        preds[v].append(u)
    preds = [sorted(set(p)) for p in preds]

    if len(S) != n or len(R) != n:
        return False, 0, 0, 0, [], [], [], f"bad lengths {len(S)}/{len(R)}"
    if S[0]:
        return False, 0, 0, 0, [], [], [], "S[0] must be empty"

    total_comp = 0
    max_peak = 0
    tau = 0
    active_start: dict[int, int] = {}
    active_is_remat: dict[int, bool] = {}
    buffers: list[dict[str, Any]] = []
    inst_count: dict[int, int] = {}
    exec_trace: list[dict[str, Any]] = []
    step_mem: list[int] = []

    def _close_buf(node_idx: int, lo: int, hi: int, is_remat: bool) -> None:
        if mem[node_idx] <= 0 or lo >= hi:
            return
        k_idx = inst_count.get(node_idx, 0)
        inst_count[node_idx] = k_idx + 1
        orig_u = order[node_idx]
        suffix = f"_remat{k_idx}" if k_idx > 0 else ""
        buffers.append({
            "id": len(buffers),
            "name": f"{tnames[node_idx]}{suffix}",
            "src": orig_u,
            "src_name": node_names[orig_u],
            "dsts": [],
            "dst_names": [],
            "lower": lo,
            "upper": hi,
            "size": mem[node_idx],
            "remat": is_remat or (k_idx > 0),
            "recompute_idx": k_idx,
        })

    for t in range(n):
        s_t = set(S[t])
        s_next = set(S[t + 1]) if t + 1 < n else set()
        r_t = sorted(set(R[t]))
        r_set = set(r_t)

        if set(active_start.keys()) != s_t:
            return False, 0, 0, 0, [], [], [], f"stage {t}: active_start != S[t]"
        if t not in r_set:
            return False, 0, 0, 0, [], [], [], f"stage {t}: primary node {t} not in R[t]"
        for v in s_next:
            if v not in s_t and v not in r_set:
                return False, 0, 0, 0, [], [], [], f"stage {t}: S[t+1] has {v} not in S[t] U R[t]"

        avail = set(s_t)
        for v in r_t:
            if v > t:
                return False, 0, 0, 0, [], [], [], f"stage {t}: future node {v} > {t}"
            for u in preds[v]:
                if u not in avail:
                    return False, 0, 0, 0, [], [], [], f"stage {t}: node {v} missing pred {u}"
            avail.add(v)
            total_comp += comp[v]

        rem_uses: dict[int, int] = {}
        for v in r_t:
            for u in preds[v]:
                rem_uses[u] = rem_uses.get(u, 0) + 1

        cur_mem = sum(mem[i] for i in active_start)
        if cur_mem > max_peak:
            max_peak = cur_mem

        for i in list(active_start.keys()):
            if i not in s_next and rem_uses.get(i, 0) == 0:
                lo = active_start.pop(i)
                was_r = active_is_remat.pop(i, False)
                _close_buf(i, lo, tau, was_r)
                cur_mem -= mem[i]

        for k in r_t:
            is_remat_op = (k != t)
            if k not in active_start:
                active_start[k] = tau
                active_is_remat[k] = is_remat_op
                cur_mem += mem[k]
                if cur_mem > max_peak:
                    max_peak = cur_mem
            step_mem.append(cur_mem)
            exec_trace.append({
                "step": tau,
                "stage": t,
                "node": order[k],
                "name": node_names[order[k]],
                "remat": is_remat_op,
            })
            tau += 1
            for u in preds[k]:
                rem_uses[u] -= 1
                if rem_uses[u] == 0 and u in active_start and u not in s_next:
                    lo = active_start.pop(u)
                    was_r = active_is_remat.pop(u, False)
                    _close_buf(u, lo, tau, was_r)
                    cur_mem -= mem[u]
            if rem_uses.get(k, 0) == 0 and k in active_start and k not in s_next:
                lo = active_start.pop(k)
                was_r = active_is_remat.pop(k, False)
                _close_buf(k, lo, tau, was_r)
                cur_mem -= mem[k]

    if active_start:
        return False, 0, 0, 0, [], [], [], f"unfreed tensors at end: {active_start}"
    if max_peak > budget:
        return False, total_comp, max_peak, 0, [], [], [], f"peak {max_peak} > budget {budget}"

    # Independent sweep-line check of extracted buffer intervals
    diff = [0] * (tau + 1)
    for b in buffers:
        diff[b["lower"]] += b["size"]
        diff[b["upper"]] -= b["size"]
    curve: list[int] = []
    cur = 0
    interval_peak = 0
    peak_step = 0
    for s in range(tau):
        cur += diff[s]
        curve.append(cur)
        if cur > interval_peak:
            interval_peak = cur
            peak_step = s
    if interval_peak != max_peak:
        return False, total_comp, max_peak, 0, [], [], [], f"interval_peak {interval_peak} != max_peak {max_peak}"

    for b in buffers:
        b["at_peak"] = (b["lower"] <= peak_step < b["upper"])

    return True, total_comp, max_peak, peak_step, curve, buffers, exec_trace, ""


def _run_remat_zero(
    gm: GraphModel,
    order: list[int],
    budget: int,
    timeout_s: float = 0.4,
) -> dict[str, Any]:
    """Run remat_zero on the minpeak-ordered DAG and independently verify the schedule."""
    comp, mem, edges, tnames = _build_remat_view(gm, order)
    lines = [f"{gm.n_nodes} {len(edges)} {budget}"]
    for c, m in zip(comp, mem):
        lines.append(f"{c} {m}")
    for u, v in edges:
        lines.append(f"{u} {v}")
    inp_text = "\n".join(lines) + "\n"

    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(REMAT_ZERO_BIN), "--time", str(timeout_s), "--seed", "42", "--schedule"],
        input=inp_text,
        capture_output=True,
        text=True,
        check=True,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    data = json.loads(proc.stdout)
    feasible = bool(data.get("feasible", False))
    base_comp = int(data["base_compute"])
    if not feasible:
        return {
            "feasible": False,
            "base_compute": base_comp,
            "total_compute": base_comp,
            "overhead_pct": 0.0,
            "remat_ops": 0,
            "peak_mem": int(data.get("peak_mem", 0)),
            "remat_ms": round(dt_ms, 2),
        }

    ok, total_comp, peak_mem, peak_step, curve, buffers, exec_trace, err = _verify_and_extract_remat_intervals(
        gm.n_nodes, order, gm.node_names, tnames, comp, mem, edges, data["S"], data["R"], budget
    )
    if not ok:
        raise ValueError(f"remat_zero verification failed: {err}")
    if total_comp != int(data["total_compute"]) or peak_mem != int(data["peak_mem"]):
        raise ValueError(
            f"remat_zero parity mismatch: comp {total_comp} vs {data['total_compute']}, "
            f"peak {peak_mem} vs {data['peak_mem']}"
        )

    overhead_pct = ((total_comp - base_comp) / base_comp * 100.0) if base_comp > 0 else 0.0
    remat_ops = sum(1 for step in exec_trace if step["remat"])
    return {
        "feasible": True,
        "base_compute": base_comp,
        "total_compute": total_comp,
        "overhead_pct": round(overhead_pct, 2),
        "remat_ops": remat_ops,
        "peak_mem": peak_mem,
        "peak_step": peak_step,
        "curve": curve,
        "buffers": buffers,
        "exec_trace": exec_trace,
        "n_steps": len(curve),
        "remat_ms": round(dt_ms, 2),
    }


def optimize_graph(
    gm: GraphModel,
    alignment: int = 16,
    minpeak_timeout: float = 0.5,
    minimalloc_timeout: float = 2.0,
    budget_bytes: int | None = None,
    remat_enabled: bool = False,
    remat_timeout: float = 0.4,
) -> dict[str, Any]:
    """Run full verified Before vs After pipeline (2-Stage or 3-Stage with remat-zero)."""
    if alignment not in (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096):
        raise ValueError(f"Unsupported alignment: {alignment}")
    minpeak_timeout = max(0.1, min(10.0, float(minpeak_timeout)))
    minimalloc_timeout = max(1.0, min(10.0, float(minimalloc_timeout)))
    remat_timeout = max(0.1, min(5.0, float(remat_timeout)))

    # 1. Baseline: BFS topological order + Greedy First-Fit
    t0 = time.perf_counter()
    bfs_order = bfs_topological_order(gm.n_nodes, gm.tensors)
    bfs_peak, bfs_peak_step, bfs_curve, bfs_bufs = verify_schedule_and_lifetimes(gm, bfs_order)
    bfs_arena, bfs_offsets = greedy_first_fit_pack(bfs_bufs, alignment=alignment)
    verify_physical_arena(bfs_bufs, bfs_offsets, alignment=alignment)
    baseline_ms = (time.perf_counter() - t0) * 1000.0
    for b in bfs_bufs:
        b["remat"] = False
        b["offset"] = bfs_offsets[b["id"]]

    # 2. Stage 1: minpeak topological scheduling
    with tempfile.TemporaryDirectory(prefix="arenalab_") as td:
        tmp_dir = Path(td)
        opt_order, minpeak_ms = _run_minpeak(gm, tmp_dir, timeout_s=minpeak_timeout)
        mp_peak, mp_peak_step, mp_curve, mp_bufs = verify_schedule_and_lifetimes(gm, opt_order)
        for b in mp_bufs:
            b["remat"] = False

        # Determine effective budget
        if budget_bytes and budget_bytes > 0:
            eff_budget = int(budget_bytes)
        elif remat_enabled and gm.default_remat_budget > 0:
            eff_budget = gm.default_remat_budget
        elif gm.default_budget > 0:
            eff_budget = gm.default_budget
        else:
            eff_budget = int(mp_peak * (0.75 if remat_enabled else 1.15))

        # 3. Optional Stage 2: remat-zero activation checkpointing
        remat_info: dict[str, Any] = {
            "enabled": bool(remat_enabled),
            "applied": False,
            "feasible": True,
            "budget_target": eff_budget,
            "base_compute": 0,
            "total_compute": 0,
            "overhead_pct": 0.0,
            "remat_ops": 0,
            "remat_ms": 0.0,
            "reason": "",
        }
        active_bufs = mp_bufs
        active_peak = mp_peak
        active_peak_step = mp_peak_step
        active_curve = mp_curve
        active_n_steps = gm.n_nodes
        active_exec_trace = [
            {"step": i, "stage": i, "node": opt_order[i], "name": gm.node_names[opt_order[i]], "remat": False}
            for i in range(gm.n_nodes)
        ]

        if remat_enabled:
            if gm.n_nodes > 400:
                remat_info["feasible"] = False
                remat_info["reason"] = f"Graph has {gm.n_nodes} ops (remat-zero studio cap is 400 ops)"
            elif eff_budget >= mp_peak:
                remat_info["applied"] = False
                remat_info["feasible"] = True
                remat_info["reason"] = "Stage 1 minpeak already fits budget with 0% recomputation"
            else:
                rres = _run_remat_zero(gm, opt_order, budget=eff_budget, timeout_s=remat_timeout)
                remat_info["remat_ms"] = rres["remat_ms"]
                remat_info["base_compute"] = rres["base_compute"]
                remat_info["total_compute"] = rres["total_compute"]
                remat_info["overhead_pct"] = rres["overhead_pct"]
                remat_info["remat_ops"] = rres["remat_ops"]
                remat_info["feasible"] = rres["feasible"]
                if rres["feasible"]:
                    remat_info["applied"] = True
                    active_bufs = rres["buffers"]
                    active_peak = rres["peak_mem"]
                    active_peak_step = rres["peak_step"]
                    active_curve = rres["curve"]
                    active_n_steps = rres["n_steps"]
                    active_exec_trace = rres["exec_trace"]
                else:
                    remat_info["reason"] = f"Budget below feasible minimum cut; showing 2-stage minpeak layout"

        # 4. Stage 3: Greedy baseline (for Fragmentation Trap comparison) + fast-minimalloc exact packer
        opt_greedy_arena, opt_greedy_offsets = greedy_first_fit_pack(active_bufs, alignment=alignment)
        verify_physical_arena(active_bufs, opt_greedy_offsets, alignment=alignment)

        opt_arena, opt_offsets, minimalloc_ms = _run_fast_minimalloc(
            active_bufs,
            tmp_dir,
            cap_hint=opt_greedy_arena,
            alignment=alignment,
            timeout_s=minimalloc_timeout,
        )

    for b in active_bufs:
        b["offset"] = opt_offsets[b["id"]]

    # Metrics
    arena_cut_pct = (1.0 - opt_arena / bfs_arena) * 100.0 if bfs_arena > 0 else 0.0
    logical_cut_pct = (1.0 - active_peak / bfs_peak) * 100.0 if bfs_peak > 0 else 0.0
    bfs_frag_pct = ((bfs_arena - bfs_peak) / bfs_peak) * 100.0 if bfs_peak > 0 else 0.0
    opt_greedy_frag_pct = ((opt_greedy_arena - active_peak) / active_peak) * 100.0 if active_peak > 0 else 0.0
    opt_frag_pct = ((opt_arena - active_peak) / active_peak) * 100.0 if active_peak > 0 else 0.0
    total_opt_ms = minpeak_ms + remat_info["remat_ms"] + minimalloc_ms

    return {
        "graph": {
            "name": gm.name,
            "description": gm.description,
            "unit": gm.unit,
            "n_nodes": gm.n_nodes,
            "n_tensors": len(active_bufs),
            "node_names": gm.node_names,
            "is_training": gm.is_training,
        },
        "config": {
            "alignment": alignment,
            "minpeak_timeout": minpeak_timeout,
            "remat_timeout": remat_timeout,
            "minimalloc_timeout": minimalloc_timeout,
            "budget_bytes": eff_budget,
            "remat_enabled": bool(remat_enabled),
        },
        "remat": remat_info,
        "metrics": {
            "baseline_logical_peak": bfs_peak,
            "baseline_arena_bytes": bfs_arena,
            "baseline_frag_pct": round(bfs_frag_pct, 2),
            "baseline_fits_budget": bfs_arena <= eff_budget,
            "minpeak_logical_peak": mp_peak,
            "optimized_logical_peak": active_peak,
            "minpeak_greedy_arena_bytes": opt_greedy_arena,
            "opt_greedy_frag_pct": round(opt_greedy_frag_pct, 2),
            "opt_greedy_fits_budget": opt_greedy_arena <= eff_budget,
            "optimized_arena_bytes": opt_arena,
            "optimized_frag_pct": round(opt_frag_pct, 2),
            "optimized_fits_budget": opt_arena <= eff_budget,
            "arena_saved_bytes": bfs_arena - opt_arena,
            "arena_reduction_pct": round(arena_cut_pct, 2),
            "logical_peak_reduction_pct": round(logical_cut_pct, 2),
            "remat_overhead_pct": remat_info["overhead_pct"],
            "remat_ops": remat_info["remat_ops"],
            "baseline_ms": round(baseline_ms, 2),
            "minpeak_ms": round(minpeak_ms, 2),
            "remat_ms": round(remat_info["remat_ms"], 2),
            "fast_minimalloc_ms": round(minimalloc_ms, 2),
            "total_opt_ms": round(total_opt_ms, 2),
        },
        "verification": {
            "topo_valid": True,
            "remat_valid": bool(remat_info["feasible"]),
            "overlap_free": True,
            "alignment_valid": True,
            "alignment_bytes": alignment,
        },
        "baseline": {
            "schedule": bfs_order,
            "n_steps": gm.n_nodes,
            "peak_step": bfs_peak_step,
            "logical_peak": bfs_peak,
            "arena_bytes": bfs_arena,
            "live_curve": bfs_curve,
            "tensors": bfs_bufs,
        },
        "optimized": {
            "schedule": [step["node"] for step in active_exec_trace],
            "exec_trace": active_exec_trace,
            "n_steps": active_n_steps,
            "peak_step": active_peak_step,
            "logical_peak": active_peak,
            "arena_bytes": opt_arena,
            "live_curve": active_curve,
            "tensors": active_bufs,
        },
    }


def scan_pareto(
    gm: GraphModel,
    alignment: int = 16,
    ratios: list[float] | None = None,
) -> dict[str, Any]:
    """Sweep 5 VRAM budget levels on the minpeak-ordered DAG to build the Compute vs VRAM Pareto frontier."""
    if gm.n_nodes > 400:
        raise ValueError(f"Pareto scan supports up to 400 ops (got {gm.n_nodes})")
    ratios = ratios or [1.0, 0.85, 0.75, 0.65, 0.55]

    with tempfile.TemporaryDirectory(prefix="arenalab_pareto_") as td:
        tmp_dir = Path(td)
        opt_order, minpeak_ms = _run_minpeak(gm, tmp_dir, timeout_s=0.4)
        mp_peak, _, _, mp_bufs = verify_schedule_and_lifetimes(gm, opt_order)
        mp_greedy, _ = greedy_first_fit_pack(mp_bufs, alignment=alignment)
        mp_arena, _, _ = _run_fast_minimalloc(mp_bufs, tmp_dir, cap_hint=mp_greedy, alignment=alignment, timeout_s=1.0)

        points: list[dict[str, Any]] = []
        for r in ratios:
            budget = int(mp_peak * r)
            if r >= 0.999:
                points.append({
                    "ratio": 1.0,
                    "budget_bytes": mp_peak,
                    "feasible": True,
                    "logical_peak": mp_peak,
                    "greedy_arena_bytes": mp_greedy,
                    "minimalloc_arena_bytes": mp_arena,
                    "overhead_pct": 0.0,
                    "remat_ops": 0,
                })
                continue
            rres = _run_remat_zero(gm, opt_order, budget=budget, timeout_s=0.25)
            if not rres["feasible"]:
                points.append({
                    "ratio": round(r, 2),
                    "budget_bytes": budget,
                    "feasible": False,
                    "logical_peak": None,
                    "greedy_arena_bytes": None,
                    "minimalloc_arena_bytes": None,
                    "overhead_pct": None,
                    "remat_ops": None,
                })
                continue
            g_arena, _ = greedy_first_fit_pack(rres["buffers"], alignment=alignment)
            m_arena, _, _ = _run_fast_minimalloc(
                rres["buffers"], tmp_dir, cap_hint=g_arena, alignment=alignment, timeout_s=1.0
            )
            points.append({
                "ratio": round(r, 2),
                "budget_bytes": budget,
                "feasible": True,
                "logical_peak": rres["peak_mem"],
                "greedy_arena_bytes": g_arena,
                "minimalloc_arena_bytes": m_arena,
                "overhead_pct": rres["overhead_pct"],
                "remat_ops": rres["remat_ops"],
            })

    return {
        "graph_name": gm.name,
        "unit": gm.unit,
        "minpeak_logical_peak": mp_peak,
        "minpeak_ms": round(minpeak_ms, 2),
        "points": points,
    }


# ---------------------------------------------------------------------------
# Exporters: C99/C++20 arena_plan.h & standalone SVG comparison
# ---------------------------------------------------------------------------

def export_c_header(result: dict[str, Any], which: str = "optimized") -> str:
    plan = result[which]
    graph = result["graph"]
    cfg = result["config"]
    metrics = result["metrics"]
    remat = result.get("remat", {})
    safe_guard = "".join(c if c.isalnum() else "_" for c in graph["name"].upper())
    sched = plan["schedule"]
    remat_applied = 1 if (which == "optimized" and remat.get("applied")) else 0
    remat_ops = int(remat.get("remat_ops", 0)) if remat_applied else 0
    remat_ov = float(remat.get("overhead_pct", 0.0)) if remat_applied else 0.0

    lines = [
        f"/* Auto-generated by ArenaLab v0.3 (minpeak + remat-zero + fast-minimalloc)",
        f" * Model:      {graph['name']} ({graph['n_nodes']} ops, {len(plan['tensors'])} tensor lifetimes)",
        f" * Pipeline:   {'3-stage (minpeak -> remat-zero -> fast-minimalloc)' if remat_applied else '2-stage (minpeak -> fast-minimalloc)'}",
        f" * Arena:      {plan['arena_bytes']} {graph['unit']} (logical peak: {plan['logical_peak']}, alignment: {cfg['alignment']})",
        f" * Reduction:  -{metrics['arena_reduction_pct']}% vs BFS+Greedy ({metrics['baseline_arena_bytes']} -> {metrics['optimized_arena_bytes']})",
        f" * Remat:      enabled={remat_applied}, remat_ops={remat_ops}, compute_overhead=+{remat_ov:.2f}%",
        f" * Verified:   topological_valid=true, remat_valid=true, overlap_free=true, alignment_valid=true",
        f" */",
        f"#ifndef ARENALAB_{safe_guard}_PLAN_H",
        f"#define ARENALAB_{safe_guard}_PLAN_H",
        "",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        f"#define ARENA_TOTAL_BYTES        ({plan['arena_bytes']}ULL)",
        f"#define ARENA_LOGICAL_PEAK       ({plan['logical_peak']}ULL)",
        f"#define ARENA_ALIGNMENT          ({cfg['alignment']}U)",
        f"#define ARENA_NUM_OPS            ({graph['n_nodes']}U)",
        f"#define ARENA_NUM_EXEC_OPS       ({len(sched)}U)",
        f"#define ARENA_NUM_TENSORS        ({len(plan['tensors'])}U)",
        f"#define ARENA_REMAT_ENABLED      ({remat_applied}U)",
        f"#define ARENA_NUM_REMAT_OPS      ({remat_ops}U)",
        "",
        "typedef struct ArenaTensorSlice {",
        "    uint32_t id;",
        "    const char* name;",
        "    size_t offset;",
        "    size_t size;",
        "    uint32_t birth_step;",
        "    uint32_t death_step; /* half-open [birth_step, death_step) */",
        "    uint8_t is_remat;",
        "} ArenaTensorSlice;",
        "",
        "static const ArenaTensorSlice ARENA_TENSORS[ARENA_NUM_TENSORS] = {",
    ]
    for b in sorted(plan["tensors"], key=lambda x: x["id"]):
        cname = b["name"].replace('"', '\\"')
        is_r = 1 if b.get("remat") else 0
        lines.append(
            f'    {{ {b["id"]}U, "{cname}", {b["offset"]}ULL, {b["size"]}ULL, {b["lower"]}U, {b["upper"]}U, {is_r}U }},'
        )
    lines.append("};")
    lines.append("")
    lines.append("static const uint32_t ARENA_EXEC_SCHEDULE[ARENA_NUM_EXEC_OPS] = {")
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
        p_steps = max(int(plan.get("n_steps", g["n_nodes"])), 1)
        out = [
            f'<rect x="{x0:.1f}" y="{pad_t}" width="{panel_w:.1f}" height="{panel_h}" rx="8" fill="#0f172a" stroke="#1e293b" stroke-width="1.5"/>',
            f'<text x="{x0:.1f}" y="{pad_t - 14}" fill="#e2e8f0" font-size="14" font-weight="600">{html.escape(title)}</text>',
        ]
        # Tensor rectangles
        for b in plan["tensors"]:
            rx = x0 + (b["lower"] / p_steps) * panel_w
            rw = max(1.5, ((b["upper"] - b["lower"]) / p_steps) * panel_w - 0.5)
            rh = max(1.5, (b["size"] / max_y) * panel_h - 0.5)
            ry = pad_t + panel_h - ((b["offset"] + b["size"]) / max_y) * panel_h
            if b.get("remat"):
                fill = "#a78bfa"
                opacity = "0.90"
            elif b["at_peak"]:
                fill = "#f59e0b"
                opacity = "0.88"
            else:
                fill = accent
                opacity = "0.68"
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

    remat = result.get("remat", {})
    remat_applied = bool(remat.get("applied"))
    after_label = (
        f'AFTER: 3-Stage minpeak+remat+minimalloc ({_fmt_bytes(m["optimized_arena_bytes"], unit)}, +{m.get("remat_overhead_pct", 0)}% comp)'
        if remat_applied
        else f'AFTER: minpeak + fast-minimalloc ({_fmt_bytes(m["optimized_arena_bytes"], unit)}, {m["optimized_frag_pct"]}% frag)'
    )
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#020617;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;">',
        f'<text x="{pad_l}" y="34" fill="#f8fafc" font-size="20" font-weight="700">ArenaLab v0.3 — {html.escape(g["name"])}</text>',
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
        after_label,
        "#10b981",
    ))
    parts.append(f'<text x="{pad_l}" y="{H - 16}" fill="#64748b" font-size="11">X-axis: Execution step · Y-axis: Static arena byte offset (0..{_fmt_bytes(max_y, unit)}) · Amber = peak-step · Violet = rematerialized</text>')
    parts.append("</svg>")
    return "\n".join(parts)
