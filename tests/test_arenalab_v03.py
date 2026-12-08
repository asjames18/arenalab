#!/usr/bin/env python3
"""Automated end-to-end verification & API test suite for ArenaLab v0.3 (3-stage pipeline)."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import engine
import server


def _enc_varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_varint(field_num: int, val: int) -> bytes:
    return _enc_varint((field_num << 3) | 0) + _enc_varint(val)


def _pb_bytes(field_num: int, data: bytes) -> bytes:
    return _enc_varint((field_num << 3) | 2) + _enc_varint(len(data)) + data


def _pb_str(field_num: int, s: str) -> bytes:
    return _pb_bytes(field_num, s.encode("utf-8"))


def _make_onnx_value_info(name: str, elem_type: int, dims: list[int]) -> bytes:
    shape_pb = b"".join(_pb_bytes(1, _pb_varint(1, d)) for d in dims)
    tensor_type = _pb_varint(1, elem_type) + _pb_bytes(2, shape_pb)
    type_proto = _pb_bytes(1, tensor_type)
    return _pb_str(1, name) + _pb_bytes(2, type_proto)


def _make_onnx_node(inputs: list[str], outputs: list[str], name: str, op_type: str) -> bytes:
    return (
        b"".join(_pb_str(1, i) for i in inputs)
        + b"".join(_pb_str(2, o) for o in outputs)
        + _pb_str(3, name)
        + _pb_str(4, op_type)
    )


def build_synthetic_onnx_model() -> bytes:
    nodes = [
        _make_onnx_node(["x", "w_stem"], ["stem_out"], "StemConv", "Conv"),
        _make_onnx_node(["stem_out", "w_a1"], ["a1"], "BranchA_Conv1", "Conv"),
        _make_onnx_node(["a1"], ["a2"], "BranchA_Relu", "Relu"),
        _make_onnx_node(["a2", "w_a2"], ["a3"], "BranchA_Conv2", "Conv"),
        _make_onnx_node(["stem_out", "w_b1"], ["b1"], "BranchB_Conv1", "Conv"),
        _make_onnx_node(["b1"], ["b2"], "BranchB_Relu", "Relu"),
        _make_onnx_node(["a3", "b2"], ["y"], "MergeConcat", "Concat"),
    ]
    inits = [_pb_str(8, w) for w in ("w_stem", "w_a1", "w_a2", "w_b1")]
    vinfos = [
        _make_onnx_value_info("x", 1, [1, 16, 32, 32]),
        _make_onnx_value_info("stem_out", 1, [1, 32, 32, 32]),
        _make_onnx_value_info("a1", 1, [1, 64, 32, 32]),
        _make_onnx_value_info("a2", 1, [1, 64, 32, 32]),
        _make_onnx_value_info("a3", 10, [1, 32, 32, 32]),
        _make_onnx_value_info("b1", 1, [1, 48, 32, 32]),
        _make_onnx_value_info("b2", 10, [1, 32, 32, 32]),
        _make_onnx_value_info("y", 10, [1, 64, 32, 32]),
    ]
    graph_pb = (
        b"".join(_pb_bytes(1, n) for n in nodes)
        + _pb_str(2, "MultiBranchEdgeNet")
        + b"".join(_pb_bytes(5, i) for i in inits)
        + _pb_bytes(11, vinfos[0])
        + _pb_bytes(12, vinfos[-1])
        + b"".join(_pb_bytes(13, v) for v in vinfos[1:-1])
    )
    return _pb_varint(1, 8) + _pb_bytes(7, graph_pb)


def _http_req(url: str, payload: dict | None = None) -> tuple[int, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            ctype = resp.headers.get("Content-Type", "")
            return resp.status, json.loads(raw) if "application/json" in ctype else raw
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def main() -> None:
    t0 = time.perf_counter()
    srv = server.make_server(host="127.0.0.1", port=0, quiet=True)
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    summary: dict[str, Any] = {"tests": {}, "training_presets": {}, "inference_presets": {}, "pareto": {}}

    try:
        # Test 1: Health & Presets
        st, health = _http_req(f"{base}/api/health")
        assert st == 200 and health["ok"] and health["version"] == "0.3.0", health
        assert health["minpeak_ready"] and health["remat_zero_ready"] and health["fast_minimalloc_ready"], health
        st, pdata = _http_req(f"{base}/api/presets")
        assert st == 200 and len(pdata["presets"]) == 7, pdata
        train_ids = [p["id"] for p in pdata["presets"] if p["is_training"]]
        infer_ids = [p["id"] for p in pdata["presets"] if not p["is_training"]]
        assert len(train_ids) == 3 and len(infer_ids) == 4, (train_ids, infer_ids)
        summary["tests"]["1_health_and_presets"] = "PASS"

        # Test 2: All 3 Training Presets in 3-Stage Remat Mode
        sample_3stage: dict[str, Any] | None = None
        for pid in train_ids:
            st, res = _http_req(f"{base}/api/optimize", {"preset": pid, "remat_enabled": True, "alignment": 64})
            assert st == 200, (pid, res)
            assert res["verification"]["topo_valid"] and res["verification"]["overlap_free"]
            assert res["verification"]["remat_valid"] and res["verification"]["alignment_valid"]
            assert res["remat"]["applied"] is True, f"{pid} did not apply remat: {res['remat']}"
            assert res["remat"]["remat_ops"] > 0, pid
            m = res["metrics"]
            assert m["optimized_arena_bytes"] <= m["minpeak_greedy_arena_bytes"], (pid, m)
            assert m["optimized_arena_bytes"] < m["baseline_arena_bytes"], (pid, m)
            summary["training_presets"][pid] = {
                "baseline_arena_mb": round(m["baseline_arena_bytes"] / (1024 * 1024), 2),
                "minpeak_peak_mb": round(m["minpeak_logical_peak"] / (1024 * 1024), 2),
                "remat_greedy_mb": round(m["minpeak_greedy_arena_bytes"] / (1024 * 1024), 2),
                "optimized_arena_mb": round(m["optimized_arena_bytes"] / (1024 * 1024), 2),
                "arena_reduction_pct": m["arena_reduction_pct"],
                "remat_overhead_pct": m["remat_overhead_pct"],
                "remat_ops": m["remat_ops"],
                "opt_frag_pct": m["optimized_frag_pct"],
                "greedy_frag_pct": m["opt_greedy_frag_pct"],
                "total_ms": m["total_opt_ms"],
            }
            if sample_3stage is None:
                sample_3stage = res
        summary["tests"]["2_training_3stage_presets"] = "PASS"

        # Test 3: All 4 Inference Presets in 2-Stage Mode (Zero Regressions)
        for pid in infer_ids:
            st, res = _http_req(f"{base}/api/optimize", {"preset": pid, "remat_enabled": False, "alignment": 16})
            assert st == 200, (pid, res)
            assert res["verification"]["topo_valid"] and res["verification"]["overlap_free"]
            m = res["metrics"]
            assert m["optimized_arena_bytes"] <= m["baseline_arena_bytes"], (pid, m)
            summary["inference_presets"][pid] = {
                "baseline_arena": m["baseline_arena_bytes"],
                "optimized_arena": m["optimized_arena_bytes"],
                "arena_reduction_pct": m["arena_reduction_pct"],
                "opt_frag_pct": m["optimized_frag_pct"],
                "total_ms": m["total_opt_ms"],
            }
        summary["tests"]["3_inference_2stage_presets"] = "PASS"

        # Test 4: Pareto Frontier API
        for pid in ("microbatch_4x_train", "unet_skip_train"):
            st, par = _http_req(f"{base}/api/pareto", {"preset": pid, "alignment": 64})
            assert st == 200, (pid, par)
            pts = par["points"]
            assert len(pts) == 5, pts
            feas = [p for p in pts if p["feasible"]]
            assert len(feas) >= 3, f"Expected >=3 feasible Pareto points for {pid}, got {pts}"
            for p in feas:
                assert p["minimalloc_arena_bytes"] <= p["greedy_arena_bytes"], p
            summary["pareto"][pid] = {
                "feasible_points": len(feas),
                "points": [
                    {
                        "ratio": p["ratio"],
                        "feasible": p["feasible"],
                        "greedy_mb": round(p["greedy_arena_bytes"] / (1024 * 1024), 2) if p["feasible"] else None,
                        "minimalloc_mb": round(p["minimalloc_arena_bytes"] / (1024 * 1024), 2) if p["feasible"] else None,
                        "overhead_pct": p["overhead_pct"],
                    }
                    for p in pts
                ],
            }
        summary["tests"]["4_pareto_frontier_api"] = "PASS"

        # Test 5: Synthetic Binary ONNX Upload
        onnx_b64 = base64.b64encode(build_synthetic_onnx_model()).decode("ascii")
        st, onnx_res = _http_req(
            f"{base}/api/optimize",
            {"format": "onnx_b64", "filename": "edge_net.onnx", "content": onnx_b64, "remat_enabled": False},
        )
        assert st == 200 and onnx_res["verification"]["overlap_free"], onnx_res
        summary["tests"]["5_binary_onnx_upload"] = "PASS"

        # Test 6: C99 Header Export (gcc -std=c99 -Wall -Wextra -Werror) + SVG Export with Violet Remat
        assert sample_3stage is not None
        st, hdr = _http_req(f"{base}/api/export/header", {"result": sample_3stage})
        assert st == 200 and "ARENA_REMAT_ENABLED      (1U)" in hdr and "ARENA_EXEC_SCHEDULE" in hdr
        with tempfile.TemporaryDirectory() as td:
            hpath = Path(td) / "arena_plan.h"
            cpath = Path(td) / "check.c"
            opath = Path(td) / "check"
            hpath.write_text(hdr, encoding="utf-8")
            cpath.write_text(
                '#include "arena_plan.h"\n'
                "#include <stdio.h>\n"
                "int main(void) {\n"
                "    static uint8_t buf[1024];\n"
                "    (void)arena_tensor_ptr(buf, 0);\n"
                "    printf(\"%u %u %u\\n\", ARENA_REMAT_ENABLED, ARENA_NUM_REMAT_OPS, ARENA_NUM_EXEC_OPS);\n"
                "    return (ARENA_REMAT_ENABLED == 1U && ARENA_NUM_REMAT_OPS > 0U) ? 0 : 1;\n"
                "}\n",
                encoding="utf-8",
            )
            subprocess.run(["gcc", "-std=c99", "-Wall", "-Wextra", "-Werror", str(cpath), "-o", str(opath)], check=True)
            subprocess.run([str(opath)], check=True, capture_output=True, text=True)

        st, svg = _http_req(f"{base}/api/export/svg", {"result": sample_3stage})
        assert st == 200 and "#a78bfa" in svg, "Expected violet remat slices in exported SVG"
        ET.fromstring(svg)  # valid XML
        summary["tests"]["6_c99_header_and_svg_export"] = "PASS"

        # Test 7: Graceful Infeasible Budget Fallback
        st, inf_res = _http_req(
            f"{base}/api/optimize",
            {"preset": "microbatch_4x_train", "remat_enabled": True, "budget_bytes": 1024},
        )
        assert st == 200 and inf_res["remat"]["feasible"] is False and inf_res["verification"]["overlap_free"]
        summary["tests"]["7_infeasible_budget_fallback"] = "PASS"

    finally:
        srv.shutdown()
        srv.server_close()

    elapsed = round(time.perf_counter() - t0, 2)
    summary["elapsed_s"] = elapsed
    summary["all_passed"] = True
    out_path = ROOT / "results.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
