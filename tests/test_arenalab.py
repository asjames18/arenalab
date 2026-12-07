#!/usr/bin/env python3
"""Automated end-to-end verification & API test suite for ArenaLab v0.1."""

from __future__ import annotations

import base64
import json
import subprocess
import tempfile
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import engine
import server


# ---------------------------------------------------------------------------
# Minimal Protobuf wire encoder to build a real binary .onnx fixture
# ---------------------------------------------------------------------------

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
    """Build a valid multi-branch ONNX ModelProto (FP32 + FP16 activations + weight initializers)."""
    nodes = [
        _make_onnx_node(["x", "w_stem"], ["stem_out"], "StemConv", "Conv"),
        # Branch A (deep heavy)
        _make_onnx_node(["stem_out", "w_a1"], ["a1"], "BranchA_Conv1", "Conv"),
        _make_onnx_node(["a1"], ["a2"], "BranchA_Relu", "Relu"),
        _make_onnx_node(["a2", "w_a2"], ["a3"], "BranchA_Conv2", "Conv"),
        # Branch B (parallel heavy)
        _make_onnx_node(["stem_out", "w_b1"], ["b1"], "BranchB_Conv1", "Conv"),
        _make_onnx_node(["b1"], ["b2"], "BranchB_Relu", "Relu"),
        # Branch C (parallel medium)
        _make_onnx_node(["stem_out", "w_c1"], ["c1"], "BranchC_Conv1", "Conv"),
        # Merge
        _make_onnx_node(["a3", "b2", "c1"], ["y"], "MergeConcat", "Concat"),
    ]
    # Weight initializers (must be excluded from activation arena)
    inits = [
        _pb_str(8, wname) for wname in ("w_stem", "w_a1", "w_a2", "w_b1", "w_c1")
    ]
    # Shapes: [1, C, 32, 32] in FP32 (elem_type=1, 4 bytes) or FP16 (elem_type=10, 2 bytes)
    vinfos = [
        _make_onnx_value_info("x", 1, [1, 16, 32, 32]),        # 64 KB
        _make_onnx_value_info("stem_out", 1, [1, 32, 32, 32]), # 128 KB
        _make_onnx_value_info("a1", 1, [1, 64, 32, 32]),       # 256 KB
        _make_onnx_value_info("a2", 1, [1, 64, 32, 32]),       # 256 KB
        _make_onnx_value_info("a3", 10, [1, 32, 32, 32]),      # 64 KB (FP16)
        _make_onnx_value_info("b1", 1, [1, 48, 32, 32]),       # 192 KB
        _make_onnx_value_info("b2", 10, [1, 32, 32, 32]),      # 64 KB (FP16)
        _make_onnx_value_info("c1", 10, [1, 32, 32, 32]),      # 64 KB (FP16)
        _make_onnx_value_info("y", 10, [1, 96, 32, 32]),       # 192 KB (FP16)
    ]
    graph_pb = (
        b"".join(_pb_bytes(1, n) for n in nodes)
        + _pb_str(2, "MultiBranchEdgeNet")
        + b"".join(_pb_bytes(5, i) for i in inits)
        + _pb_bytes(11, vinfos[0])  # input
        + _pb_bytes(12, vinfos[-1]) # output
        + b"".join(_pb_bytes(13, v) for v in vinfos[1:-1])  # value_info
    )
    # ModelProto: ir_version=8 (field 1), graph (field 7)
    return _pb_varint(1, 8) + _pb_bytes(7, graph_pb)


def _http_json(url: str, payload: dict | None = None) -> tuple[int, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read().decode("utf-8")
            ctype = resp.headers.get("Content-Type", "")
            return resp.status, json.loads(raw) if "application/json" in ctype else raw
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def run_all_tests() -> dict:
    summary: dict[str, any] = {"tests": [], "preset_metrics": []}

    # 1. Test all presets + independent verification
    presets = engine.get_presets()
    assert len(presets) >= 3, f"Expected >=3 presets, got {len(presets)}"
    for pid, gm in presets.items():
        budget = 1.5 if gm.n_nodes > 200 else 0.5
        res = engine.optimize_graph(gm, alignment=16, minpeak_timeout=budget, minimalloc_timeout=2.0)
        assert res["verification"]["topo_valid"] is True
        assert res["verification"]["overlap_free"] is True
        assert res["verification"]["alignment_valid"] is True
        assert res["metrics"]["optimized_arena_bytes"] <= res["metrics"]["baseline_arena_bytes"]
        summary["preset_metrics"].append({
            "preset": pid,
            "nodes": res["graph"]["n_nodes"],
            "tensors": res["graph"]["n_tensors"],
            "baseline_arena": res["metrics"]["baseline_arena_bytes"],
            "optimized_arena": res["metrics"]["optimized_arena_bytes"],
            "reduction_pct": res["metrics"]["arena_reduction_pct"],
            "frag_pct": res["metrics"]["optimized_frag_pct"],
            "runtime_ms": res["metrics"]["total_opt_ms"],
        })
    summary["tests"].append({"name": "presets_end_to_end_verified", "status": "PASS", "count": len(presets)})

    # 2. Alignment variants (16B, 64B, 256B)
    gm_inc = presets["inception_edge"]
    for align in (16, 64, 256):
        res = engine.optimize_graph(gm_inc, alignment=align, minpeak_timeout=0.3, minimalloc_timeout=1.5)
        for t in res["optimized"]["tensors"]:
            assert t["offset"] % align == 0, f"Offset {t['offset']} not {align}-byte aligned"
    summary["tests"].append({"name": "alignment_variants_16_64_256", "status": "PASS"})

    # 3. Zero-dep binary .onnx protobuf parser + optimizer
    onnx_bytes = build_synthetic_onnx_model()
    gm_onnx = engine.parse_onnx_bytes(onnx_bytes, name="MultiBranchEdgeNet")
    assert gm_onnx.name == "MultiBranchEdgeNet"
    assert gm_onnx.n_nodes == 9  # Graph_Input + 8 ops
    assert len(gm_onnx.tensors) == 9  # weights excluded, 9 activation tensors
    size_map = {t[3]: t[1] for t in gm_onnx.tensors}
    assert size_map["a1"] == 1 * 64 * 32 * 32 * 4  # 262144 bytes (FP32)
    assert size_map["a3"] == 1 * 32 * 32 * 32 * 2  # 65536 bytes (FP16)
    res_onnx = engine.optimize_graph(gm_onnx, alignment=64, minpeak_timeout=0.3, minimalloc_timeout=1.5)
    assert res_onnx["verification"]["overlap_free"] is True
    assert res_onnx["metrics"]["optimized_arena_bytes"] < res_onnx["metrics"]["baseline_arena_bytes"]
    summary["tests"].append({
        "name": "zero_dep_binary_onnx_parse_and_optimize",
        "status": "PASS",
        "baseline_bytes": res_onnx["metrics"]["baseline_arena_bytes"],
        "optimized_bytes": res_onnx["metrics"]["optimized_arena_bytes"],
        "reduction_pct": res_onnx["metrics"]["arena_reduction_pct"],
    })

    # 4. C99/C++20 arena_plan.h compilation + runtime self-check with g++ -Werror
    header_code = engine.export_c_header(res_onnx)
    with tempfile.TemporaryDirectory(prefix="arenalab_cpp_") as td:
        tdir = Path(td)
        (tdir / "arena_plan.h").write_text(header_code)
        harness = tdir / "check_header.cpp"
        harness.write_text(
            '#include "arena_plan.h"\n'
            '#include <cassert>\n'
            '#include <vector>\n'
            'int main() {\n'
            '  std::vector<uint8_t> arena(ARENA_TOTAL_BYTES, 0);\n'
            '  for (uint32_t i = 0; i < ARENA_NUM_TENSORS; ++i) {\n'
            '    const auto& a = ARENA_TENSORS[i];\n'
            '    assert(a.offset % ARENA_ALIGNMENT == 0);\n'
            '    assert(a.offset + a.size <= ARENA_TOTAL_BYTES);\n'
            '    uint8_t* ptr = arena_tensor_ptr(arena.data(), i);\n'
            '    assert(ptr == arena.data() + a.offset);\n'
            '    for (uint32_t j = i + 1; j < ARENA_NUM_TENSORS; ++j) {\n'
            '      const auto& b = ARENA_TENSORS[j];\n'
            '      bool time_ov = (a.birth_step < b.death_step) && (b.birth_step < a.death_step);\n'
            '      bool addr_ov = (a.offset < b.offset + b.size) && (b.offset < a.offset + a.size);\n'
            '      assert(!(time_ov && addr_ov));\n'
            '    }\n'
            '  }\n'
            '  return 0;\n'
            '}\n'
        )
        bin_path = tdir / "check_header"
        subprocess.run(
            ["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror", str(harness), "-o", str(bin_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run([str(bin_path)], check=True)
    summary["tests"].append({"name": "exported_c_header_gxx_werror_compile_and_run", "status": "PASS"})

    # 5. Standalone SVG XML validity
    svg_text = engine.export_svg(res_onnx)
    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")
    summary["tests"].append({"name": "exported_svg_valid_xml", "status": "PASS", "bytes": len(svg_text)})

    # 6. Live HTTP server API tests
    srv = server.make_server(host="127.0.0.1", port=0, quiet=True)
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        st, html_body = _http_json(f"{base}/")
        assert st == 200 and "ArenaLab" in html_body

        st, health = _http_json(f"{base}/api/health")
        assert st == 200 and health["ok"] is True and health["minpeak_ready"] and health["fast_minimalloc_ready"]

        st, plist = _http_json(f"{base}/api/presets")
        assert st == 200 and len(plist["presets"]) >= 3

        st, opt_res = _http_json(f"{base}/api/optimize", {"preset": "transformer_moe_3l", "alignment": 16})
        assert st == 200 and opt_res["verification"]["overlap_free"] is True

        st, onnx_api = _http_json(f"{base}/api/optimize", {
            "format": "onnx_b64",
            "filename": "synthetic.onnx",
            "content": base64.b64encode(onnx_bytes).decode("ascii"),
            "alignment": 64,
        })
        assert st == 200 and onnx_api["graph"]["name"] == "MultiBranchEdgeNet"

        st, hdr = _http_json(f"{base}/api/export/header", {"result": opt_res})
        assert st == 200 and "ARENA_TOTAL_BYTES" in hdr

        st, svg_api = _http_json(f"{base}/api/export/svg", {"result": opt_res})
        assert st == 200 and svg_api.startswith("<svg")

        st, bad = _http_json(f"{base}/api/optimize", {"preset": "does_not_exist"})
        assert st == 400 and "error" in bad
    finally:
        srv.shutdown()
        srv.server_close()

    summary["tests"].append({"name": "http_server_api_8_endpoints", "status": "PASS"})
    summary["all_passed"] = True
    return summary


if __name__ == "__main__":
    res = run_all_tests()
    out_path = Path(__file__).resolve().parent / "test_results.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
