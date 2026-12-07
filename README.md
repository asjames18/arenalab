# ArenaLab

**Netron meets Godbolt for ML Memory — a zero-dependency interactive web studio for visualizing and optimizing neural network peak RAM, tensor lifetimes, and static SRAM/VRAM arena packing.**

![ArenaLab Before vs After Memory Arena Comparison](assets/sample_inception_arena.svg)

## What Problem Does This Solve?

Squeezing a neural network into tight SRAM or VRAM (edge NPUs, mobile GPUs, microcontrollers, or custom AI accelerators) requires solving two coupled problems:
1. **Execution order** (*when* each tensor lives) — poor ordering causes unnecessary peak-memory spikes.
2. **Static arena packing** (*where* each tensor sits in bytes) — naive greedy allocators leave fragmented gaps and blow past hardware RAM caps.

**ArenaLab** chains two zero-dependency C++20 engines — [`minpeak`](https://github.com/asjames18/minpeak) (exact & anytime minimum-peak-memory DAG scheduler) and [`fast-minimalloc`](https://github.com/asjames18/fast-minimalloc) (23.6× faster static memory packer) — behind a local-first interactive visual studio so ML compiler and edge-AI engineers can:

- **Drop in real models** — zero-dependency binary **`.onnx`** protobuf parser (auto-excludes static weights, computes FP32/FP16/BF16/INT8 activation sizes), plus **`.dag`** and **`.json`** graphs.
- **Inspect Before vs. After 2D memory arenas** — synchronized hover/click tensor inspector, peak-step bottleneck breakdown, and fragmentation metrics.
- **Test hardware budgets live** — drag a **Hardware SRAM/VRAM Budget Cap** (`FITS` / `OOM` live status) and toggle byte alignment (`16B / 64B / 256B / 512B`).
- **Export production artifacts** — verified C99/C++20 `arena_plan.h` header (bounds/alignment/zero-overlap checked), `schedule.json`, and publication-ready SVG charts.

## Verified Results

All 6 automated test suites (`make test`) pass, including compiling and executing the exported C++20 `arena_plan.h` verification harness:

| Model / Preset | Ops | Baseline (BFS + Greedy) | **ArenaLab (`minpeak` + `fast-minimalloc`)** | Arena Saved | Final Frag | Runtime |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `inception_edge` | 50 | 1.62 MB | **1.12 MB** | **-30.77%** | **0.00%** | **6.3 ms** |
| `unet_skip_edge` | 37 | 1.12 MB | **1.00 MB** | **-11.11%** | **0.00%** | **7.6 ms** |
| `transformer_moe_3l` | 58 | 2.00 MB | **1.62 MB** | **-18.75%** | **0.00%** | **8.0 ms** |
| Binary `.onnx` fixture (`64B` align) | 9 | 896 KB | **640 KB** | **-28.57%** | **0.00%** | **<10 ms** |
| `icml24_sparse_1k` | 810 | 6,995,126 | **530,953** | **-92.41% (13.2×)** | 26.62% | 3.57 s |

## Quick Start

Requirements: any C++20 compiler (`g++` or `clang++`) and Python 3.10+. **Zero `pip` or `npm` packages required.**

```bash
# 1. Build bundled C++20 solvers (minpeak + fast-minimalloc)
make

# 2. Launch the interactive web studio on http://127.0.0.1:8765
make serve

# 3. Run the full automated test suite
make test
```

Open **`http://127.0.0.1:8765`** in your browser to explore the built-in presets or drag and drop your own `.onnx`, `.dag`, or `.json` graph.

## Architecture

```text
arenalab/
├── solvers/
│   ├── minpeak.cpp           # Stage 1: Minimum-peak-memory DAG scheduler
│   └── fast_minimalloc.cpp   # Stage 2: Exact static byte-offset arena packer
├── engine.py                 # Zero-dep binary ONNX parser, pipeline & C/SVG exporters
├── server.py                 # Localhost Python HTTP API & static asset server
├── static/index.html         # Dark-mode interactive Before/After 2D canvas studio
├── examples/                 # Bundled ICML'24 1k-node sparse benchmark DAG
└── tests/test_arenalab.py    # 6-suite end-to-end verification (incl. C++ header compile test)
```

## Companion Repositories

- **[`asjames18/minpeak`](https://github.com/asjames18/minpeak)** — standalone minimum-peak-memory DAG scheduler
- **[`asjames18/fast-minimalloc`](https://github.com/asjames18/fast-minimalloc)** — standalone static memory allocator (drop-in for `google/minimalloc`)
- **[`asjames18/egraph-lns`](https://github.com/asjames18/egraph-lns)** — zero-unsafe Rust e-graph DAG extractor

## Contributing

Contributions — new model importers (TorchFX, TFLite, StableHLO), UI improvements, and real-world ONNX benchmarks — are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE).
