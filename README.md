# ArenaLab

**Netron meets Godbolt for ML Memory — a zero-dependency interactive web studio for visualizing and optimizing neural network peak RAM, tensor lifetimes, and static SRAM/VRAM arena packing across inference and training graphs.**

![ArenaLab Before vs After Memory Arena Comparison](assets/sample_inception_arena.svg)

## What Problem Does This Solve?

Squeezing a neural network into tight SRAM or VRAM (edge NPUs, mobile GPUs, microcontrollers, or custom AI accelerators) requires solving three coupled problems:
1. **Execution order** (*when* each tensor lives) — poor ordering causes unnecessary peak-memory spikes.
2. **Activation checkpointing** (*what* to recompute) — training graphs must discard and recompute activations to fit a hardware cap.
3. **Static arena packing** (*where* each tensor sits in bytes) — naive greedy allocators leave fragmented gaps and blow past hardware RAM caps even when logical live memory fits.

**ArenaLab v0.3** chains three zero-dependency C++20 engines — [`minpeak`](https://github.com/asjames18/minpeak) (minimum-peak-memory DAG scheduler), [`remat-zero`](https://github.com/asjames18/remat-zero) (exact activation-checkpointing solver), and [`fast-minimalloc`](https://github.com/asjames18/fast-minimalloc) (exact static arena packer) — behind a local-first interactive visual studio so ML compiler and edge-AI engineers can:

- **Drop in real models** — zero-dependency binary **`.onnx`** protobuf parser (auto-excludes static weights, computes FP32/FP16/BF16/INT8 activation sizes), plus **`.dag`** and **`.json`** graphs; inference and Forward+Backward training presets built in.
- **Solve for a hardware cap** — toggle 3-stage rematerialization or drag the SRAM/VRAM budget and click **Solve for Cap**; rematerialized tensor slices are highlighted in violet.
- **Sweep the Compute vs. VRAM Pareto frontier** (`/api/pareto`) — five budget points showing exactly where greedy packing falls into the fragmentation trap while the exact packer still fits; click any point to apply that budget.
- **Inspect Before vs. After 2D memory arenas** — synchronized hover/click tensor inspector, peak-step bottleneck breakdown, and fragmentation metrics.
- **Export production artifacts** — verified C99/C++20 `arena_plan.h` header (including the remat execution schedule, bounds/alignment/zero-overlap checked), `schedule.json`, and publication-ready SVG charts.

## Verified Results

All automated test suites (`make test`) pass, including compiling and executing the exported C99 `arena_plan.h` verification harness.

### 3-Stage Training Presets (`minpeak` -> `remat-zero` -> `fast-minimalloc`)

| Preset | Baseline (BFS + Greedy) | **ArenaLab v0.3** | VRAM Saved | Remat Compute | Final Frag |
| --- | ---: | ---: | ---: | ---: | ---: |
| `microbatch_4x_train` | 1,916 MB | **377 MB** (fits 380 MB cap; Greedy needs 456 MB and OOMs) | **-80.32%** | +13.05% | **0.00%** |
| `multitask_3head_train` | 1,610 MB | **479 MB** | **-70.25%** | +11.07% | **0.00%** |
| `unet_skip_train` | 1,112 MB | **516 MB** | **-53.60%** | +27.55% | **0.00%** |

### 2-Stage Inference Presets (no regressions vs v0.2)

| Model / Preset | Ops | Baseline (BFS + Greedy) | **ArenaLab** | Arena Saved | Final Frag |
| --- | ---: | ---: | ---: | ---: | ---: |
| `inception_edge` | 50 | 1.62 MB | **1.12 MB** | **-30.77%** | **0.00%** |
| `unet_skip_edge` | 37 | 1.12 MB | **1.00 MB** | **-11.11%** | **0.00%** |
| `transformer_moe_3l` | 58 | 2.00 MB | **1.62 MB** | **-18.75%** | **0.00%** |
| Binary `.onnx` fixture (`64B` align) | 9 | 896 KB | **640 KB** | **-28.57%** | **0.00%** |
| `icml24_sparse_1k` | 810 | 6,995,126 B | **506,174 B** | **-92.76% (13.2x)** | 6.86% |

## Quick Start

Requirements: any C++20 compiler (`g++` or `clang++`) and Python 3.10+. **Zero `pip` or `npm` packages required.**

```bash
# 1. Build bundled C++20 solvers (minpeak + remat-zero + fast-minimalloc)
make

# 2. Launch the interactive web studio on http://127.0.0.1:8765
make serve

# 3. Run the full automated test suites
make test
```

Open **`http://127.0.0.1:8765`** in your browser to explore the built-in presets or drag and drop your own `.onnx`, `.dag`, or `.json` graph.

## Architecture

```text
arenalab/
├── solvers/
│   ├── minpeak.cpp           # Stage 1: Minimum-peak-memory DAG scheduler
│   ├── remat_zero.cpp        # Stage 2: Activation checkpointing (exact k-tensor DP + LNS)
│   └── fast_minimalloc.cpp   # Stage 3: Exact static byte-offset arena packer
├── engine.py                 # Zero-dep binary ONNX parser, 3-stage pipeline, Pareto sweep & C/SVG exporters
├── server.py                 # Localhost Python HTTP API & static asset server
├── static/index.html         # Dark-mode interactive Before/After 2D canvas studio
├── examples/                 # Bundled ICML'24 1k-node sparse benchmark DAG
└── tests/                    # End-to-end verification (incl. C99 header compile test)
```

## Companion Repositories

- **[`asjames18/minpeak`](https://github.com/asjames18/minpeak)** — standalone minimum-peak-memory DAG scheduler
- **[`asjames18/remat-zero`](https://github.com/asjames18/remat-zero)** — standalone activation-checkpointing solver
- **[`asjames18/fast-minimalloc`](https://github.com/asjames18/fast-minimalloc)** — standalone static memory allocator (drop-in for `google/minimalloc`)
- **[`asjames18/fast-autoshard`](https://github.com/asjames18/fast-autoshard)** — memory-constrained ML graph auto-sharding solver
- **[`asjames18/egraph-lns`](https://github.com/asjames18/egraph-lns)** — zero-unsafe Rust e-graph DAG extractor

## Contributing

Contributions — new model importers (TorchFX, TFLite, StableHLO), UI improvements, and real-world ONNX benchmarks — are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE).
