# Contributing to ArenaLab

Thanks for helping improve `ArenaLab`!

## Development Setup

Requirements: a C++20 compiler (`g++` or `clang++`) and Python 3.10+. No external Python or Node packages are required.

```bash
make
make test
make serve
```

## Guidelines

- **Keep it zero-dependency:** The core engine, binary `.onnx` parser, HTTP server, and frontend should run out of the box with only Python 3 stdlib + a C++20 compiler.
- **Verify exported plans:** Any change to scheduling, alignment, or packing must pass `make test` (which compiles and executes a C++20 zero-overlap/alignment harness on the generated `arena_plan.h`).
- **Keep solver sources in sync:** If you improve `solvers/minpeak.cpp`, `solvers/remat_zero.cpp`, or `solvers/fast_minimalloc.cpp`, please note whether the change also applies to the standalone companion repos.

## Opening a Pull Request

1. Fork the repo and create a feature branch.
2. Add or update tests in `tests/test_arenalab.py` / `tests/test_arenalab_v03.py`.
3. Confirm `make && make test` passes cleanly.
4. Open a pull request describing your change and before/after results.
