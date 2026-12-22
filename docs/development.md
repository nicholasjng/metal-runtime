# Installation and development

## Installation

With a `[tool.uv.sources]` entry in your `pyproject.toml`:

```toml
[tool.uv.sources]
metal-runtime = { git = "https://github.com/nicholasjng/metal-runtime" }
```

```console
$ uv add metal-runtime
```

Requires macOS with a Metal-capable GPU and Python 3.11+. Source builds
use CMake, nanobind and a C++20 compiler. C clients need only the installed
header and shared library.

Apple Silicon is the tested target. Older GPUs without non-uniform
threadgroup support fall back to a dispatch path requiring `grid` to divide
evenly by `threadgroup`.

## Development

Install the development tools and test dependencies once, then run the checks
in that environment. Repeat the sync after dependency or interpreter changes.

```console
$ uv sync --locked --group test
$ uv run --no-sync pytest
$ uvx prek run --all-files
```

For benchmarks, include `--group bench` in the sync command and run
`uv run --no-sync mew run`.

`benchmarks/bench_overhead.py` measures the runtime's own overhead,
separated from GPU execution via `gpu_time`.

## Type stubs and editor setup

The `core-stub` hook builds the extension in `build/clangd` and refreshes
`src/metal_runtime/_core.pyi`. Review and stage any changes. To regenerate
manually, run `scripts/update-stub.sh`. To verify without updating, run
`cmake --build build/clangd --target check_metal_runtime_core_stub`.

Run `uv run --no-sync python scripts/configure-clangd.py` to refresh
`compile_commands.json` after moving the checkout or changing interpreters.
Wheel builds ship the checked-in stub and leave the source tree alone.
