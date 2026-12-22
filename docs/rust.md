# Rust workspace

Set `METAL_RUNTIME_DIR` to the absolute directory containing
`libmetal_runtime.dylib` and `include/c_api.h`. Set the executable's rpath
or export `DYLD_LIBRARY_PATH="$METAL_RUNTIME_DIR"` for local tests.
Run `cargo test --manifest-path rust/Cargo.toml` with libclang available.

The `metal-runtime-sys` crate generates raw bindings from that installed
header. The `metal-runtime` crate owns homogeneous typed buffers, kernels
and batches. Launch is unsafe because the caller must verify MSL indexing,
argument layout and race freedom. Submitting moves the buffers into a
submission. Use `.wait()?` or `.await?` to regain host access. The raw
crate exposes heterogeneous bindings, scalar parameters and prepared plans.
