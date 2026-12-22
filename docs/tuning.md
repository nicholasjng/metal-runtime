# Threadgroup tuning

## Choosing a 1D threadgroup

For a width-independent kernel that can safely run many times on the same
data, call `width = metal_runtime.tune_threadgroup(kernel, n, buffers, scalars)`
or `mr_tune_threadgroup` with automatic sizing. **This executes the kernel
repeatedly and can overwrite the supplied buffers.** Use representative
scratch inputs and outputs. Avoid accumulators, in-place updates and kernels
that assume a particular group layout. Tuning is synchronous.

Keep the result per kernel and workload shape and pass it to subsequent
launches or plan creation. The tuner compares the default with legal
SIMD-aligned widths from 64 through 512 using median batch GPU times. It
keeps the default unless another candidate saves over 5%. Automatic sizing
on ordinary launches is unchanged.

## Multidimensional tuning

`mr.tune_shape(kernel, grid, buffers, scalars)` and `mr_tune_shape` return
three dimensions for a 1D, 2D or 3D grid. They have the same replay and
shape-independence requirements as the 1D tuner. Python can persist the
decision across runs with an explicit workload key.

```python
shape = mr.tune_cached(kernel, (256, 256), [out], directory=cache_dir,
                       key="map-v2-float32")
mr.run(kernel, (256, 256), shape, [out])
```

Change the key when the source, compiler options, function constants or
workload characteristics change. The cache includes the grid, device name,
OS release, entry point, math mode and kernel limits. A cache hit skips
execution and argument validation. Always dispatch the actual computation.
Keep the shape in memory for hot loops.
