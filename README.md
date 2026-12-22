# Metal Dispatch

Compile Metal shaders at runtime and run compute kernels from Python, Rust, or C on macOS.
The runtime uses [metal-cpp](https://developer.apple.com/metal/cpp/) and shared GPU buffers,
so Python can read results as NumPy views without copying.

## Installation

You'll need a Metal-capable Mac and a C++20 compiler. 
To install the Python bindings with Python 3.11 or newer, run this from the repository root.

```sh
uv pip install .
```

See the [Rust setup](docs/rust.md), [C API](docs/native.md), or
[development guide](docs/development.md) for other build options.

## Examples

Save this kernel as `add_one.metal`. Each GPU thread increments one element.

```metal
#include <metal_stdlib>
using namespace metal;

kernel void add_one(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    x[i] += 1.0f;
}
```

### Python

```python
from pathlib import Path

import numpy as np
import metal_runtime as mr

kernel = mr.Kernel(Path("add_one.metal").read_text(), "add_one")
x = mr.Buffer(np.arange(4, dtype=np.float32))
mr.run(kernel, grid=4, buffers=[x])
print(np.asarray(x))  # [1. 2. 3. 4.]
```

### Rust

```rust
use metal_runtime::{Batch, Buffer, Kernel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let source = std::fs::read_to_string("add_one.metal")?;
    let kernel = Kernel::compile(&source, "add_one")?;
    let x = Buffer::from_slice(&[0.0_f32, 1.0, 2.0, 3.0])?;
    let mut batch = Batch::new(vec![x])?;
    // Safety: slot 0 holds four floats and each thread writes a distinct element.
    unsafe { batch.launch(&kernel, [4, 1, 1], &[0])? };
    let buffers = batch.submit()?.wait()?;
    println!("{:?}", buffers[0].as_slice()); // [1.0, 2.0, 3.0, 4.0]
    Ok(())
}
```

See the [Python API](docs/python.md) for batching and profiling, and
[threadgroup tuning](docs/tuning.md) for choosing a launch shape.

## License

[Apache License 2.0](LICENSE)
