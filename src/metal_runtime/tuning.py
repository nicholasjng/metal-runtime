"""Opt-in persistent tuning for replay-safe kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING

from metal_runtime._core import device_info, tune_shape

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import numpy as np

    from metal_runtime._core import Buffer, Kernel


def tune_cached(
    kernel: Kernel,
    grid: int | Sequence[int],
    buffers: Sequence[Buffer | tuple[Buffer, int]] = (),
    scalars: Sequence[np.ndarray | np.generic] = (),
    *,
    directory: str | Path,
    key: str,
) -> tuple[int, int, int]:
    """Tune on a miss, returning XYZ. Version key with source and specialization.

    A miss executes the kernel many times. A hit does not execute or validate
    arguments. Always dispatch the actual computation separately.
    """
    import hashlib
    import json
    import math
    import os
    import tempfile
    from pathlib import Path

    dims = (grid,) if isinstance(grid, int) else tuple(grid)
    if not key or not 1 <= len(dims) <= 3 or any(n <= 0 for n in dims):
        raise ValueError("expected a nonempty workload key and positive 1D to 3D grid")
    x, y, z = dims + (1,) * (3 - len(dims))
    info = device_info()
    limit = kernel.max_threads_per_threadgroup
    identity = (
        1,
        key,
        kernel.function_name,
        str(kernel.math_mode),
        dims,
        limit,
        kernel.thread_execution_width,
        info["name"],
        os.uname().release,
    )
    name = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    path = Path(directory) / (name + ".json")
    try:
        shape = json.loads(path.read_bytes())
        if (
            isinstance(shape, list)
            and len(shape) == 3
            and all(
                type(n) is int
                and 0 < n <= g
                and (info["supports_non_uniform_threadgroups"] or g % n == 0)
                for n, g in zip(shape, (x, y, z), strict=True)
            )
            and math.prod(shape) <= limit
        ):
            return shape[0], shape[1], shape[2]
    except (FileNotFoundError, UnicodeError, json.JSONDecodeError):
        pass
    shape = tune_shape(kernel, dims, buffers, scalars)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(json.dumps(shape).encode())
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return shape[0], shape[1], shape[2]
