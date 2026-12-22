import numpy as np
import pytest

import metal_runtime as mr


def test_asarray_shares_writable_storage():
    buffer = mr.Buffer(np.arange(6, dtype=np.float32).reshape(2, 3))
    view = np.asarray(buffer)
    alias = np.asarray(buffer, dtype=np.float32, copy=False)
    assert np.shares_memory(view, buffer.to_numpy())
    view[0, 1] = 9
    alias[1, 0] = 8
    np.testing.assert_array_equal(
        buffer.to_numpy(), np.array([[0, 9, 2], [8, 4, 5]], dtype=np.float32), strict=True
    )


def test_asarray_snapshot():
    values = np.arange(4, dtype=np.float32)
    buffer = mr.Buffer(values)
    snapshot = np.asarray(buffer, copy=True)
    buffer.to_numpy().fill(0)
    np.testing.assert_array_equal(snapshot, values, strict=True)


def test_asarray_converts_values():
    values = np.array([1.5, -2.5], dtype=np.float32)
    buffer = mr.Buffer(values)
    np.testing.assert_array_equal(
        np.asarray(buffer, dtype=np.int32), values.astype(np.int32), strict=True
    )
    with pytest.raises(ValueError, match="copy"):
        np.asarray(buffer, dtype=np.int32, copy=False)


def test_asarray_keeps_subview_alive():
    values = np.arange(8, dtype=np.float32)
    view = np.asarray(mr.Buffer(values).view((3,), offset=8))
    np.testing.assert_array_equal(view, values[2:5], strict=True)


def test_asarray_bfloat16_requires_explicit_reinterpretation():
    with pytest.raises(TypeError, match="bfloat16"):
        np.asarray(mr.Buffer.zeros([4], "bfloat16"))
