"""Tests of mask_to_na."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from listandstruct import mask_to_na


def values(s: pd.Series) -> list:
    """Values of a Series, with None for NA so that lists can be compared."""
    return [None if pd.isna(x) else x for x in s]


def test_mask_to_na_keeps_existing_nulls():
    s = pd.Series(
        pa.array([[1], None, [2, 3], [4]]),
        dtype=pd.ArrowDtype(pa.list_(pa.int64())),
        index=[10, 11, 12, 13],
    )
    res = mask_to_na(s, pa.array([False, False, True, False]))

    assert res.index.equals(s.index)
    assert pa.array(res.array).to_pylist() == [[1], None, None, [4]]


def test_mask_to_na_masks():
    s = pd.Series(
        pa.array([[1], [2], [3]]),
        dtype=pd.ArrowDtype(pa.list_(pa.int64())),
        index=[10, 11, 12],
    )
    # numpy array, list, pandas Series, Na meaning False
    for mask in [
        np.array([True, False, False]),
        [True, False, None],
        pd.Series([True, False, None], dtype="boolean[pyarrow]"),
        pa.chunked_array([[True], [False, None]]),
    ]:
        res = mask_to_na(s, mask)
        assert res.index.equals(s.index)
        assert pa.array(res.array).to_pylist() == [None, [2], [3]]


def test_mask_to_na_not_lists():
    s = pd.Series([1.5, None, 3.5], dtype="double[pyarrow]", index=[10, 11, 12])
    res = mask_to_na(s, np.array([False, False, True]))
    assert res.dtype == s.dtype
    assert res.index.equals(s.index)
    assert values(res) == [1.5, None, None]

    # numpy backed Series
    s = pd.Series([1.5, 2.5, 3.5], index=[10, 11, 12])
    res = mask_to_na(s, pa.array([True, None, False]))
    assert values(res) == [None, 2.5, 3.5]


def test_mask_to_na_arrays():
    # pyarrow arrays and chunked arrays give a Series with a default index
    array = pa.chunked_array([[[1], [2]], [[3]]])
    res = mask_to_na(array, [False, True, False])
    assert pa.array(res.array).to_pylist() == [[1], None, [3]]
    assert res.index.tolist() == [0, 1, 2]

    res = mask_to_na(pa.array(["a", "b"]), [True, False])
    assert values(res) == [None, "b"]


def test_mask_to_na_rejects_other_types():
    with pytest.raises(TypeError):
        mask_to_na([1, 2], [True, False])
