"""Pandas Series backed by a multi-chunk Arrow array, as produced by
pyarrow.csv.read_csv(...).to_pandas(types_mapper=pd.ArrowDtype) on large files."""

import pandas as pd
import pyarrow as pa
import pytest

import listandstruct  # noqa: F401  (registers the listarray accessor)
from listandstruct import hash_list_array, list_array


def chunked(*chunks, type=None):
    return pd.Series(pd.arrays.ArrowExtensionArray(pa.chunked_array(chunks, type=type)))


@pytest.fixture
def values():
    return chunked([1, 2, 3], [4, 5], type=pa.int64())


@pytest.fixture
def ids():
    return chunked(["a", "a", "b"], ["b", "c"])


def test_series_is_really_chunked(values):
    assert isinstance(values.array._pa_array, pa.ChunkedArray)
    assert values.array._pa_array.num_chunks == 2


def test_list_array_with_chunked_ids(values, ids):
    result = list_array(values, ids=ids)
    assert result.tolist() == [[1, 2], [3, 4], [5]]


def test_list_array_with_chunked_ids_frame(values, ids):
    result = list_array(values, ids=pd.DataFrame({"x": ids, "y": ids}))
    assert result.tolist() == [[1, 2], [3, 4], [5]]


def test_list_array_with_offsets(values, ids):
    lists = list_array(values, ids=ids)
    result = list_array(chunked([10, 20, 30], [40, 50]), offsets=lists)
    assert result.tolist() == [[10, 20], [30, 40], [50]]


def test_hash_list_array_chunked(values, ids):
    lists = list_array(values, ids=ids)
    chunked_lists = pd.Series(
        pd.arrays.ArrowExtensionArray(
            pa.chunked_array(
                [
                    lists.array._pa_array.combine_chunks()[:2],
                    lists.array._pa_array.combine_chunks()[2:],
                ]
            )
        )
    )
    assert hash_list_array(chunked_lists).tolist() == hash_list_array(lists).tolist()


def chunked_lists():
    return chunked([[1, 2], [3, 4]], [[5]], type=pa.list_(pa.int64()))


@pytest.mark.parametrize(
    "method, args, expected",
    [
        ("aggregate", ("max",), [2, 4, 5]),
        ("get", (0,), [1, 3, 5]),
        ("add", (1,), [[2, 3], [4, 5], [6]]),
        ("subtract", (chunked([1, 1], [1]),), [[0, 1], [2, 3], [4]]),
        ("slice", (chunked([0, 0], [0]), chunked([0, 1], [0])), [[1], [3, 4], [5]]),
        ("is_between", (2, 4, "both"), [[False, True], [True, True], [False]]),
        ("search_sorted", (chunked([2, 3], [5]), True), None),
        ("insert", (chunked([0, 0], [0]), 0), [[0, 1, 2], [0, 3, 4], [0, 5]]),
    ],
)
def test_accessor_on_chunked_lists(method, args, expected):
    result = getattr(chunked_lists().listarray, method)(*args)
    if expected is not None:
        assert result.tolist() == expected


def test_intersects_lists_of_different_lengths():
    # only the first and last values are compared, lengths may differ
    left = list_array(pd.Series([1, 5, 10, 20]), ids=pd.Series([0, 0, 1, 1]))
    right = list_array(pd.Series([2, 3, 4, 30]), ids=pd.Series([0, 0, 0, 1]))
    assert left.listarray.intersects(right).tolist() == [True, True]


def test_aggregate_with_empty_lists():
    lists = pd.Series(pd.arrays.ArrowExtensionArray(pa.array([[1, 2], [], [3, 4, 5]])))
    result = lists.listarray.aggregate("max")
    assert result.isna().tolist() == [False, True, False]
    assert result.iloc[0] == 2 and result.iloc[2] == 5


def test_isna_notna_with_filter():
    lists = pd.Series(
        pd.arrays.ArrowExtensionArray(pa.array([[1, None], [None, 3, 4]]))
    )
    assert lists.listarray.isna().tolist() == [[False, True], [True, False, False]]
    kept = lists.listarray.filter(lists.listarray.notna())
    assert kept.tolist() == [[1], [3, 4]]
