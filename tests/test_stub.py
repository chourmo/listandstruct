"""Tests for the listandstruct package."""

import pandas as pd
import pyarrow as pa
import pytest

from listandstruct import hash_list_array, list_array, struct_array


def test_struct_array_creation():
    """Test basic struct array creation from DataFrame."""
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    result = struct_array(df)

    assert isinstance(result, pd.Series)
    assert len(result) == 3
    assert isinstance(result.dtype, pd.ArrowDtype)
    assert isinstance(result.dtype.pyarrow_dtype, pa.StructType)


@pytest.mark.parametrize("nested_columns", [False, True])
def test_struct_array_preserves_index(nested_columns):
    """Test that struct_array preserves DataFrame index."""
    index = pd.Index(["i", "j", "i"], name="row")
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}, index=index)
    if nested_columns:
        df.columns = pd.MultiIndex.from_tuples([("group", "a"), ("group", "b")])
    result = struct_array(df)

    pd.testing.assert_index_equal(result.index, index)


def test_struct_array_expand():
    """Test expanding struct array back to DataFrame."""
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    structs = struct_array(df)
    expanded = structs.structarray.expand()

    assert isinstance(expanded, pd.DataFrame)
    assert list(expanded.columns) == ["a", "b"]
    pd.testing.assert_frame_equal(expanded, df, check_dtype=False)


def test_list_array_with_ids():
    """Test list array creation with ids."""
    values = pd.Series([1, 2, 3, 4, 5, 6])
    ids = pd.Series(["A", "A", "A", "B", "B", "B"])

    result = list_array(values, ids=ids)

    assert isinstance(result, pd.Series)
    assert len(result) == 2
    assert isinstance(result.dtype, pd.ArrowDtype)
    assert isinstance(result.dtype.pyarrow_dtype, pa.ListType)


def test_list_array_values_error():
    """Test that list_array raises error when both ids and offsets are None."""
    values = pd.Series([1, 2, 3])

    with pytest.raises(ValueError, match="ids or offsets must not be None"):
        list_array(values)


def test_list_array_flatten():
    """Test flattening list array."""
    values = pd.Series([1, 2, 3, 4])
    ids = pd.Series(["A", "A", "B", "B"])
    lists = list_array(values, ids=ids)

    flat = lists.listarray.flatten()

    assert isinstance(flat, pd.Series)
    assert len(flat) == 4
    assert list(flat.values) == [1, 2, 3, 4]


def test_list_array_aggregate_sum():
    """Test aggregate sum operation."""
    values = pd.Series([1, 2, 3, 4])
    ids = pd.Series(["A", "A", "B", "B"])
    lists = list_array(values, ids=ids)

    sums = lists.listarray.aggregate("sum")

    assert isinstance(sums, pd.Series)
    assert len(sums) == 2
    assert sums.iloc[0] == 3  # 1 + 2
    assert sums.iloc[1] == 7  # 3 + 4


def test_list_array_get_position():
    """Test getting elements at specific position."""
    values = pd.Series([10, 20, 30, 40, 50])
    ids = pd.Series(["A", "A", "A", "B", "B"])
    lists = list_array(values, ids=ids)

    first = lists.listarray.get(0)
    last = lists.listarray.get(-1)

    assert first.iloc[0] == 10
    assert first.iloc[1] == 40
    assert last.iloc[0] == 30
    assert last.iloc[1] == 50


def test_list_array_add_scalar():
    """Test adding scalar to list array."""
    values = pd.Series([1, 2, 3, 4])
    ids = pd.Series(["A", "A", "B", "B"])
    lists = list_array(values, ids=ids)

    result = lists.listarray.add(10)

    flat = result.listarray.flatten()
    assert list(flat.values) == [11, 12, 13, 14]


def test_list_array_filter():
    """Test filtering list array with boolean mask."""
    values = pd.Series([1, 2, 3, 4, 5, 6])
    ids = pd.Series(["A", "A", "A", "B", "B", "B"])
    lists = list_array(values, ids=ids)

    # Create mask: keep values >= 3
    mask = lists.listarray.is_between(start=3)

    filtered = lists.listarray.filter(mask)

    assert len(filtered) == 2
    flat = filtered.listarray.flatten()
    assert list(flat.values) == [3, 4, 5, 6]


def test_list_array_replace():
    """Test replacing values in list array."""
    values = pd.Series([1, 2, 3, 2, 1])
    ids = pd.Series(["A", "A", "B", "B", "B"])
    lists = list_array(values, ids=ids)

    result = lists.listarray.replace(2, 99)

    flat = result.listarray.flatten()
    assert list(flat.values) == [1, 99, 3, 99, 1]


def test_list_array_value_lengths():
    """Test getting value lengths of each sub-array."""
    values = pd.Series([1, 2, 3, 4, 5])
    ids = pd.Series(["A", "A", "A", "B", "B"])
    lists = list_array(values, ids=ids)

    lengths = lists.listarray.value_lengths

    assert len(lengths) == 2
    assert [
        value.as_py() if isinstance(value, pa.Scalar) else value for value in lengths
    ] == [3, 2]


def test_empty_dataframe_struct():
    """Test struct_array with empty DataFrame."""
    df = pd.DataFrame({"a": [], "b": []})
    result = struct_array(df)

    assert len(result) == 0
    assert isinstance(result, pd.Series)


def test_hash_list_array_order_sensitive():
    """Test that reordered lists produce different hashes, duplicates match."""
    arr = pa.array(
        [[1, 2, 3], [3, 2, 1], [1, 2, 3], [1, 2]],
        type=pa.list_(pa.int64()),
    )
    result = hash_list_array(arr)

    assert isinstance(result, pa.Array)
    assert result[0].as_py() == result[2].as_py()
    assert result[0].as_py() != result[1].as_py()
    assert result[0].as_py() != result[3].as_py()


def test_hash_list_array_null_and_empty():
    """Test null lists and empty lists are handled distinctly."""
    arr = pa.array([None, [], [0]], type=pa.list_(pa.int64()))
    result = hash_list_array(arr)

    assert result[0].as_py() is None
    assert result[1].as_py() != result[2].as_py()


def test_hash_list_array_int32():
    """Test hashing works natively for int32 lists."""
    arr = pa.array([[1, 2, 3], [3, 2, 1], [1, 2, 3]], type=pa.list_(pa.int32()))
    result = hash_list_array(arr)

    assert result[0].as_py() == result[2].as_py()
    assert result[0].as_py() != result[1].as_py()


def test_hash_list_array_series():
    """Test hash_list_array on a pandas Series preserves index and dtype."""
    s = pd.Series(
        [[10, 20], [20, 10], [10, 20]],
        dtype=pd.ArrowDtype(pa.list_(pa.int64())),
        index=["a", "b", "c"],
    )
    result = hash_list_array(s)

    assert isinstance(result, pd.Series)
    assert list(result.index) == ["a", "b", "c"]
    assert result.dtype == "uint64[pyarrow]"
    assert result.iloc[0] == result.iloc[2]
    assert result.iloc[0] != result.iloc[1]


def test_hash_list_array_accessor():
    """Test the .listarray.hash() accessor matches the top-level function."""
    s = pd.Series(
        [[1, 2], [2, 1], [1, 2]],
        dtype=pd.ArrowDtype(pa.list_(pa.int64())),
    )
    accessor_result = s.listarray.hash()
    function_result = hash_list_array(s)

    pd.testing.assert_series_equal(accessor_result, function_result)


def test_hash_list_array_fixed_size_and_large_list():
    """Test FixedSizeListArray and LargeListArray produce the same hashes as ListArray."""
    base = pa.array([[1, 2], [2, 1], [1, 2]], type=pa.list_(pa.int64()))
    fixed = pa.array([[1, 2], [2, 1], [1, 2]], type=pa.list_(pa.int64(), 2))
    large = pa.array([[1, 2], [2, 1], [1, 2]], type=pa.large_list(pa.int64()))

    base_result = hash_list_array(base).to_pylist()
    assert hash_list_array(fixed).to_pylist() == base_result
    assert hash_list_array(large).to_pylist() == base_result
