"""Empty Series (no row) and Series of empty lists."""

import pandas as pd
import pyarrow as pa
import pytest

import listandstruct  # noqa: F401  (registers the listarray accessor)
from listandstruct import hash_list_array, list_array

LIST = pd.ArrowDtype(pa.list_(pa.int64()))
BOOL = pd.ArrowDtype(pa.list_(pa.bool_()))
INT = "int64[pyarrow]"


def calls(s, b, i):
    """Accessor calls on list Series s, boolean list Series b and int Series i,
    all with the same number of rows."""
    return {
        "flatten": lambda: s.listarray.flatten(),
        "inner_indices": lambda: s.listarray.inner_indices(),
        "inner_indices_list": lambda: s.listarray.inner_indices(as_list=True),
        "equal_offsets": lambda: s.listarray.equal_offsets(s),
        "equal": lambda: s.listarray.equal(s),
        "isna": lambda: s.listarray.isna(),
        "notna": lambda: s.listarray.notna(),
        "aggregate": lambda: s.listarray.aggregate("min"),
        "hash": lambda: s.listarray.hash(),
        "add": lambda: s.listarray.add(1),
        "add_list": lambda: s.listarray.add(s),
        "add_series": lambda: s.listarray.add(i),
        "or_": lambda: b.listarray.or_(b),
        "contains": lambda: s.listarray.contains(1),
        "contains_series": lambda: s.listarray.contains(i),
        "intersects": lambda: s.listarray.intersects(s),
        "get": lambda: s.listarray.get(0),
        "get_last": lambda: s.listarray.get(-1),
        "get_series": lambda: s.listarray.get(i),
        "is_between": lambda: s.listarray.is_between(0, 10),
        "slice": lambda: s.listarray.slice(i, i),
        "match": lambda: s.listarray.match(s),
        "filter": lambda: s.listarray.filter(b),
        "replace": lambda: s.listarray.replace(1, 2),
        "search_sorted": lambda: s.listarray.search_sorted(i),
    }


NAMES = list(calls(None, None, None))


@pytest.mark.parametrize("name", NAMES)
def test_empty_series(name):
    s = pd.Series([], dtype=LIST)
    result = calls(s, pd.Series([], dtype=BOOL), pd.Series([], dtype=INT))[name]()
    assert len(result) == 0


@pytest.mark.parametrize("name", NAMES)
def test_empty_lists(name):
    s = pd.Series([[], []], dtype=LIST)
    b = pd.Series([[], []], dtype=BOOL)
    i = pd.Series([0, 0], dtype=INT)
    calls(s, b, i)[name]()  # must not raise


def test_constructors_on_empty_input():
    values = pd.Series([], dtype=INT)
    assert len(list_array(values, ids=values, ignore_index=True)) == 0
    assert len(hash_list_array(pd.Series([], dtype=LIST))) == 0


def test_get_with_only_empty_lists_is_null():
    s = pd.Series([[], []], dtype=LIST)
    assert s.listarray.get(0).isna().all()
    assert s.listarray.get(-1).isna().all()


def test_contains_with_some_empty_lists():
    s = pd.Series([[1, 2], [], [3]], index=[10, 11, 12], dtype=LIST)
    assert s.listarray.contains(3).tolist() == [False, False, True]
    other = pd.Series([2, 1, 3], index=s.index, dtype=INT)
    assert s.listarray.contains(other).tolist() == [True, False, True]


def test_inner_indices_flat():
    s = pd.Series([[1, 2], [], [3]], index=[10, 11, 12], dtype=LIST)
    result = s.listarray.inner_indices()
    assert result.tolist() == [0, 1, 0]
    assert result.index.tolist() == [10, 10, 12]


def test_insert_into_empty_lists():
    s = pd.Series([[], []], dtype=LIST)
    assert s.listarray.insert(pa.array([5, 6]), 0).tolist() == [[5], [6]]
