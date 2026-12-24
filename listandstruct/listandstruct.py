"""listandstruct package."""

import hashlib
from collections.abc import Callable
from functools import cached_property

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc


def _to_array(obj) -> pa.Array:
    """Return obj as a single-chunk pyarrow Array.

    A pandas Series backed by pd.ArrowDtype can hold a multi-chunk
    ChunkedArray (e.g. after pyarrow.csv.read_csv on a large file);
    pa.array() then returns a ChunkedArray, which most pyarrow functions
    used here (concat_arrays, ListArray.from_arrays, .offsets,
    .value_lengths...) do not accept.
    """
    if isinstance(obj, (pa.Array, pa.ChunkedArray)):
        arr = obj
    else:
        arr = pa.array(obj, from_pandas=True)
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    return arr


def _array_from_series(df: pd.Series) -> pa.Array:
    """Return a pyarrow array from a pandas Series."""
    if not isinstance(df, (pd.Series, pa.Array, pa.ChunkedArray)):
        raise TypeError(f"{df} must be a Series or an Array")
    return _to_array(df)


def _multicolumn_subset(columns, level, column_to_keep):
    """Return a MultiIndex with only the columns to keep."""
    return columns[columns.get_level_values(level) == column_to_keep][0]


def is_struct(df: pd.Series) -> bool:
    """Test if df is a Series of StructArrays."""
    if isinstance(df, pd.Series) and isinstance(df.dtype, pd.ArrowDtype):
        return isinstance(df.dtype.pyarrow_dtype, pa.StructType)
    else:
        return False


def _flat_structarray(
    df: pd.DataFrame,
    columns: list[str] | pd.MultiIndex | None = None,
    level: int = 0,
):
    """Return a structured array from a dataframe, with optional columns and level"""
    if columns is None:
        columns = df.columns
    names = list(columns.unique(level=level))
    if isinstance(columns, pd.MultiIndex):
        arrays = [
            _array_from_series(df[_multicolumn_subset(columns, level, col)])
            for col in names
        ]
    else:
        arrays = [_array_from_series(df[col]) for col in names]
    mask = pa.array(df[columns].isna().all(axis=1))
    return pa.StructArray.from_arrays(arrays, names=names, mask=mask)


def struct_array(df: pd.DataFrame, columns=None, level: int = 0):
    """Recursively construct a struct array from a dataframe with MultiIndex columns. Each level of the MultiIndex becomes a nested struct in the resulting Arrow StructArray.

    Args:
        df (pd.DataFrame): The input DataFrame with MultiIndex columns.
        columns (pd.MultiIndex, optional): The MultiIndex columns to process. If None, the function uses df.columns.
        level (int, optional): The current level of the MultiIndex being processed. Defaults to 0.
    Returns:
        pd.Series: A Series containing the nested StructArray, with dtype set to ArrowDtype.
    """
    if columns is None:
        columns = df.columns

    # Simple index
    if not isinstance(df.columns, pd.MultiIndex):
        array = _flat_structarray(df)
        return pd.Series(array, index=df.index, dtype=pd.ArrowDtype(array.type))

    # Last level: create struct with actual columns
    if level == columns.nlevels - 1:
        return _flat_structarray(df, columns, level=level)

    else:
        arrays = []
        mask = pa.array(df[columns].isna().all(axis=1))
        names = list(columns.unique(level=level))
        for col in names:
            subset = columns[columns.get_level_values(level) == col]
            arrays.append(struct_array(df, subset, level + 1))
        array = pa.StructArray.from_arrays(arrays, names=names, mask=mask)
        if level > 0:
            return array
        return pd.Series(array, index=df.index, dtype=pd.ArrowDtype(array.type))


@pd.api.extensions.register_series_accessor("structarray")
class ArrowStructArray:
    """ExtensionArray for Arrow StructArray."""

    def __init__(self, pandas_obj):
        self._validate(pandas_obj)
        self._obj = pandas_obj

    @staticmethod
    def _validate(obj):
        """Validate obj is a series with pyarrow.list_ data."""
        if not isinstance(obj, pd.Series):
            raise TypeError("Data must be a pd.Series")
        if not isinstance(obj.dtype.pyarrow_dtype, pa.StructType):
            raise TypeError("Data arrow type must be StructArray")

    def expand(self) -> pd.DataFrame:
        """Convert a Series of StructArray to a DataFrame."""
        index = self._obj.index
        struct_table = pa.Table.from_struct_array(_to_array(self._obj))
        struct_df = struct_table.to_pandas(types_mapper=pd.ArrowDtype)
        struct_df.index = index
        return struct_df


# -----------------------------------------------------------------
# ListArray creation and pandas Extension


def is_list(df: pd.Series) -> bool:
    """Test if df is a Series of ListArrays."""
    if isinstance(df, pd.Series) and isinstance(df.dtype, pd.ArrowDtype):
        return isinstance(df.dtype.pyarrow_dtype, pa.ListType)
    else:
        return False


def list_array(
    df: pd.Series | pa.Array,
    ids: pd.Series | pa.Array | None = None,
    offsets: pd.Series | pa.Array | None = None,
    ignore_index: bool = True,
) -> pd.Series:
    """Create a ListArray Series.

    Arguments:
        df : a pandas Series to group in a ListArray
        ids : optional sorted Series, aligned to df, of unique values to group df
        offsets : optional offsets of Series of ListArray, as defined by pyarrow,
            used if ids is also set
        ignore_index : if True, use unique ids as index or unique offsets index

    Return:
        a ListArray Series with same type as df
    """
    if ids is None and offsets is None:
        raise ValueError("ids or offsets must not be None")

    array = _array_from_series(df)
    dtype = pd.ArrowDtype(pa.list_(array.type))

    if offsets is None and ids is not None:
        offs = _offsets(ids)
    elif offsets is not None and _is_list_series(offsets):
        offs = _to_array(offsets).offsets
    elif offsets is not None and isinstance(offsets, pa.Array):
        offs = offsets
    else:
        raise TypeError(f"{offsets} must be an array or a Series ")

    array = pa.ListArray.from_arrays(values=array, offsets=offs)

    if not ignore_index:
        if offsets is not None:
            index = offs.index.drop_duplicates(keep="first")
        elif ids is not None:
            index = ids.drop_duplicates(keep="first")
        else:
            raise ValueError("Neither ids nor offsets can be None")
        return pd.Series(data=array, dtype=dtype, index=index.values)

    return pd.Series(data=array, dtype=dtype)


def mask_to_na(df, mask) -> pd.Series:
    """Replace values by Na where mask is True, Na in mask meaning False.

    For a pyarrow list array, only the validity bitmap is rebuilt: the values are
    not copied, which is much faster than a replacement; the nulls already in the
    array are kept.

    Arguments:
        df : a pandas Series, or a pyarrow Array or ChunkedArray
        mask : boolean pandas Series, pyarrow Array or ChunkedArray, numpy array or
            list, of the length of df

    Return:
        a pandas Series, with the index of df if df is a Series, pyarrow backed if
        df is
    """
    if isinstance(df, pd.Series) and not isinstance(df.dtype, pd.ArrowDtype):
        res = df.copy()
        res.loc[pd.Series(mask, index=df.index).fillna(False).astype(bool)] = pd.NA
        return res
    if not isinstance(df, pd.Series | pa.Array | pa.ChunkedArray):
        raise TypeError("df must be a pandas Series or a pyarrow Array")

    array = _to_array(df)
    mask_array = _to_array(mask)
    if not pa.types.is_boolean(mask_array.type):
        mask_array = mask_array.cast(pa.bool_())
    mask_array = pc.fill_null(mask_array, False)

    if isinstance(array, pa.ListArray | pa.LargeListArray):
        mask_array = pc.or_(mask_array, array.is_null())
        res = type(array).from_arrays(array.offsets, array.values, mask=mask_array)
    else:
        res = pc.if_else(mask_array, pa.scalar(None, type=array.type), array)

    res = res.to_pandas(types_mapper=pd.ArrowDtype)
    if isinstance(df, pd.Series):
        res.index = df.index
    return res


def hash_list_array(
    df: pd.Series | pa.Array | pa.ChunkedArray,
    dtype: str | pa.DataType = "uint64[pyarrow]",
    seed: int = 0,
) -> pd.Series | pa.Array:
    """Hash a ListArray of int32 or int64 values so that each list has a unique value, taking integer order into account.

    int32/uint32 and int64/uint64 values are hashed directly from their native
    byte width; other integer widths are cast to int64 first. Lists that only
    differ by the order of their values produce different hashes.

    Arguments:
        df : a pandas Series of ListArrays, or a pyarrow ListArray, LargeListArray,
            FixedSizeListArray or ChunkedArray of int32/int64 values
        dtype : target dtype for the returned hashes, used if df is a Series
        seed : optional integer seed for the hash function

    Return:
        a Series of hashes with same index as df if df is a Series,
        else a pyarrow UInt64Array
    """
    key = seed.to_bytes(8, "little") if seed else b""

    is_series = isinstance(df, pd.Series)
    index = df.index if is_series else None

    if is_series:
        if isinstance(df.dtype, pd.ArrowDtype) or hasattr(df.array, "_pa_array"):
            pa_arr = df.array._pa_array
        else:
            pa_arr = pa.array(df)
    elif isinstance(df, (pa.Array, pa.ChunkedArray)):
        pa_arr = df
    else:
        pa_arr = pa.array(df)

    if isinstance(pa_arr, pa.ChunkedArray):
        pa_arr = pa_arr.combine_chunks()

    if not (
        pa.types.is_list(pa_arr.type)
        or pa.types.is_large_list(pa_arr.type)
        or pa.types.is_fixed_size_list(pa_arr.type)
    ):
        raise TypeError(f"Expected a ListArray, got {pa_arr.type}")

    n = len(pa_arr)
    if n == 0:
        res_arr = pa.array([], type=pa.uint64())
        if is_series:
            series_dtype = (
                pd.ArrowDtype(dtype) if isinstance(dtype, pa.DataType) else dtype
            )
            return pd.Series(
                pd.arrays.ArrowExtensionArray(res_arr), index=index
            ).astype(series_dtype)
        if isinstance(dtype, pa.DataType):
            return res_arr.cast(dtype)
        if isinstance(dtype, str) and "[pyarrow]" in dtype:
            cleaned = dtype.replace("[pyarrow]", "")
            if hasattr(pa, cleaned):
                return res_arr.cast(getattr(pa, cleaned)())
        return res_arr

    null_mask = (
        pa_arr.is_null().to_numpy(zero_copy_only=False)
        if pa_arr.null_count > 0
        else None
    )

    if isinstance(pa_arr, (pa.ListArray, pa.LargeListArray)):
        offsets = pa_arr.offsets.to_numpy(zero_copy_only=False)
        values = pa_arr.values
    elif isinstance(pa_arr, pa.FixedSizeListArray):
        list_size = pa_arr.type.list_size
        start_idx = pa_arr.offset * list_size
        offsets = np.arange(
            start_idx, start_idx + (n + 1) * list_size, list_size, dtype=np.int64
        )
        values = pa_arr.values

    # int32/uint32 and int64/uint64 are hashed directly from their native byte
    # width; other integer widths (e.g. int8, int16) are cast to int64 first.
    native_types = (
        pa.types.is_int32(values.type),
        pa.types.is_uint32(values.type),
        pa.types.is_int64(values.type),
        pa.types.is_uint64(values.type),
    )
    if not any(native_types):
        values = values.cast(pa.int64())
    itemsize = values.type.bit_width // 8

    if values.null_count == 0:
        v_np = values.to_numpy(zero_copy_only=False)
        raw_bytes = memoryview(v_np).cast("B")
        hashes = np.empty(n, dtype=np.uint64)
        for i in range(n):
            if null_mask is not None and null_mask[i]:
                continue
            s = int(offsets[i]) * itemsize
            e = int(offsets[i + 1]) * itemsize
            h = hashlib.blake2b(raw_bytes[s:e], digest_size=8, key=key).digest()
            hashes[i] = int.from_bytes(h, "little")
    else:
        hashes = np.empty(n, dtype=np.uint64)
        for i in range(n):
            if null_mask is not None and null_mask[i]:
                continue
            sub = pa_arr[i].as_py()
            sub_bytes = b"".join(
                b"\x01" + int(x).to_bytes(8, "little", signed=True)
                if x is not None
                else b"\x00" * 9
                for x in sub
            )
            h = hashlib.blake2b(sub_bytes, digest_size=8, key=key).digest()
            hashes[i] = int.from_bytes(h, "little")

    if null_mask is not None and pa_arr.null_count > 0:
        res_arr = pa.array(hashes, mask=null_mask, type=pa.uint64())
    else:
        res_arr = pa.array(hashes, type=pa.uint64())

    if is_series:
        series_dtype = (
            pd.ArrowDtype(dtype) if isinstance(dtype, pa.DataType) else dtype
        )
        return pd.Series(pd.arrays.ArrowExtensionArray(res_arr), index=index).astype(
            series_dtype
        )

    if isinstance(dtype, pa.DataType):
        return res_arr.cast(dtype)
    elif isinstance(dtype, str) and "[pyarrow]" in dtype:
        cleaned = dtype.replace("[pyarrow]", "")
        if hasattr(pa, cleaned):
            return res_arr.cast(getattr(pa, cleaned)())

    return res_arr


##----------------------------------------------------------------------------------------
## reusable functions


def _offsets(df: pd.Series | pd.DataFrame) -> pa.Array:
    """Return a pyarrow array for offsets where values in df change."""
    n = len(df)

    # OLD: pandas-based approach — shift + comparison + index extraction
    # df2 = df.reset_index(drop=True)
    # mask = df2 != df2.shift(1)
    # if isinstance(df, pd.DataFrame):
    #     mask = mask.fillna(True)
    #     # flatten to one column mask using any() for better performance
    #     flat_mask = mask.any(axis=1)
    #     offsets = df2.loc[flat_mask]
    # else:
    #     offsets = df2.loc[mask]
    # offsets = pa.array(offsets.index.astype("int64[pyarrow]").values)
    # offsets = pa.concat_arrays([pa.array([0]), offsets, pa.array([len(df)])])
    # return pc.unique(offsets)

    # NEW: pure PyArrow — compare arr[i] with arr[i-1] directly, no pandas
    if isinstance(df, pd.DataFrame):
        columns = [_to_array(df[col]) for col in df.columns]
        changes = pc.fill_null(pc.not_equal(columns[0][1:], columns[0][:-1]), True)
        for col in columns[1:]:
            changes = pc.or_(
                changes, pc.fill_null(pc.not_equal(col[1:], col[:-1]), True)
            )
    else:
        arr = _to_array(df)
        changes = pc.fill_null(pc.not_equal(arr[1:], arr[:-1]), True)

    indices = pa.arange(1, n)
    change_indices = indices.filter(changes)
    offsets = pa.concat_arrays(
        [pa.array([0], type=pa.int64()), change_indices, pa.array([n], type=pa.int64())]
    )
    return pc.unique(offsets)


def _is_list_series(df: pd.Series) -> bool:
    """Test if df is a Series of ListArrays."""
    if isinstance(df, pd.Series) and isinstance(df.dtype, pd.ArrowDtype):
        return isinstance(df.dtype.pyarrow_dtype, pa.ListType)
    else:
        return False


def _fill_nulls(
    array: pa.Array, dummy: int | None = None
) -> tuple[pa.Array, int | None]:
    """Return an array with a dummy value instead of None, and the dummy value."""
    # CANNOT USE PYARROW FLATTEN AS IT DROPS NULLS

    if not bool(pc.any(pc.is_null(array))):
        return array, None

    if not isinstance(array, pa.ListArray):
        if dummy is None:
            dummy = int(pc.max(array)) + 1
        return pc.fill_null(array, dummy), dummy

    if dummy is None:
        dummy = int(pc.max(array.flatten())) + 1
    dummies = pa.array([[dummy]] * len(array), type=array.type)
    return pc.fill_null(array, dummies), dummy


def _flatten(array: pa.Array) -> pa.Array:
    """Return a flattened list array preserving top level nulls, as pyarrow silently drops them."""
    arr2, dummy = _fill_nulls(array)

    arr2 = arr2.flatten()
    if dummy is None:
        return arr2

    return pc.if_else(pc.equal(arr2, dummy), pa.scalar(None, type=arr2.type), arr2)


def _array_indices(array: pa.Array) -> pa.Array:
    """Return indices of an array."""
    arr2, _ = _fill_nulls(array)
    return pc.list_parent_indices(arr2)


def _inner_indices(array: pa.Array, as_list: bool = False) -> pa.Array:
    """Return an array or a listarray with values from 0 to length of each array."""
    final_size = len(array.value_parent_indices())
    # null lists have no values: count them as empty
    value_lengths = pc.fill_null(array.value_lengths().cast("int64"), 0)
    # start position of each list in the flat values (exclusive cumulative
    # sum), also correct for an empty array
    sub_lengths = pc.subtract(pc.cumulative_sum(value_lengths), value_lengths)
    shift = _align_to_lengths(sub_lengths, value_lengths)
    indices = pa.arange(0, final_size)
    indices = pc.subtract(indices, shift)

    if not as_list:
        return indices

    # offsets with nulls
    offsets = _fill_nulls(array)[0].offsets
    return pa.ListArray.from_arrays(values=indices, offsets=offsets)


def _similar_arrays(arr1: pa.Array, arr2: pa.Array) -> pa.Array:
    """Test if arrays have the same length for each array."""
    if type(arr1) is not type(arr2):
        raise ValueError("Arrays must have same type")

    return pc.equal(_array_indices(arr1), _array_indices(arr2))


def _max_or_zero(value) -> int:
    """Integer value of a max scalar, 0 if it is null (empty or all null array)."""
    value = value.as_py() if isinstance(value, pa.Scalar) else value
    return 0 if value is None else int(value)


def _equal(arr1: pa.Array, arr2: pa.Array) -> pa.Array:
    """Test equality of arrays with nulls, if null on both side returns True, else False."""
    if isinstance(arr1, pa.ListArray):
        max1 = pc.max(arr1.flatten())
    else:
        max1 = pc.max(arr1)
    if isinstance(arr2, pa.ListArray):
        max2 = pc.max(arr2.flatten())
    else:
        max2 = pc.max(arr2)
    # max is null for empty or all null arrays
    dummy = max(_max_or_zero(max1), _max_or_zero(max2)) + 1
    arr1_filled, _ = _fill_nulls(arr1, dummy)
    arr2_filled, _ = _fill_nulls(arr2, dummy)

    return pc.equal(arr1_filled, arr2_filled)


def _align(array: pa.Array, target: pa.Array) -> pa.Array:
    """Return array values repeated to match the lengths of a ListArray."""
    if len(target) != len(array):
        raise ValueError("Arrays must have the same length")

    # list_array may contain Na, value_lengths considers them as null,
    # replace by 1 as they should be compared

    lengths = pc.fill_null(target.value_lengths(), 1)
    return _align_to_lengths(array, lengths)


def _align_to_lengths(array: pa.Array, lengths: pa.Array) -> pa.Array:
    """Return array values repeated to match the lengths array."""
    array_numpy = array.to_numpy()
    lengths_numpy = lengths.to_numpy()
    return pa.array(np.repeat(array_numpy, lengths_numpy))


def _overflow_mask(lengths: pa.Array, position: int | pa.Array | pd.Series) -> pa.Array:
    """Return mask for positions that overflow array lengths."""
    if isinstance(position, pd.Series):
        pos = position.values
    else:
        pos = position
    negative = pc.and_(pc.less(pos, 0), pc.less_equal(pos, pc.negate(lengths)))
    positive = pc.and_(pc.greater_equal(pos, 0), pc.greater_equal(pos, lengths))
    return pc.or_(negative, positive)


def _get_at(array: pa.Array, position: int | pa.Array | pd.Series) -> pa.Array:
    """Get value at position in each sub-array, handling negative indices."""
    lengths = array.value_lengths()
    lengths = pc.fill_null(lengths, 1)

    cum_lengths = pc.cumulative_sum(lengths)

    # add 0 for start of array
    cum_lengths = pa.concat_arrays([pa.array([0], type=lengths.type), cum_lengths])

    # add to indices and take from expanded df array
    if isinstance(position, pd.Series):
        df = position.copy()
        df.loc[df < 0] = df + lengths
        new_pos = _to_array(df)

    elif isinstance(position, (pa.Array, pa.ChunkedArray)):
        negative_pos = pc.add(lengths, position)
        new_pos = pc.if_else(pc.less(position, 0), negative_pos, position)

    elif position >= 0:
        new_pos = pa.array([position] * len(lengths), type=lengths.type)
    else:
        new_pos = pc.add(lengths, position)

    overflow_mask = _overflow_mask(lengths, new_pos)

    # force position between bounds

    zeros = pa.array([0] * len(new_pos), type=new_pos.type)
    new_pos = pc.if_else(pc.less(new_pos, 0), zeros, new_pos)
    new_pos = pc.if_else(pc.less(new_pos, lengths), new_pos, pc.subtract(lengths, 1))
    new_pos = pc.add(cum_lengths[0:-1], new_pos)

    array = _flatten(array)
    if len(array) == 0:  # only empty lists: no value to take
        return pa.nulls(len(new_pos), type=array.type)
    array = array.take(new_pos)

    return pc.if_else(overflow_mask, pa.nulls(len(array), type=array.type), array)


##----------------------------------------------------------------------------------------


@pd.api.extensions.register_series_accessor("listarray")
class ArrowListArray:
    """ExtensionArray for Arrow ListArray."""

    def __init__(self, pandas_obj):
        self._validate(pandas_obj)
        self._obj = pandas_obj

    def _validate(self, obj):
        """Validate obj is a series with pyarrow.list_ data."""
        if not isinstance(obj, pd.Series):
            raise TypeError("Data must be a pd.Series")
        if not _is_list_series(obj):
            raise TypeError("Data arrow type must be ListArray")

    @cached_property
    def array(self):
        """Pyarrow Array of pandas Series."""
        return _to_array(self._obj)

    @cached_property
    def flat(self):
        """Flatten pyarrow Array of pandas Series, with nulls."""
        return _flatten(self.array)

    @property
    def type(self):
        """Pandas dtype."""
        return self._obj.dtype

    @property
    def arrow_type(self):
        """Pyarrow List Type."""
        return self.type.pyarrow_dtype

    @property
    def scalar_arrow_type(self):
        """Pyarrow scalar type contained in the list."""
        return self.arrow_type.value_type

    @cached_property
    def offsets(self):
        """Pyarrow offset array."""
        return self.array.offsets

    @cached_property
    def index(self):
        """Series index."""
        return self._obj.index

    @cached_property
    def array_indices(self):
        """Indices of list arrays."""
        return _array_indices(self.array)

    @cached_property
    def flat_inner_indices(self):
        """Flattened indices of list arrays."""
        return _inner_indices(self.array, as_list=False)

    @cached_property
    def value_lengths(self):
        """Value lengths of flattened list array."""
        return self.array.value_lengths()

    @cached_property
    def length(self):
        """Length of list array."""
        return len(self._obj)

    def validate_other(self, other, length=False, scalar=False):
        """Validate that other is a valid array or series for operations.

        Parameters
        ----------
        other : pd.Series, pa.ListArray, int, or float
            The object to validate.
        length : bool, default False
            If True, check that each array has the same length as self.
        scalar : bool, default False
            If True, allow scalar values (int or float).

        Raises
        ------
        ValueError
            If other is not a Series of ListArrays or a ListArray (when scalar=False).
        """
        if not scalar and not (isinstance(other, (pd.Series, pa.ListArray))):
            raise ValueError("Other must be a Series of ListArrays or a ListArray")

        if scalar and isinstance(other, (int, float)):
            return True

        if isinstance(other, pd.Series) and _is_list_series(other):
            if not length:
                return True
            _length = _to_array(other).value_lengths()
            if self.value_lengths == _length:
                return True
            else:
                raise ValueError("Each array length does not match")
        elif isinstance(other, pd.Series):
            return True  # allow Series of scalars

        if isinstance(other, pa.ListArray):
            if not length:
                return True
            _length = other.value_lengths()
            if self.value_lengths == _length:
                return True
            else:
                raise ValueError("Each array length does not match")

        raise ValueError(
            "Other must be a scalar, a Series of ListArrays or a ListArray"
        )

    # ------------------------------------------------------------------------------------------
    # decorators to pack results

    @staticmethod
    def flat_results(func: Callable) -> pd.Series:
        """Decorator to pack ListArray results in a Series with self._obj index."""

        def wrapper(self, *arg, **kw):
            array = func(self, *arg, **kw)
            if array is None:
                return None
            df = array.to_pandas(types_mapper=pd.ArrowDtype)
            df.index = self.index
            return df

        return wrapper

    @staticmethod
    def pack_results(func: Callable) -> pd.Series:
        """Decorator to pack results in a Series with same offsets and index as self._obj."""

        def wrapper(self, *arg, **kw):
            array = func(self, *arg, **kw)
            if array is None:
                return None
            listarray = pa.ListArray.from_arrays(values=array, offsets=self.offsets)
            df = listarray.to_pandas(types_mapper=pd.ArrowDtype)
            df.index = self.index
            return df

        return wrapper

    @staticmethod
    def expand_results(func: Callable) -> pd.Series:
        """Decorator to pack results in a flat Series with duplicated self index."""

        def wrapper(self, *arg, **kw):
            array = func(self, *arg, **kw)
            if array is None:
                return None
            df = array.to_pandas(types_mapper=pd.ArrowDtype)
            df.index = pd.Series(self.index).repeat(pc.list_value_length(self.array))
            return df

        return wrapper

    # ------------------------------------------------------------------------------------------
    # base data functions

    @expand_results
    def flatten(self) -> pa.Array:
        """Flatten to a scalar array, keeping null values (pyarrow drops them)."""
        return self.flat

    def inner_indices(self, as_list=False):
        """Return the position of each value in its list.

        As a ListArray Series with the same index if as_list, else as a flat
        Series with the index of each value's list, as flatten.
        """
        if as_list:
            return self.flat_results(lambda obj: _inner_indices(obj.array, as_list=True))(
                self
            )
        return self.expand_results(lambda obj: obj.flat_inner_indices)(self)

    @pack_results
    def equal_offsets(self, other: pa.Array) -> pa.Array:
        """Compare offsets of ListArray Series."""
        if not self.validate_other(other, length=False, scalar=False):
            raise ValueError("Other must be a Series of ListArrays or a ListArray")

        array = _to_array(other)
        return pc.equal(self.array_indices, _array_indices(array))

    @pack_results
    def equal(self, other: pa.Array) -> pa.Array:
        """Return a boolean comparing each sub array with other dataframe."""
        if not self.validate_other(other, length=False, scalar=False):
            raise ValueError("Other must be a Series of ListArrays or a ListArray")

        other_array = _to_array(other)

        _same_indices = _similar_arrays(self.array, other_array)
        _same_values = _equal(self.flat, _flatten(other_array))

        return pc.and_(_same_indices, _same_values)

    @pack_results
    def isna(self):
        """Return a ListArray mask, True where values are null."""
        return pc.is_null(self.flat)

    @pack_results
    def notna(self):
        """Return a ListArray mask, True where values are not null."""
        return pc.is_valid(self.flat)

    # ------------------------------------------------------------------------------------------
    # math functions

    def aggregate(self, aggregator: str | list[str]):
        """Aggregate arrays with aggreagtor function or list of functions."""
        # create a table to use pyarrow aggregation functions
        table = pa.table([self.array_indices, self.flat], names=["keys", "values"])

        if isinstance(aggregator, str):
            aggs = [("values", aggregator)]
        elif isinstance(aggregator, list) and all(
            isinstance(x, str) for x in aggregator
        ):
            aggs = [("values", x) for x in aggregator]
        else:
            raise ValueError("aggregator must be a string or a list of strings")

        grped = table.group_by("keys", use_threads=True).aggregate(aggs)
        grped = grped.sort_by("keys")  # group_by returns rows in random order

        # empty lists have no group: reindex on all list positions, so that
        # they get a null value and the result stays aligned with self
        df = grped.to_pandas(types_mapper=pd.ArrowDtype).set_index("keys")
        df = df.reindex(range(len(self.array)))
        df.index = self.index

        if isinstance(aggregator, list):
            return df.rename(columns={"values_" + x: x for x in aggregator})
        return df["values_" + aggregator]

    def hash(
        self, dtype: str | pa.DataType = "uint64[pyarrow]", seed: int = 0
    ) -> pd.Series:
        """Hash each array to a unique value, taking integer order into account."""
        return hash_list_array(self._obj, dtype=dtype, seed=seed)

    # ------------------------------------------------------------------------------------------
    # math or compare with other array or scalar functions

    def _combine(self, other, func: Callable) -> pa.Array:
        """Combine array with other Series, array or scalar based on func pyarrow function."""
        if not self.validate_other(other, length=True, scalar=True):
            raise ValueError(
                "Other must be a Series of ListArrays, a ListArray or a scalar"
            )

        if isinstance(other, (int, float)):
            other_array = other
        elif isinstance(other, pa.ChunkedArray):
            other_array = _flatten(other.combine_chunks())
        elif isinstance(other, pa.ListArray):
            other_array = _flatten(other)
        elif isinstance(other, pa.Array):
            other_array = pa.array(other)
        elif _is_list_series(other):
            other_array = _flatten(_to_array(other))
        elif isinstance(other, pd.Series):
            other_array = _align(_to_array(other), self.array)
        else:
            raise ValueError("Other type cannot be used")

        return func(self.flat, other_array)

    @pack_results
    def add(self, other):
        """Add other Array, Series or scalar value."""
        return self._combine(other, pc.add)

    @pack_results
    def subtract(self, other):
        """Subtract other Array, Series or scalar value."""
        return self._combine(other, pc.subtract)

    @pack_results
    def multiply(self, other):
        """Multiply other Array, Series or scalar value."""
        return self._combine(other, pc.multiply)

    @pack_results
    def divide(self, other):
        """Divide other Array, Series or scalar value."""
        return self._combine(other, pc.divide)

    @pack_results
    def and_(self, other):
        """Boolean and with other Array, Series or scalar value."""
        return self._combine(other, pc.and_)

    @pack_results
    def or_(self, other):
        """Boolean or with other Array, Series or scalar value."""
        return self._combine(other, pc.or_)

    @pack_results
    def xor(self, other):
        """Boolean xor with other Array, Series or scalar value."""
        return self._combine(other, pc.xor)

    @flat_results
    def contains(self, other):
        """Test if array contains other, as a scalar, an array or Series with same size."""
        if not self.validate_other(other, length=True, scalar=True):
            raise ValueError(
                "Other must be a Series of ListArrays, a ListArray or a scalar"
            )

        if isinstance(other, (int, float)):
            array = self.flat
            mask = _equal(array, other)

        elif isinstance(other, pa.Array | pa.ChunkedArray | pd.Series):
            other_array = _align(_to_array(other), self.array)

            # replace null by [Null] to avoid dropping during flatten
            array = self.flat
            mask = _equal(array, other_array)
        else:
            raise TypeError("Other must be a scalar, a Series or an array")

        results = pa.table([self.array_indices, mask], names=["keys", "values"])
        results = results.group_by("keys").aggregate([("values", "any")])

        # empty lists have no group and contain nothing: False
        found = np.zeros(len(self.array), dtype=bool)
        keys = results["keys"].to_numpy()
        found[keys] = pc.fill_null(results["values_any"], False).to_numpy()
        return pa.array(found)

    @flat_results
    def intersects(self, other):
        """Compare values in self and other, both arrays must be sorted."""
        if not self.validate_other(other, length=False, scalar=False):
            raise TypeError("Other must be a Series of ListArrays or a ListArray")

        array = self.array
        if isinstance(other, (pa.Array, pa.ChunkedArray, pd.Series)):
            other_array = _to_array(other)
        else:
            raise TypeError("Other must be a Series or an array")

        mask1 = pc.less(_get_at(other_array, 0), _get_at(array, -1))
        mask2 = pc.less(_get_at(array, 0), _get_at(other_array, -1))

        return pc.or_(mask1, mask2)

    # ------------------------------------------------------------------------------------------
    # query listarray

    @flat_results
    def get(self, position):
        """
        Values at position Array, Series or integer, if negative, return value from end.

        Return NA if position is higher than array length.
        """
        if not isinstance(position, (int, pa.Array, pd.Series)):
            raise TypeError("Position must be an integer, an array or a Series")
        return _get_at(self.array, position)

    @pack_results
    def is_between(self, start=None, end=None, inclusive="both"):
        """Test if values are beween start and end, inclusive of start, end or both."""
        flat = self.flat
        if start is None:
            mask = None
        elif inclusive in {"start", "both"}:
            mask = pc.greater_equal(flat, start)
        else:
            mask = pc.greater(flat, start)
        if end is not None:
            if inclusive in {"end", "both"}:
                end_mask = pc.less_equal(flat, end)
            else:
                end_mask = pc.less(flat, end)
            if mask is None:
                mask = end_mask
            else:
                mask = pc.and_(mask, end_mask)

        return mask

    def slice(self, start=None, end=None, inclusive="both"):
        """Slice each array between start and end."""
        if start is None and end is None:
            raise ValueError("start and end must not be None")

        flat_indices = self.flat_inner_indices
        if end is not None:
            end_array = _align(_to_array(end), self.array)
            if inclusive in {"start", "both"}:
                mask = pc.less_equal(flat_indices, end_array)
            else:
                mask = pc.less(flat_indices, end_array)
        else:
            mask = None

        if start is not None:
            start_array = _align(_to_array(start), self.array)
            if mask is None and inclusive in {"start", "both"}:
                mask = pc.greater_equal(flat_indices, start_array)
            elif mask is None:
                mask = pc.greater(flat_indices, start_array)
            else:
                mask = pc.and_(mask, pc.greater_equal(flat_indices, start_array))

        new_index = _align(_to_array(self.index), self.array)
        new_index = new_index.filter(mask)
        kept = self.array_indices.filter(mask)
        new_offsets = _offsets(pd.Series(kept, dtype=pd.ArrowDtype(kept.type)))
        new_values = self.flat.filter(mask)

        array = pa.ListArray.from_arrays(values=new_values, offsets=new_offsets)
        new_index = pa.ListArray.from_arrays(values=new_index, offsets=new_offsets)
        new_index = _get_at(new_index, 0)

        return pd.Series(data=array, dtype=self.type, index=new_index)

    @pack_results
    def match(self, other, direction="forward"):
        """Return values from other array that are closest to each value in each array."""
        other_array = _to_array(other)

        if direction == "forward":
            side = "left"
        elif direction == "backward":
            side = "right"
        else:
            raise ValueError("Direction must be either forward or backward")

        if len(self.array) == 0:
            return self.flat

        df = pd.Series(self.array).to_frame("_right")
        df["_left"] = other_array
        df = pd.Series(np.unstack(df.to_numpy()), index=self.index)
        max1 = _max_or_zero(pc.max(self.array.flatten()))
        max2 = _max_or_zero(pc.max(other_array.flatten()))
        dummy = max(max1, max2) + 1

        def _match_func(array, side, dummy):
            arr = np.concat([array[1], [dummy]])
            match = np.searchsorted(arr, array[0], side=side)
            return arr[match]

        array = pa.array(
            df.apply(
                _match_func,
                args=(
                    side,
                    dummy,
                ),
            ),
            from_pandas=True,
        )

        # replace dummy values
        array = array.flatten()
        return pc.if_else(pc.equal(array, dummy), None, array)

    def filter(self, mask):
        """Filter by mask boolean listarray."""
        flat_mask = _flatten(_to_array(mask))
        array_indices = self.array_indices.filter(flat_mask)
        ref = self.flat.filter(flat_mask)

        # mask index
        base_index = _align(_to_array(self.index), self.array)
        base_index = pc.unique(base_index.filter(flat_mask))

        offsets = _offsets(
            pd.Series(array_indices, dtype=pd.ArrowDtype(array_indices.type))
        )

        res = pa.ListArray.from_arrays(
            values=ref, offsets=offsets, type=self.array.type
        )
        return pd.Series(res, index=base_index, dtype=self.type)

    @pack_results
    def replace(self, to_replace, new_values):
        """Replace values by value in each array, both can be scalar or same sized arrays/series."""
        return pc.if_else(pc.equal(self.flat, to_replace), new_values, self.flat)

    def insert(self, values, position):
        """Insert values at position (array or integer) in array."""
        lengths = self.value_lengths

        if isinstance(position, int):
            pos = pa.repeat(position, len(values))
        elif isinstance(position, pd.Series):
            pos = _to_array(position)
        elif isinstance(position, (pa.Array, pa.ChunkedArray)):
            pos = position

        if pc.any(pc.less(pos, 0)):
            raise ValueError("positions must be positive")
        if pc.any(pc.greater(pos, lengths)):
            raise ValueError("positions must be smaller or equal to array lengths")

        # result size is array + nb subarray
        final_lengths = pc.add(lengths, 1)

        # align values and position to final result format
        final_values = _align_to_lengths(values, final_lengths)
        final_pos = _align_to_lengths(pos, final_lengths)

        # inner array indices in final format
        full_indices = pa.arange(0, len(final_pos))
        # OLD: .tolist() materialises entire array to Python before passing to pa.array()
        # shift = pc.cumulative_sum(pa.array([0, *final_lengths.tolist()]))[:-1]
        # NEW: build the prepended array in PyArrow without materialising to Python
        shift = pc.cumulative_sum(
            pa.concat_arrays([pa.array([0], type=final_lengths.type), final_lengths])
        )[:-1]
        shift = _align_to_lengths(shift, final_lengths)
        final_indices = pc.subtract(full_indices, shift)

        # take position in input array in final format
        shift = _align_to_lengths(pa.arange(0, self.length), final_lengths)
        final_take = pc.subtract(full_indices, shift)
        take_above = pc.subtract(final_take, 1)

        # take in array if before or equal position and
        # final_take not last row
        # as adding to last last position of last row is outside initial indices
        # else take position above (-1)
        mask = pc.and_(
            pc.less_equal(final_indices, final_pos),
            pc.not_equal(final_take, len(self.flat)),
        )
        final_take = pc.if_else(mask, final_take, take_above)

        # map original data to new format, select values at position
        if len(self.flat) == 0:  # only empty lists: results are the values
            final_res = final_values
        else:
            final_res = self.flat.take(final_take)
            final_res = pc.if_else(
                pc.equal(final_indices, final_pos), final_values, final_res
            )

        # new offsets
        offsets = pc.add(self.offsets, pa.arange(0, self.length + 1))
        res = pa.ListArray.from_arrays(values=final_res, offsets=offsets)
        return pd.Series(res, index=self.index, dtype=self.type)

    @flat_results
    def interpolation_ratio(self, position, values):
        """Linearly interpolate between position and previous position if values were inserted."""
        pos_array = _to_array(position)
        values_array = _to_array(values)

        if pc.any(pc.equal(pos_array, self.value_lengths)):
            raise NotImplementedError("Insertion after last position")

        after = _get_at(self.array, pos_array)
        before = _get_at(self.array, pc.subtract(pos_array, 1))

        ratio = pc.divide(pc.subtract(values_array, before), pc.subtract(after, before))

        return ratio

    @flat_results
    def interpolate(self, position, ratio):
        """Linearly interpolate a value at position based on ratio, return na for first position."""
        pos_array = _to_array(position)
        ratio_array = _to_array(ratio)

        if pc.any(pc.equal(pos_array, self.value_lengths)):
            raise NotImplementedError("Interpolation after last position")

        after = _get_at(self.array, pos_array)
        before = _get_at(self.array, pc.subtract(pos_array, 1))

        values = pc.add(before, pc.multiply(ratio_array, pc.subtract(after, before)))

        # if position is 0, use next_position
        values = pc.if_else(pc.equal(pos_array, 0), after, values)

        return values

    def search_sorted(self, values, inclusive=True):
        """Return position in sorted ListArray that value must be inserted to maintain order."""
        if isinstance(values, pd.Series):
            val_array = _to_array(values)
        elif isinstance(values, pa.Array):
            val_array = values
        else:
            raise TypeError("Values must be a Series or an Array")

        if inclusive:
            mask = pc.less_equal(_align(val_array, self.array), self.flat)
        else:
            mask = pc.less(_align(val_array, self.array), self.flat)

        # create list array for mask is true
        indices = self.flat_inner_indices.filter(mask)
        array_indices = self.array_indices.filter(mask)

        table = pa.table([array_indices, indices], names=["keys", "values"])
        table = table.group_by("keys", use_threads=True).aggregate([("values", "min")])

        # convert to self
        df = table["values_min"].to_pandas(types_mapper=pd.ArrowDtype)
        df.index = self.index[table["keys"]]
        df = df.reindex(self.index)

        # if insertion position is after last point, return length
        return df.fillna(pd.Series(self.value_lengths, index=df.index))
