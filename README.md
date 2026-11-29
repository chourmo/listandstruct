# listandstruct

Minimal helpers around pandas and pyarrow list/struct arrays.

## Installation

```bash
pixi install
```

## Usage Examples

### StructArray

Convert a DataFrame to a Series of structs:

```python
import pandas as pd
from listandstruct import struct_array

# Create a DataFrame
df = pd.DataFrame({
    'a': [1, 2, 3],
    'b': ['x', 'y', 'z']
})

# Convert to StructArray
structs = struct_array(df)
print(structs)

# Expand back to DataFrame
df_expanded = structs.structarray.expand()
```

### ListArray

Group a Series into a ListArray by ids:

```python
import pandas as pd
from listandstruct import list_array

# Create data with grouping ids
values = pd.Series([1, 2, 3, 4, 5, 6])
ids = pd.Series(['A', 'A', 'A', 'B', 'B', 'B'])

# Create ListArray
lists = list_array(values, ids=ids)
print(lists)
# Output: 0    [1, 2, 3]
#         1    [4, 5, 6]

# Flatten back
flat = lists.listarray.flatten()

# Aggregate operations
sums = lists.listarray.aggregate('sum')
means = lists.listarray.aggregate('mean')

# Get elements at position
first = lists.listarray.get(0)  # First element of each array
last = lists.listarray.get(-1)  # Last element of each array
```

## Development

Run tests:

```bash
pixi run test
```

Open a Python shell:

```bash
pixi run python
```

## Prefix publication

The `Publish prefix package` workflow publishes to the `urbandev` prefix.dev
channel when `[project].version` changes on `master`. Update
`[tool.pixi.package].version` to the same value. The recipe reads the project
version directly; tests and package installation checks must pass before upload.

Configure the channel's **Settings > Repository Access** to authorize GitHub
repository `chourmo/listandstruct`, workflow `publish.yml`, with **Read/write**
access. The workflow uses OIDC and does not require an API key. `urbandev`
must be the channel's canonical reference; for a non-primary channel use its
`namespace/channel` reference in the workflow.

If publication fails for a transient reason, rerun the failed workflow. A
rerun uses the original commit; after fixing code on `master`, run the workflow
manually instead. Use build number `0` if the version was not uploaded, or a
higher build number to publish a correction. Existing artifacts are not
overwritten.
