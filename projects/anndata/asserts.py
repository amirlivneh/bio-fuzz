"""How the scripts in anndata's issues assert the correct result, see biofuzz.asserts.load."""

import re

from biofuzz.asserts import shown

SLOT = r"(?:layers|obsm|varm|obsp|varp)\['[^']*'\]"


def subset(f):
    """``<what> <got>, expected <want>``: the first difference between a subset and the same rows and columns in NumPy."""
    first = re.match(rf"(obs_names|var_names|X|{SLOT}) (\[.*?\]), expected (\[.*?\])(?:;|$)", shown(f, "got"))
    if not first:
        return None
    what, _, want = first.groups()
    if what.endswith("_names"):
        return f"""
names = sub.{what}.tolist()
assert names == {want}, f"expected {want}, got {{names}}"
"""
    return f"""
values = sub.{what}.toarray() if sp.issparse(sub.{what}) else np.asarray(sub.{what})
expected = np.array({want.replace("nan", "np.nan")})
assert np.array_equal(values, expected, equal_nan=True), f"expected {{expected.tolist()}}, got {{values.tolist()}}"
"""


def dask_concat(f):
    slot = re.match(rf"(X|{SLOT}):", shown(f, "got"))
    return slot and f"""
expected, got = (np.asarray(x, dtype=float) for x in (want.{slot[1]}, out.{slot[1]}))
assert np.array_equal(got, expected, equal_nan=True), f"expected {{expected.tolist()}}, got {{got.tolist()}}"
"""


def frame_columns(name):
    """The check found other columns in ``obs`` or ``var`` of this object."""
    def proof(f):
        first = re.match(r"(obs|var): columns (\[.*?\]) became \[", shown(f, "got"))
        return first and f"""
columns = list({name}.{first[1]}.columns)
assert columns == {first[2]}, f"expected columns {first[2]}, got {{columns}}"
"""
    return proof


def misaligned_matrix(f):
    return shown(f, "got").startswith("X (") and """
assert back.X is None or back.X.shape == back.shape, f"expected an error or a matrix of shape {back.shape}, got one of shape {back.X.shape}"
"""


def extra_columns(f):
    axis = re.search(r"no (obs|var) columns", shown(f, "expected")).group(1)
    return f"""
columns = list(out.{axis}.columns)
assert columns == list(want.{axis}.columns), f"expected columns {{list(want.{axis}.columns)}}, got {{columns}}"
"""


def raw_of(name):
    """``raw`` is there although it was removed, or the reverse."""
    def proof(f):
        return {"raw was not None": f'\nassert {name}.raw is not None, "expected raw, got None"\n',
                "raw was None": f'\nassert {name}.raw is None, "expected no raw, got one"\n',
                "raw.X was not None and became NoneType": f'\nassert {name}.raw.X is not None, "expected the matrix of raw, got None"\n'}.get(shown(f, "got"))
    return proof


def lazy_shape(f):
    dim = dict(map(tuple, f["notes"]))["Dataset2D"]
    return "shape", f"list(adata.{dim}.shape)"


def hdf_names(f):
    X, key, rows, cols = re.search(r"# matrix\.h5 holds (.*?) under '(\w+)', row_names (\[.*?\]) and col_names (\[.*?\])\n", f["reproducer"]).groups()
    return {"script": f"""import anndata as ad
import h5py
import numpy as np

with h5py.File("matrix.h5", "w") as file:
    file["{key}"] = {X}
    file["row_names"] = np.array({rows}, dtype="S")
    file["col_names"] = np.array({cols}, dtype="S")
back = ad.io.read_hdf("matrix.h5", "{key}")
""", "then": f"""
names = [list(back.obs_names), list(back.var_names)]
assert names == [{rows}, {cols}], f"expected [{rows}, {cols}], got {{names}}"
"""}


def writeable(f):
    """``unwriteable()`` against what the writer does. The writer can refuse, so its call goes into the assert."""
    script = f["reproducer"]
    start = script.index("print(adata.unwriteable(")
    ask, write = script[start:].strip().splitlines()
    return {"script": script[:start], "then": f"""
unwriteable = {ask[len("print("):-1]}
try:
    {write}
    refused = False
except Exception:
    refused = True
assert bool(unwriteable) == refused, f"expected unwriteable() to be {{refused}}, got {{unwriteable}}"
"""}


def jax_twin(f):
    return {"fails": shown(f, "got").split(":")[0]}


def stacked(name):
    """The first difference between a subset of a collection and the same rows and columns in NumPy."""
    def proof(f):
        first = re.match(r"(X|layers\['[^']*'\]|obsm\['[^']*'\]): shape \(.*?\), expected (\(.*?\))(?:;|$)", shown(f, "got"))
        return first and f"""
assert {name}.{first[1]}.shape == {first[2]}, f"expected shape {first[2]}, got {{{name}.{first[1]}.shape}}"
"""
    return proof


def deleted_key(f):
    slot, key = re.search(r"target\.(\w+)(?:\.pop\(|\[)('[^']*')[\])]$", f["reproducer"].strip()).groups()
    return f"""
keys = list(target.{slot}.keys())
assert {key} not in keys, f"expected no key {key.strip(chr(39))}, got {{keys}}"
"""


def on_disk(f):
    first = re.match(r"(X|(?:layers|obsm|varm|obsp|varp)\['[^']*'\])\b", shown(f, "got"))
    return first and f"""
want, got = (np.asarray(x.toarray() if sp.issparse(x) else x, dtype=float) for x in (out.{first[1]}, back.{first[1]}))
assert np.array_equal(got, want, equal_nan=True), f"expected {{want.tolist()}}, got {{got.tolist()}}"
"""


def selection(f):
    """The values that a view of a backed object, or an index into a sparse_dataset, selects."""
    x = "v.X" if re.search(r"^v = ", f["reproducer"], re.M) else "got"
    return "values", f"({x}.toarray() if sp.issparse({x}) else np.asarray({x})).tolist()"


PROOFS = {
    "joined files: *": "\nassert np.allclose(found, expected, rtol=1e-5, atol=0), \"the joined file has other values than its parts\"\n",
    "outer join of lazy text": "\nassert got == expected, got",
    "type of lazy X": "\nassert got == expected, got",
    "genes of a view of one object": "\nassert got == expected, f'expected {expected}, got {got}'",
    "labels of a loose batch": "\nassert got == expected, f'the labels belong to cells {expected}, but the data to cells {got}'",
    "lazy files: columns": "\nassert sorted(found) == sorted(expected), f\"expected {expected}, got {found}\"\n",
    "text names: *": lambda f: None if "Error" in str(f["got"]) else "\nassert adata.shape == table.shape, f\"expected {table.shape[0]} cells, got {adata.n_obs}\"",
    "copies: copy.deepcopy of a view": ("shape", "list(other.shape)"),
    # object
    "unwriteable agrees with write*": writeable,
    "other library: * runs": jax_twin,
    "The assignment del_key keeps the rest": deleted_key,
    # collection
    "collection[cells, genes] values": stacked("view"),
    "a subset of a subset values": stacked("view2"),
    # concat
    "concat on disk differs from in memory": on_disk,
    # indexing
    "*indexing equals NumPy indexing*": subset,
    # merge
    "concat of Dask arrays equals concat in memory": dask_concat,
    "lazy concat without merge drops the other axis' columns": extra_columns,
    # lifecycle
    "a backed object stays backed when X is replaced": '\nassert adata.isbacked, "expected an object that is backed by its file, got one in memory"\n',
    "a file keeps its raw*": raw_of("found"),
    "a file keeps its data after a refused write": raw_of("found"),
    "* keeps its raw*": raw_of("adata"),
    # arrays
    "concat": frame_columns("out"),
    "lazy frame shape": lazy_shape,
    # backed
    "backed view": selection,
    "sparse_dataset indexing": selection,
    # files
    "A partial write (use=...)": frame_columns("back"),
    "damaged file gives aligned object": misaligned_matrix,
    "read_hdf names": hdf_names,
}
