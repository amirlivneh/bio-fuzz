"""How the scripts in Scanpy's issues assert the correct result, see biofuzz.asserts.load."""

import ast
import re

from biofuzz.asserts import shown


def ingest_labels(f):
    cells = re.findall(r"new cell (\d+): .*? are all np\.str_\('(.*?)'\)", shown(f, "got"))
    return f"""
expected = {dict((int(cell), label) for cell, label in cells)}  # new cell: the one label that its nearest reference cells carry
labels = {{cell: query.obs["group"].iloc[cell] for cell in expected}}
assert labels == expected, f"expected {{expected}}, got {{labels}}"
"""


def close(name, want, got, rtol, atol):
    return f"""
{name} = np.abs({got} - {want}).max()
assert np.allclose({got}, {want}, rtol={rtol}, atol={atol}), f"expected the same values, got a difference of {{{name}}}"
"""


def gene_statistics(rtol, atol, other_storage=False):
    """``df`` and ``df2`` hold the same statistics of the genes. The check names the columns that differ."""
    def proof(f):
        column = next(iter(ast.literal_eval(shown(f, "expected"))))
        text = close("difference", f'df["{column}"]', f'df2["{column}"]', rtol, atol)
        if not other_storage:
            return text
        call = re.search(r"^df = (.*)$", f["reproducer"], re.MULTILINE).group(1).replace("(adata,", "(other,")
        return f"""
other = adata.copy()
other.X = other.X.toarray() if sp.issparse(other.X) else sp.csr_matrix(other.X)
df2 = {call}{text}"""
    return proof


def constant_gene(f):
    """The documentation: a constant gene stays as it is, or becomes 0."""
    rows = f["values"]["expected"]
    if any(row != rows[0] for row in rows):
        return None
    matrix = "adata.layers['kept']" if "layer=" in f["reproducer"] else "adata.X"
    return f"""
X = {matrix}.toarray() if sp.issparse({matrix}) else {matrix}
constant = X[0, X.min(axis=0) == X.max(axis=0)]  # the genes that have one value in all cells
expected = {[round(x, 6) for x in rows[0]]}
assert np.allclose(constant, expected, rtol=0, atol=1e-3), f"expected {{expected}}, got {{constant}}"
"""


def stored(f):
    kind = re.search(r"out=A\.(\w+)\['mine'\]", f["reproducer"]).group(1)
    return f"""
stored = adata.{kind}["mine"]
assert np.allclose(stored, value, atol=1e-5, equal_nan=True), f"expected {{np.asarray(value)[0]}} for the first cell, got {{np.asarray(stored)[0]}}"
"""


PROOFS = {
    "count types: *": "\nassert np.allclose(got, expected, rtol=5e-3, atol=5e-3, equal_nan=True), (expected, got)\n",
    "dpt slow components": "\nassert found >= expected - 0.05, f\"expected a correlation of {expected:.2f} with the true position, got {found:.2f}\"\n",
    "clip of the first batch": "\nassert np.allclose(expected, found, rtol=1e-3, atol=1e-3), f\"expected the same residual variances with other batch names, got a difference of {np.abs(expected - found).max():.2f}\"\n",
    "numbered categories": "\ndifference = np.abs(expected - found).max()\nassert difference < 0.02, f\"expected the residuals of a model with one column per batch, got a difference of {difference:.2f}\"\n",
    "gene pool order": "\nassert abs(found - expected) <= 0.02, f\"expected a mean score of {expected}, got {found}\"\n",
    "label transfer with own PCA": "\nassert found >= 0.9, f\"expected nearly all labels to be right, got a share of {found}\"\n",
    "label transfer without PCA": "\nassert isinstance(found, float), found\n",
    "duplicate names: *": lambda f: None if "Error" in str(f["got"]) else '\nassert found.shape == expected.shape, f"expected {expected.shape}, got {found.shape}"\nassert np.allclose(found, expected, rtol=1e-4, atol=1e-6, equal_nan=True), "expected the same values"\n',
    "harmony theta: *": '\nassert np.allclose(found, expected, rtol=0, atol=0.01), f"expected the same coordinates, got a difference of {np.abs(found - expected).max()}"\n',
    "geo files: equals sign": "\nassert found == expected, f\"expected {expected}, got {found}\"\n",
    "nullable columns: combat": {"fails": "TypeError|UFuncTypeError|_UFuncInputCastingError"},
    "nullable columns: *result": '\nassert np.allclose(result, expected, rtol=1e-4, atol=1e-4, equal_nan=True), f"expected {expected.ravel()[:8]}, got {result.ravel()[:8]}"\n',
    "another order: *": '\nassert np.allclose(found, expected, rtol=1e-3, atol=1e-3, equal_nan=True), f"expected {expected.tolist()}, got {found.tolist()}"\n',
    "marker genes: illico on a view": {"fails": "KeyError"},
    "out=True equals the stored result (*": stored,
    "neighbors: weights of the graph": """
weights = adata.obsp["connectivities"].toarray()
assert np.isfinite(weights).all() and weights.min() >= 0 and weights.max() <= 1 + 1e-6, f"expected weights between 0 and 1, got {weights.min()} to {weights.max()}"
assert np.allclose(weights, weights.T, atol=1e-6), f"expected a symmetric graph, got weights that differ by up to {np.abs(weights - weights.T).max()} between the two directions"
""",
    "neighbors: graph from given distances (*": """
weights = other.obsp["connectivities"]
weights = weights.toarray() if sp.issparse(weights) else weights
assert np.isfinite(weights).all(), f"expected finite weights, got {weights}"
""",
    "ingest label of unanimous neighbors": ingest_labels,
    "combat ignores a gene expressed nowhere": close("difference", "out", "wider", "1e-4", "1e-6"),
    "hvg storage agree": gene_statistics("1e-3", "1e-4", other_storage=True),
    "hvg cell order": gene_statistics("1e-4", "1e-6"),
    "hvg single batch": ("genes", 'df2.index[df2["highly_variable"]].tolist()'),
    "scale of a constant gene": constant_gene,
    "combat leaves X writable": {"fails": "ValueError"},
}
