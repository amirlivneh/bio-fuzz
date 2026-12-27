"""How the scripts in ESM's issues assert the correct result, see biofuzz.asserts.load."""


def protein_feature(f):
    key = f["signature"].rpartition("protein features ")[2]
    return key, f"quick[{key!r}].tolist()"


PROOFS = {
    "packed proteins: *": "\nassert difference < 1e-2 * max(1.0, alone.abs().max().item()), f\"the packed protein differs by {difference}\"\n",
    "msa formats: stockholm deletions": "\nassert found == expected, f\"expected {expected}, got {found}\"\n",
    "modified residues: *": "\nassert len(found) == len(expected), f\"{len(expected)} residues have an alpha carbon in the file, {len(found)} in the chain\"\n",
    "pdb numbering: *": "\nassert found == expected, f\"expected {expected}, got {found}\"\n",
    # fold
    "protein features *": protein_feature,
    # sampling: the functions must not change the tensor of the caller
    "top_p leaves the input alone": ("after", "logits.numpy()"),
    "sample_logits leaves the input alone": ("after", "logits.numpy()"),
    # structure
    "ideal cbeta tensor": """
from_tensor = infer_cbeta_from_atom37(torch.from_numpy(chain.atom37_positions)).numpy()
assert np.allclose(from_tensor, cb, atol=1e-3, equal_nan=True), f"expected the positions of the array, {cb}, got {from_tensor}"
""",
    # affine
    "affine index": ("translation", "one.trans.numpy()"),
    # distributed
    "updated strides": ("strides", "[int(s) for s in strides]"),
}
