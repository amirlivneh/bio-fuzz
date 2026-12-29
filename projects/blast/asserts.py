"""How the scripts in BLAST+'s issues assert the correct result, see biofuzz.asserts.load."""

from biofuzz.asserts import KEEP

PROOFS = {
    "table: *": ("value", "value"),
    "database: *": ("value", "value"),
    "same search: part *": KEEP,  # the places of the two searches differ by the start of the part
    "same search: *": "\nassert hits[0] == hits[1], hits\n",
    "*": KEEP,  # the script prints both results
}
