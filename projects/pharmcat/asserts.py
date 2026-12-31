"""How the scripts in PharmCAT's issues assert the correct result, see biofuzz.asserts.load.

Every script starts the PharmCAT jar, which the script's first line links to, so none of them runs here: the scripts
print the result and keep the expected value next to them in the issue.
"""

from biofuzz.asserts import KEEP

PROOFS = {
    "*": KEEP,
}
