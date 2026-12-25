#!/usr/bin/env python3
"""Fuzz Biotite's sequence types against Biopython and plain Python strings.

Each input is one or two sequences (DNA with or without ambiguous letters, protein, or a random
alphabet), a genetic code and the options of the call. Checks:

1. Translation equals Biopython's for every NCBI genetic code; the open reading frames are the ones a
   plain scan of the three frames finds, at the positions reported.
2. Complement, reverse and molecular weight equal Biopython's.
3. Encoding, slicing, assignment, concatenation, searching and counting equal the same operation on the text.
4. ``AlphabetMapper``, ``common_alphabet`` and positional sequences keep every symbol.
5. A ``CodonTable`` object agrees with the NCBI table in lookups, in print and after changes; E-values
   from ``EValueEstimator`` follow the Karlin-Altschul formula and fall with the score.
"""

import btgen
import numpy as np

from biofuzz import harness

with harness.instrumented_imports("biotite"):
    import biotite.sequence as seq
from Bio.Data import CodonTable as BioCodons
from Bio.Seq import Seq
from Bio.SeqUtils import molecular_weight

IMPORTS = ["import numpy as np", "import biotite.sequence as seq"]
CODES = [1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]  # the genetic codes that both libraries have
WHY = "Sequences are the input of every other analysis; a wrong symbol or position here ends up in all of them."
AA3 = {"A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS",
       "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL", "B": "ASX", "Z": "GLX", "X": "UNK", "*": " * "}


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    [translate, nucleotides, protein, text_like, alphabets, search, tables][p.int(0, 6)](p)


def translate(p):
    code = p.pick(CODES)
    dna = btgen.letters(p, btgen.NUC, 0, 60)
    if p.bool():  # more start and stop codons than chance gives
        dna = "".join(p.pick([dna[i: i + 3], "ATG", "TAA", "GTG", "TGA"]) for i in range(0, len(dna), 3))
    harness.note("sequence", dna)
    harness.setting("codon_table", code, 1)
    default = code == 1 and p.bool()  # the default table has a single start codon
    met = harness.setting("met_start", p.bool(), False)
    table = seq.CodonTable.default_table() if default else seq.CodonTable.load(code)
    bio = BioCodons.unambiguous_dna_by_id[code]
    forward, stops = bio.forward_table, set(bio.stop_codons)
    src = "seq.CodonTable.default_table()" if default else f"seq.CodonTable.load({code})"
    harness.code(f"dna = seq.NucleotideSequence({dna!r})", f"table = {src}", imports=IMPORTS)
    want = {c: "*" if c in stops and c not in forward else forward[c] for c in (a + b + d for a in "ACGT" for b in "ACGT" for d in "ACGT")}
    got = {k: str(v) for k, v in table.codon_dict().items()}
    harness.check(got == want, "A codon table of Biotite differs from the table of the same number in Biopython", check="codon table",
                  expected={k: v for k, v in want.items() if got.get(k) != v}, got={k: v for k, v in got.items() if want.get(k) != v}, why=WHY)
    starts = {"ATG"} if default else set(map(str, table.start_codons()))
    if not default:
        harness.check(starts == set(bio.start_codons), "The start codons of a codon table differ from Biopython's", check="start codons",
                      expected=sorted(bio.start_codons), got=sorted(starts), why=WHY, priority=harness.LOW)
    whole = dna[: len(dna) // 3 * 3]
    harness.code(f"print(seq.NucleotideSequence({whole!r}).translate(complete=True, codon_table=table))")
    got = str(seq.NucleotideSequence(whole).translate(complete=True, codon_table=table))
    # Biopython reads a codon that is both sense and stop as sense, like the table above
    expected = "".join(want[whole[i: i + 3]] for i in range(0, len(whole), 3))
    harness.check(got == expected, "translate(complete=True) gives the wrong protein", check="complete translation", expected=expected, got=got, why=WHY)
    if code == 1:
        harness.check(got == str(Seq(whole).translate()), "translate(complete=True) differs from Biopython", check="translation equals Biopython",
                      expected=str(Seq(whole).translate()), got=got, why=WHY)
    harness.code(f"proteins, positions = dna.translate(codon_table=table, met_start={met})", "print([str(x) for x in proteins], positions)")
    proteins, positions = seq.NucleotideSequence(dna).translate(codon_table=table, met_start=met)
    found = sorted((int(a), int(b), str(x)) for x, (a, b) in zip(proteins, positions))
    orfs = []
    for i in range(len(dna) - 2):
        if dna[i: i + 3] in starts:
            out, j = "", i
            while j + 3 <= len(dna):
                aa = want[dna[j: j + 3]]
                out += aa
                j += 3
                if aa == "*":
                    break
            if met:
                out = "M" + out[1:]
            orfs.append((i, j, out))
    harness.check(found == sorted(orfs), "translate() reports the wrong open reading frames", check=f"open reading frames (met_start={met})", expected=sorted(orfs), got=found, why=WHY)


def nucleotides(p):
    ambiguous = p.bool()
    dna = btgen.letters(p, btgen.NUC_AMBIGUOUS if ambiguous else btgen.NUC, 0, 40)
    given = dna.lower() if p.bool() else dna
    harness.note("sequence", given)
    harness.code(f"dna = seq.NucleotideSequence({given!r}, ambiguous={ambiguous or None})", "print(dna, dna.complement(), dna.reverse())", imports=IMPORTS)
    s = seq.NucleotideSequence(given, ambiguous=ambiguous or None)
    harness.check(str(s) == dna, "NucleotideSequence does not keep the letters it is given", check="nucleotide letters", expected=dna, got=str(s), why=WHY)
    got, want = str(s.complement()), str(Seq(dna).complement())
    harness.check(got == want, "complement() differs from Biopython", check="complement", expected=want, got=got, why=WHY)
    harness.check(str(s.reverse().complement()) == str(Seq(dna).reverse_complement()), "The reverse complement differs from Biopython", check="reverse complement",
                  expected=str(Seq(dna).reverse_complement()), got=str(s.reverse().complement()), why=WHY)
    harness.check(str(s) == dna, "complement() or reverse() changes the sequence it is called on", check="reverse leaves the input alone", expected=dna, got=str(s), why=WHY)
    harness.check(s.is_valid(), "A valid sequence is reported as not valid", check="is_valid", got=False, why=WHY)


def protein(p):
    text = btgen.letters(p, p.pick([btgen.PROT, btgen.PROT_ALL]), 0, 40)
    mono = harness.setting("monoisotopic", p.bool(), False)
    harness.note("sequence", text)
    harness.code(f"protein = seq.ProteinSequence({text!r})", "print(protein)", imports=IMPORTS)
    s = seq.ProteinSequence(text)
    harness.check(str(s) == text, "ProteinSequence does not keep the letters it is given", check="protein letters", expected=text, got=str(s), why=WHY)
    if text and not set(text) - set(btgen.PROT):
        harness.code(f"print(protein.get_molecular_weight(monoisotopic={mono}))")
        got, want = float(s.get_molecular_weight(monoisotopic=mono)), float(molecular_weight(text, "protein", monoisotopic=mono))
        harness.check(abs(got - want) < 0.02 * len(text) + 0.05, "get_molecular_weight differs from Biopython", check=f"molecular weight (monoisotopic={mono})", expected=want, got=got, why=WHY)
    got = str(s.remove_stops())
    harness.check(got == text.replace("*", ""), "remove_stops() removes the wrong symbols", check="remove stops", expected=text.replace("*", ""), got=got, why=WHY)
    three = [AA3[c] for c in text]
    harness.code(f"print(seq.ProteinSequence({three!r}))")
    got = str(seq.ProteinSequence(three))
    harness.check(got == text, "A protein built from three-letter codes has the wrong letters", check="three-letter codes", expected=text, got=got, why=WHY)
    for c in set(text):
        got = seq.ProteinSequence.convert_letter_1to3(c)
        harness.check(got == AA3[c] and seq.ProteinSequence.convert_letter_3to1(got) == c, "convert_letter_1to3 and convert_letter_3to1 disagree", check="letter conversion",
                      expected=AA3[c], got=got, why=WHY, priority=harness.MID)


def text_like(p):
    """Sequence as a mutable string: the same edits on a list of letters must give the same letters."""
    kind = p.int(0, 2)
    if kind == 2:
        size = p.pick([2, 10, 255, 256, 257, 300])
        alph = seq.Alphabet([f"s{i}" for i in range(size)])
        symbols = [f"s{p.pick([0, 1, size - 1, p.int(0, size - 1)])}" for _ in range(p.int(0, 20))]
        make, src = (lambda x: seq.GeneralSequence(alph, x)), f"seq.GeneralSequence(seq.Alphabet([f's{{i}}' for i in range({size})]), {symbols!r})"
    else:
        pool, cls = (btgen.NUC, seq.NucleotideSequence) if kind == 0 else (btgen.PROT, seq.ProteinSequence)
        symbols = list(btgen.letters(p, pool, 0, 20))
        make, src = cls, f"seq.{cls.__name__}({''.join(symbols)!r})"
        alph = make("").alphabet
    harness.note("symbols", symbols)
    harness.code(f"s = {src}", imports=IMPORTS)
    s, model = make(symbols), list(symbols)
    for _ in range(p.int(1, 5)):
        op, n = p.int(0, 6), len(model)
        lo, hi, step = p.int(-n - 1, n + 1), p.int(-n - 1, n + 1), p.pick([None, 1, 2, -1])
        if op == 0:
            harness.code(f"s = s[{lo}:{hi}:{step}]")
            s, model = s[lo:hi:step], model[lo:hi:step]
        elif op == 1:
            harness.code("s = s.reverse()")
            s, model = s.reverse(), model[::-1]
        elif op == 2:
            harness.code("s = s + s")
            s, model = s + s, model + model
        elif op == 3 and n:
            i, x = p.int(-n, n - 1), p.pick(model)
            harness.code(f"s[{i}] = {x!r}")
            s[i] = x
            model[i] = x
        elif op == 4 and n:
            mask = np.array([p.bool() for _ in range(n)])
            harness.code(f"s = s[np.array({mask.tolist()})]")
            s, model = s[mask], [x for x, m in zip(model, mask) if m]
        elif op == 5 and n:
            index = [p.int(-n, n - 1) for _ in range(p.int(1, 5))]
            harness.code(f"s = s[np.array({index})]")
            s, model = s[np.array(index)], [model[i] for i in index]
        elif op == 6 and n:
            part = model[lo:hi]
            harness.code(f"s[{lo}:{hi}] = {part[::-1]!r}")
            s[lo:hi] = make(part[::-1]) if p.bool() else part[::-1]
            model[lo:hi] = part[::-1]
        got = [str(x) for x in s]
        harness.check(got == model and len(s) == len(model), "An edit of a Sequence gives other symbols than the same edit of a list", check=f"sequence edit {op}", expected=model, got=got, why=WHY)
    counts = {str(k): int(v) for k, v in s.get_symbol_frequency().items() if v}
    want = {x: model.count(x) for x in set(model)}
    harness.check(counts == want, "get_symbol_frequency counts the wrong symbols", check="symbol frequency", expected=want, got=counts, why=WHY)
    harness.check(s == make(model) and [alph.decode(int(c)) for c in s.code] == model, "The codes of a sequence do not decode to its symbols", check="codes", expected=model,
                  got=[alph.decode(int(c)) for c in s.code], why=WHY)
    t = s.copy()
    harness.check(t == s and (len(s) == 0 or t[:-1] != s), "Sequence equality is wrong", check="equality", why=WHY)


def alphabets(p):
    a = list(dict.fromkeys(p.pick("ABCDEFGH") for _ in range(p.int(1, 8))))
    b = list(dict.fromkeys(a[: p.int(0, len(a))] + [p.pick("ABCDEFGHIJKL") for _ in range(p.int(0, 8))])) or ["A"]
    make = seq.LetterAlphabet if p.bool() else seq.Alphabet
    harness.note("alphabets", (a, b))
    harness.code(f"a, b = seq.{make.__name__}({a!r}), seq.{make.__name__}({b!r})", "print(a.extends(b), b.extends(a), seq.common_alphabet([a, b]))", imports=IMPORTS)
    x, y = make(a), make(b)
    for one, two, s, t in ((x, y, a, b), (y, x, b, a)):
        want = s[: len(t)] == t
        harness.check(one.extends(two) == want, "Alphabet.extends is wrong", check="extends", expected=want, got=one.extends(two), why=WHY)
    common = seq.common_alphabet([x, y])
    want = a if a[: len(b)] == b else b if b[: len(a)] == a else None
    got = None if common is None else [str(c) for c in common.get_symbols()]
    harness.check(got == want, "common_alphabet gives the wrong alphabet", check="common alphabet", expected=want, got=got, why=WHY)
    shared = [c for c in a if c in b]
    if set(a) <= set(b):
        text = [p.pick(shared) for _ in range(p.int(0, 10))]
        mapper = seq.AlphabetMapper(x, y)
        harness.code(f"print(b.decode_multiple(seq.AlphabetMapper(a, b)[a.encode_multiple({text!r})]))")
        got = [str(c) for c in y.decode_multiple(mapper[x.encode_multiple(text)])]
        harness.check(got == text, "AlphabetMapper changes symbols", check="alphabet mapper", expected=text, got=got, why=WHY)
    outside = p.pick("ABCDEFGHIJKLa?")
    if outside not in a:
        harness.code(f"print(a.encode({outside!r}))  # not in the alphabet")
        for call in (lambda: x.encode(outside), lambda: x.encode_multiple([outside]), lambda: x.decode(len(a)), lambda: x.decode_multiple(np.array([len(a)], dtype=np.uint8))):
            try:
                value = call()
            except seq.AlphabetError:
                continue
            harness.check(False, "An alphabet accepts a symbol or code that it does not have", check="unknown symbols are refused", expected="AlphabetError", got=value, why=WHY)
    s = seq.GeneralSequence(x, [p.pick(a) for _ in range(p.int(1, 8))])
    pos = seq.PositionalSequence(s)
    harness.check([str(c) for c in pos.reconstruct()] == [str(c) for c in s], "PositionalSequence.reconstruct does not give the original sequence", check="positional sequence", expected=str(s),
                  got=str(pos.reconstruct()), why=WHY)


def search(p):
    pool, cls = (btgen.NUC, seq.NucleotideSequence) if p.bool() else (btgen.PROT, seq.ProteinSequence)
    text = btgen.letters(p, pool, 1, 40)
    i = p.int(0, len(text) - 1)
    query = text[i: i + p.int(1, 5)] if p.int(0, 3) else btgen.letters(p, pool, 1, 4)
    harness.note("sequence and query", (text, query))
    harness.code(f"s = seq.{cls.__name__}({text!r})", f"print(seq.find_subsequence(s, seq.{cls.__name__}({query!r})), seq.find_symbol(s, {query[0]!r}))", imports=IMPORTS)
    s = cls(text)
    want = [j for j in range(len(text) - len(query) + 1) if text.startswith(query, j)]
    if len(query) <= len(text):
        got = np.asarray(seq.find_subsequence(s, cls(query))).tolist()
        harness.check(got == want, "find_subsequence gives the wrong positions", check="find_subsequence", expected=want, got=got, why=WHY)
    c = query[0]
    where = [j for j, x in enumerate(text) if x == c]
    got = (np.asarray(seq.find_symbol(s, c)).tolist(), int(seq.find_symbol_first(s, c)), int(seq.find_symbol_last(s, c)))
    harness.check(got == (where, text.find(c), text.rfind(c)), "find_symbol gives the wrong positions", check="find_symbol", expected=(where, text.find(c), text.rfind(c)), got=got, why=WHY)


ESTIMATORS: dict = {}


def tables(p):
    """Codon tables as objects, and E-values from sampled alignment scores."""
    import biotite.sequence.align as align

    if p.bool():
        code = p.pick(CODES)
        table = seq.CodonTable.load(code)
        reference = BioCodons.unambiguous_dna_by_id[code]
        plain = dict({stop: "*" for stop in reference.stop_codons}, **reference.forward_table)  # a codon with two meanings counts as its amino acid, as in Biotite
        harness.note("codon table", code)
        harness.code(f"table = seq.CodonTable.load({code})", "print(table)", imports=IMPORTS)
        why = "A codon table decides every translated protein. One wrong entry changes each protein that uses the codon."
        codon = "".join(p.pick("ACGT") for _ in range(3))
        harness.check(table[codon] == plain[codon], "A codon table gives another amino acid for a codon than the NCBI table", check="codon lookup", expected=plain[codon], got=table[codon], why=why)
        amino = p.pick("ACDEFGHIKLMNPQRSTVWY*")
        want = sorted(c for c, a in plain.items() if a == amino)
        harness.check(sorted(table[amino]) == want, "A codon table lists other codons for an amino acid than the NCBI table", check="codons of an amino acid", expected=want,
                      got=sorted(table[amino]), why=why)
        codes = table[seq.NucleotideSequence(codon).code]
        harness.check(seq.ProteinSequence.alphabet_ambiguous.decode(codes) == plain[codon], "A codon given as symbol codes gives another amino acid than the codon as text", check="codon lookup by code",
                      expected=plain[codon], got=seq.ProteinSequence.alphabet_ambiguous.decode(codes), why=why)
        import re

        found = re.findall(r"([ACGT]{3}) (\S)( i)?", str(table))
        cells = {c: a for c, a, _ in found}
        harness.check(len(found) == 64 and cells == plain, "The printed codon table differs from the table itself", check="printed codon table", expected=64, got=len(found), why=why)
        marked = sorted(c for c, _, start in found if start)
        harness.check(marked == sorted(table.start_codons()), "The printed codon table marks other start codons than the table has", check="printed start codons",
                      expected=sorted(table.start_codons()), got=marked, why=why)
        new_amino = p.pick("ACDEFGHIKLMNPQRSTVWY")
        changed = table.with_codon_mappings({codon: new_amino})
        harness.check(changed[codon] == new_amino and table[codon] == plain[codon], "with_codon_mappings does not set the codon, or changes the table that it copies",
                      check="changed codon mapping", expected=(new_amino, plain[codon]), got=(changed[codon], table[codon]), why=why)
        harness.check((changed == table) == (new_amino == plain[codon]) and (changed != table) == (new_amino != plain[codon]), "Two codon tables compare equal although one codon differs",
                      check="codon tables compare", why=why)
        other = [c for c in plain if c != codon][p.int(0, 62)]
        harness.check(changed[other] == plain[other], "with_codon_mappings changes a codon that was not given", check="other codons unchanged", expected=plain[other], got=changed[other], why=why)
        starts = sorted({"".join(p.pick("ACGT") for _ in range(3)) for _ in range(p.int(1, 3))})
        restarted = table.with_start_codons(starts)
        harness.check(sorted(restarted.start_codons()) == starts and all(restarted.is_start_codon(seq.NucleotideSequence(c).code) for c in starts),
                      "with_start_codons does not set the start codons", check="changed start codons", expected=starts, got=sorted(restarted.start_codons()), why=why)
        names = seq.CodonTable.table_names()
        name = names[p.int(0, len(names) - 1)]
        by_name = seq.CodonTable.load(name)
        harness.check(any(by_name == seq.CodonTable.load(c) for c in range(1, 34) if _loads(c)), "A codon table loaded by name equals no table loaded by number", check="tables by name",
                      got=name, why=why)
        return
    protein = p.bool()
    penalty = p.pick([-8, -12, (-10, -1), (-12, -2)])
    key = (protein, penalty)
    if key not in ESTIMATORS:
        alphabet = seq.ProteinSequence.alphabet_ambiguous if protein else seq.NucleotideSequence.alphabet_unambiguous
        matrix = align.SubstitutionMatrix.std_protein_matrix() if protein else align.SubstitutionMatrix.std_nucleotide_matrix()
        background = np.ones(len(alphabet)) if not protein else np.array([1.0 if i < 20 else 0.0 for i in range(len(alphabet))])
        ESTIMATORS[key] = align.EValueEstimator.from_samples(alphabet, matrix, penalty, background, sample_length=120, sample_size=120, rng=np.random.default_rng(0))
    estimator = ESTIMATORS[key]
    score, more = p.int(1, 200), p.int(1, 50)
    length1, length2 = p.int(10, 1000), p.int(10, 10**6)
    harness.note("e-value", dict(protein=protein, gap_penalty=penalty, score=score, lengths=(length1, length2)))
    harness.code("import biotite.sequence.align as align", "estimator = align.EValueEstimator.from_samples(alphabet, matrix, gap_penalty, background, 120, 120, np.random.default_rng(0))",
                 f"print(estimator.log_evalue({score}, {length1}, {length2}))", imports=IMPORTS)
    why = "The E-value decides which database hits are reported. A value that grows with the score would rank noise above real hits."
    harness.check(estimator.lam > 0 and estimator.k > 0, "The estimated E-value parameters are not positive", check="e-value parameters", expected="> 0", got=(estimator.lam, estimator.k), why=why)
    one = estimator.log_evalue(score, length1, length2)
    want = (np.log(estimator.k * length1 * length2) - estimator.lam * score) / np.log(10)
    harness.check(np.isclose(one, want, rtol=1e-6, atol=1e-6), "log_evalue differs from the Karlin-Altschul formula with its own parameters", check="e-value formula", expected=want, got=one, why=why)
    harness.check(estimator.log_evalue(score + more, length1, length2) < one, "A higher alignment score gives a higher E-value", check="e-value falls with the score", why=why)
    harness.check(estimator.log_evalue(score, length1, length2 * 2) > one, "A larger database gives a lower E-value", check="e-value grows with the database", why=why)
    many = estimator.log_evalue(np.array([score, score + more]), length1, np.array([length2, length2]))
    harness.check(np.allclose(many, [one, estimator.log_evalue(score + more, length1, length2)]), "log_evalue of an array differs from its values one by one", check="e-value of arrays",
                  expected=one, got=many.tolist(), why=why)


def _loads(code):
    try:
        seq.CodonTable.load(code)
    except ValueError:
        return False
    return True


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: btgen.mode_seeds(7))
