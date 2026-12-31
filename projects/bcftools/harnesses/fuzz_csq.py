#!/usr/bin/env python3
"""Fuzz ``bcftools csq``: what the variants of a chromosome copy change in a protein, vs a translation of the changed gene.

A gene with one to four exons lies on either strand. The harness puts the variants of each copy into the gene, joins the exons and
translates them. The changes that bcftools reports must turn the normal protein into this one.
"""

import re

import bcfgen as bg

from biofuzz import harness

SCRIPT = '''def protein(text, normal, length):
    """The protein that the reported changes make of the normal one, up to the stop codon."""
    changes = {re.sub("[^0-9]", "", x.split(">")[0]): x for line in text.replace(",", "\\n").split() for x in line.split("|")[5:6] if ">" in x}
    out, at = "", 0
    for place, change in sorted((int(k) - 1, x) for k, x in changes.items()):
        before, after = [x.lstrip("0123456789") for x in change.split(">")]
        out += normal[at:place] + after
        at = place + len(before)
        if "*" in after:
            break
    else:
        out += normal[at:]
    return re.sub("[*].*", "*", out)[:length]
'''
MODES = ["substitutions", "indels", "local", "sites"]
CODES = {1: "standard", 2: "vertebrate mitochondrial"}
WHY = "The protein change decides whether a variant counts as harmful. A wrong one misleads a diagnosis."
_BASES = "TCAG"
_AMINO = {1: "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
          2: "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNKKSS**VVVVAAAADDEEGGGG"}
TABLES = {code: {a + b + c: text[16 * i + 4 * j + k] for i, a in enumerate(_BASES) for j, b in enumerate(_BASES) for k, c in enumerate(_BASES)}
          for code, text in _AMINO.items()}


def translate(dna: str, code: int) -> str:
    return "".join(TABLES[code][dna[i:i + 3]] for i in range(0, len(dna) - 2, 3))


class Gene:
    def __init__(self, rng, code: int, exons: int, strand: str):
        self.code, self.strand = code, strand
        codons = [c for c, a in TABLES[code].items() if a != "*"]
        stop = rng.choice([c for c, a in TABLES[code].items() if a == "*"])
        coding = "ATG" + "".join(rng.choice(codons) for _ in range(rng.randint(14, 40))) + stop
        cuts = sorted(rng.sample(range(12, len(coding) - 12), exons - 1)) if exons > 1 else []
        cuts = [c for i, c in enumerate(cuts) if i == 0 or c - cuts[i - 1] >= 12]
        pieces = [coding[a:b] for a, b in zip([0, *cuts], [*cuts, len(coding)])]
        draw = lambda n: "".join(rng.choice("ACGT") for _ in range(n))  # noqa: E731
        self.coding, self.exons = coding, []
        text = draw(rng.randint(40, 60))
        for i, piece in enumerate(pieces):
            if i:
                text += "GT" + draw(rng.randint(30, 50)) + "AG"
            self.exons.append((len(text), len(text) + len(piece)))  # from 0, half open
            text += piece
        text += draw(rng.randint(40, 60))
        if strand == "-":
            text = bg.reverse_complement(text)
            self.exons = [(len(text) - b, len(text) - a) for a, b in reversed(self.exons)]
        self.seq = text

    def gff(self) -> str:
        first, last = self.exons[0][0] - 20, self.exons[-1][1] + 20
        row = lambda kind, a, b, phase, more: f"chr1\tensembl\t{kind}\t{a + 1}\t{b}\t.\t{self.strand}\t{phase}\t{more}\n"  # noqa: E731
        out = row("gene", first, last, ".", "ID=gene:G1;biotype=protein_coding;Name=GENE")
        out += row("mRNA", first, last, ".", "ID=transcript:T1;Parent=gene:G1;biotype=protein_coding")
        ends = {self.exons[0][0]: first, self.exons[-1][1]: last}
        five, three = ("five_prime_UTR", "three_prime_UTR") if self.strand == "+" else ("three_prime_UTR", "five_prime_UTR")
        out += row(five, first, self.exons[0][0], ".", "Parent=transcript:T1")
        done, phases = 0, {}
        for e in self.exons if self.strand == "+" else reversed(self.exons):
            phases[e] = (3 - done % 3) % 3
            done += e[1] - e[0]
        for e in self.exons:
            out += row("exon", ends.get(e[0], e[0]), ends.get(e[1], e[1]), ".", "Parent=transcript:T1")
            out += row("CDS", *e, phases[e], "Parent=transcript:T1")
        return out + row(three, self.exons[-1][1], last, ".", "Parent=transcript:T1")

    def spliced(self, changes) -> str:
        """The coding DNA after the changes, on the strand of the gene."""
        text = "".join(bg.apply(self.seq[a:b], [(pos - a, r, x) for pos, r, x in changes if a < pos <= b]) for a, b in self.exons)
        return text if self.strand == "+" else bg.reverse_complement(text)


def changes_of(texts: list[str]) -> list[tuple[int, str, str]]:
    """(place in the protein, letters before, letters after) of each reported change."""
    out = set()
    for text in texts:
        f = text.split("|")
        if text in (".", "") or text.startswith("@") or len(f) < 6 or not f[5]:
            continue
        before, _, after = f[5].partition(">")
        a, b = re.match(r"(\d+)(\D+)", before), re.match(r"(\d+)(\D*)", after) if after else None
        out.add((int(a[1]), a[2], b[2] if b else a[2]))
    return sorted(out)


def until_stop(protein: str) -> str:
    return protein.split("*")[0] + "*" if "*" in protein else protein


def draw_variants(rng, gene: Gene, kinds, count: int, edge: int) -> list[bg.Record]:
    """Variants inside the exons that do not overlap. ``edge`` bases at the ends of an exon stay free of them."""
    out = []
    for a, b in gene.exons:
        pos = a + 1 + edge + rng.choice([0, 1, 2, rng.randint(0, 9)])
        while pos <= b - edge:
            kind = rng.choice(kinds)
            ref, alt = bg.allele(rng, gene.seq, pos, kind, 6)
            if pos + len(ref) - 1 > b - edge:
                break
            out.append(bg.Record("chr1", pos, f"v{len(out) + 1}", ref, [alt]))
            pos += len(ref) + rng.choice([0, 0, 1, 2, rng.randint(0, 25)] if kinds == ["snp"] else [1, 2, rng.randint(1, 25)])
    keep = sorted(rng.sample(range(len(out)), min(count, len(out))))
    return [out[i] for i in keep]


def test_one_input(data: bytes) -> None:
    if not bg.installed():
        return
    p, rng = bg.start(data[:-1])
    mode = MODES[data[-1] % len(MODES)] if data else MODES[0]
    code = harness.setting("--genetic-code", p.pick([1, 1, 2]), 1)
    gene = Gene(rng, code, p.int(1, 4), p.pick("+-"))
    kinds = p.pick([["del", "ins"], ["snp", "del", "ins"]]) if mode == "indels" else ["snp"]
    v = bg.Variants({"chr1": len(gene.seq)}, ["S1", "S2"][:p.int(1, 2)], draw_variants(rng, gene, kinds, p.int(1, 6), 8 if mode == "indels" else 0))
    if mode == "indels":
        # the start and stop codons have rules of their own
        low, high = (gene.exons[0][0] + 6, gene.exons[-1][1] - 6)
        v.records = [r for r in v.records if low < r.pos and r.end < high]
    else:
        # two variants in the start or stop codon also have rules of their own
        for low, high in ((gene.exons[0][0], gene.exons[0][0] + 3), (gene.exons[-1][1] - 3, gene.exons[-1][1])):
            for r in [r for r in v.records if low < r.pos <= high][1:]:
                v.records.remove(r)
    if not v.records:
        return
    v.format["GT"] = bg.FORMAT["GT"]
    bg.add_genotypes(rng, v.records, len(v.samples), phased=1.0)
    harness.note("mode", mode)
    harness.note("gene", f"{len(gene.exons)} exons on the {gene.strand} strand, {len(gene.coding) // 3} codons")
    harness.note("variants", v.text().split("#CHROM", 1)[1])
    harness.feature("csq", mode, len(gene.exons), gene.strand, code, min(len(v.records), 4))
    with bg.Folder() as folder:
        folder.fasta("ref.fa", {"chr1": gene.seq})
        folder.write("genes.gff", gene.gff())
        folder.write("in.vcf", v.text())
        options = ["-p", "a", *(["-C", code] if code != 1 else []), *(["-l"] if mode == "local" else []), *(["-n", "64"] if mode == "sites" else [])]
        if folder.run("csq", "--no-version", "-f", "ref.fa", "-g", "genes.gff", *options, "-o", "out.vcf", "in.vcf") is None:
            return
        normal = translate(gene.coding, code)
        for i, sample in enumerate(v.samples):
            for copy in (0, 1):
                text = folder.run("query", "-s", sample, "-f", f"[%TBCSQ{{{copy}}}\\n]", "out.vcf")
                show = "sorted(set(done.stdout.replace(',', '\\n').split()))"
                reported = changes_of([x for line in text.splitlines() for x in line.split(",")])
                changes = [(r.pos, r.ref, r.alts[0]) for r in v.records if bg.genotype(r.samples[i]["GT"])[copy]]
                about = f"in copy {copy + 1} of {sample}"
                if mode == "local":
                    # each variant on its own
                    want = set()
                    for one in changes:
                        want.update(codons(normal, translate(gene.spliced([one]), code), gene, [one]))
                    want = sorted(want)
                elif mode != "indels":
                    want = codons(normal, translate(gene.spliced(changes), code), gene, changes)
                if mode != "indels":
                    if (1, "M", "M") in reported:
                        reported.remove((1, "M", "M"))  # a start codon that still starts, which some reports name
                    folder.check(want == reported, f"bcftools csq reports the wrong protein changes {about}", check=f"csq: {'local ' if mode == 'local' else ''}substitutions",
                                 expected=want, got=reported, why=WHY, show=show)
                    continue
                ends = [pos + len(before) for pos, before, _ in reported]
                if any(end > pos for end, (pos, _, _) in zip(ends, reported[1:])):
                    continue  # two changes that share a codon: each report counts it, so they cannot be put together
                protein = until_stop(translate(gene.spliced(changes), code))
                built, at = "", 0
                for pos, before, after in reported:
                    if normal[pos - 1:pos - 1 + len(before)] != before:
                        built = f"impossible change {pos}{before}>{after} of {normal} in {reported}"
                        break
                    built += normal[at:pos - 1] + after
                    at = pos - 1 + len(before)
                    if "*" in after:
                        break
                else:
                    built += normal[at:]
                shift = sum(len(x) - len(r) for _, r, x in changes) % 3 != 0
                built, whole = built if built.startswith("impossible") else until_stop(built), protein
                if shift and "*" not in protein:
                    built, whole = built[:len(protein)], protein[:len(built)]  # no stop codon before the end of the gene
                # a deletion in a repeat, written at a later place than the leftmost one (bcftools norm moves it there)
                late = any(len(r) > len(x) and r[-1] == x[-1] for _, r, x in changes)
                if built != whole:
                    folder.steps += ["import re", SCRIPT]
                    show = f"protein(done.stdout, {normal!r}, {len(built)})"
                folder.check(built == whole, f"The protein changes of bcftools csq do not give the protein {about}",
                             check="csq: deletion that is not left-aligned" if late else "csq: insertions and deletions",
                             expected=whole, got=built, why=WHY, show=show)


def codons(normal: str, new: str, gene: Gene, changes) -> list[tuple[int, str, str]]:
    """The amino acids whose codon has a substitution: (place, before, after)."""
    places = [i for a, b in gene.exons for i in range(a, b)]
    if gene.strand == "-":
        places.reverse()
    hit = sorted({places.index(pos - 1) // 3 for pos, _, _ in changes})
    return [(k + 1, normal[k], new[k]) for k in hit if k or new[0] != "M"]  # a start codon that still starts has no change to report


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: [x + bytes([m]) for m in range(len(MODES)) for x in harness.mode_seeds(1, per=3)])
