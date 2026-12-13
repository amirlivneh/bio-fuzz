#!/usr/bin/env python3
"""Fuzz how Boltz reads a prediction request (YAML, FASTA or the schema dictionary).

Each input builds a valid request: one to four entities (protein, DNA, RNA, a ligand given as SMILES
or as a component code), each with one to three chain ids written as a string, a list, or split over
several entries; modified residues, cyclic polymers, bond, pocket and contact constraints; for
Boltz-1 or Boltz-2. It then checks the parsed structure:

1. The chain table has one chain per id, in the documented order, with the right molecule type,
   entity, copy number and residue count.
2. Chains, residues and atoms tile the tables without gaps or overlaps, and every residue is the one
   the sequence letter (or the modification) names.
3. Copies of one entity are identical; bonds stay inside the tables.
4. Constraints point at the atoms and residues the request named.
5. The same request written another way (a YAML file, a FASTA file, ids as a list or as separate
   entries, entities in another order, Boltz-1 vs Boltz-2) gives the same chains.

The component dictionary is a small subset of Boltz's ``mols.tar`` (see ``project.yaml``).
"""

import copy
import os
import tempfile
from pathlib import Path

from biofuzz import harness

with harness.instrumented_imports("boltz"):
    from boltz.data import const
    from boltz.data.mol import load_canonicals
    from boltz.data.parse.fasta import parse_fasta
    from boltz.data.parse.schema import parse_boltz_schema
    from boltz.data.parse.yaml import parse_yaml

import yaml  # noqa: E402

MOLS = Path(os.environ.get("BIOFUZZ_BOLTZ_MOLS") or Path.home() / ".cache" / "biofuzz" / "boltz-mols")
if not (MOLS / "ALA.pkl").exists():
    raise SystemExit(f"Boltz molecules not found in {MOLS}: run the install commands of projects/boltz/project.yaml")
CCD = load_canonicals(str(MOLS))

LETTERS = {"protein": "ARNDCEQGHILKMFPSTWYV", "dna": "ACGT", "rna": "ACGU"}
TOKENS = {"protein": const.prot_letter_to_token, "dna": const.dna_letter_to_token, "rna": const.rna_letter_to_token}
MODS = ["SEP", "TPO", "PTR", "HYP"]  # not MSE: Boltz reads selenomethionine as MET on purpose
LIGAND_CODES = ["ATP", "ADP", "SAH", "NAG", "MG", "ZN", "HEM"]
SMILES = ["CCO", "c1ccccc1", "CC(=O)O", "C[C@H](N)C(=O)O", "O=C(O)c1ccccc1O", "CN1C=NC2=C1C(=O)N(C)C(=O)N2C", "[Na+]",
          "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "N#Cc1ccccc1", "C1CCOC1", "FC(F)(F)c1ccccc1", "CS(=O)C"]
CHAIN_IDS = ["A", "B", "C", "D", "E", "F", "G", "H", "L", "X", "AA", "b", "Z9", "1", "chn"]
WHY = ("This table is what the model is run on. A chain, residue or atom in the wrong place gives a "
       "prediction for a different molecule than the user asked for, with no error.")


def parse(schema, boltz2):
    return parse_boltz_schema("fuzz", copy.deepcopy(schema), CCD, MOLS, boltz2)


def atom_names(structure):
    names = structure.atoms["name"]
    if names.dtype.kind == "U":
        return [str(n) for n in names]
    return ["".join(chr(int(c) + 32) for c in n if c != 0) for n in names]


def chain_view(target):
    """Per chain name: (molecule type, residue names, atom names per residue)."""
    s, names, out = target.structure, atom_names(target.structure), {}
    for c in s.chains:
        res = s.residues[c["res_idx"]:c["res_idx"] + c["res_num"]]
        # SMILES ligands are named LIG1, LIG2, ... in the order they are listed; the number is not compared
        out[str(c["name"])] = (int(c["mol_type"]), ["LIG" if str(r["name"]).startswith("LIG") else str(r["name"]) for r in res],
                               [names[r["atom_idx"]:r["atom_idx"] + r["atom_num"]] for r in res])
    return out


def bond_pairs(structure):
    return sorted((int(b["atom_1"]), int(b["atom_2"])) for b in structure.bonds)


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    boltz2 = harness.setting("boltz2", p.bool(), False)
    ids = list(CHAIN_IDS)
    entities, seen = [], set()
    for _ in range(p.int(1, 4)):
        kind = p.pick(["protein", "protein", "dna", "rna", "smiles", "ccd"])
        if kind in LETTERS:
            alphabet = LETTERS[kind] + ("X" if p.int(0, 7) == 0 else "")
            seq = "".join(p.pick(alphabet) for _ in range(p.int(1, 10)))
        elif kind == "smiles":
            seq = p.pick(SMILES)
        else:
            seq = p.pick(LIGAND_CODES)
        key = ("ligand" if kind in ("smiles", "ccd") else kind, seq)
        if key in seen:  # the same molecule twice is one entity; copies are added through ids instead
            continue
        seen.add(key)
        names = [ids.pop(p.int(0, len(ids) - 1)) for _ in range(p.pick([1, 1, 2, 3]))]
        ent = {"kind": kind, "seq": seq, "ids": names, "mods": {}, "cyclic": False,
               "spelling": p.pick(["string", "list", "split"]) if len(names) > 1 else p.pick(["string", "list"])}
        if kind == "protein" and p.int(0, 3) == 0:
            for _ in range(p.int(1, 2)):
                ent["mods"][p.int(1, len(seq))] = p.pick(MODS)
        if kind in LETTERS and len(seq) >= 3 and p.int(0, 5) == 0:
            ent["cyclic"] = True
        entities.append(ent)
    harness.feature("entities", tuple(sorted(e["kind"] for e in entities)))

    def items(ent, split=None, with_optional=True):
        """The ``sequences`` entries of one entity in the chosen spelling."""
        spelling = split or ent["spelling"]
        groups = [[i] for i in ent["ids"]] if spelling == "split" else [ent["ids"]]
        out = []
        for g in groups:
            ident = g[0] if (len(g) == 1 and spelling != "list") else list(g)
            if ent["kind"] in LETTERS:
                body = {"id": ident, "sequence": ent["seq"]}
                if ent["kind"] == "protein":
                    body["msa"] = "empty"
                if ent["mods"]:
                    body["modifications"] = [{"position": k, "ccd": v} for k, v in sorted(ent["mods"].items())]
                if ent["cyclic"]:
                    body["cyclic"] = True
                out.append({ent["kind"]: body})
            else:
                out.append({"ligand": {"id": ident, ent["kind"]: ent["seq"]}})
        return out

    schema = {"version": 1, "sequences": [it for e in entities for it in items(e)]}
    harness.note("request", yaml.safe_dump(schema, sort_keys=False), limit=3000)
    harness.code(
        f"schema = {schema!r}",
        "mols = Path.home() / '.cache' / 'biofuzz' / 'boltz-mols'  # the folder Boltz unpacks mols.tar into",
        f"target = parse_boltz_schema('fuzz', schema, load_canonicals(str(mols)), mols, {boltz2})",
        "print(target.structure.chains)", "print(target.structure.residues)", "print(target.record.inference_options)",
        imports=["from pathlib import Path", "from boltz.data.mol import load_canonicals",
                 "from boltz.data.parse.schema import parse_boltz_schema"],
    )

    target = parse(schema, boltz2)
    s = target.structure
    names = atom_names(s)

    # 1. the chain table
    want = []
    for entity_id, e in enumerate(entities):
        mol = const.chain_type_ids[e["kind"].upper()] if e["kind"] in LETTERS else const.chain_type_ids["NONPOLYMER"]
        for sym, name in enumerate(e["ids"]):
            want.append((name, mol, entity_id, sym, len(e["seq"]) if e["kind"] in LETTERS else 1))
    got = [(str(c["name"]), int(c["mol_type"]), int(c["entity_id"]), int(c["sym_id"]), int(c["res_num"])) for c in s.chains]
    harness.check(got == want, "The chain table does not match the request: a chain is missing, renamed, of the wrong "
                  "type, or has the wrong entity, copy number or length",
                  check="chain table", expected=want, got=got, why=WHY)
    got = [int(c["asym_id"]) for c in s.chains]
    harness.check(got == list(range(len(want))), "Chain numbers (asym_id) are not 0, 1, 2, ...", check="asym ids",
                  expected=list(range(len(want))), got=got, priority=harness.MID)

    # 2. chains, residues and atoms tile the tables; residues are the ones the sequence names
    atom_at, res_at = 0, 0
    for c, (cname, _, entity_id, _, _) in zip(s.chains, want):
        e = entities[entity_id]
        harness.check(int(c["res_idx"]) == res_at and int(c["atom_idx"]) == atom_at,
                      f"Chain {cname} does not start where the previous chain ends",
                      check="chains contiguous", expected=(res_at, atom_at), got=(int(c["res_idx"]), int(c["atom_idx"])), why=WHY)
        chain_atoms = 0
        for k, r in enumerate(s.residues[res_at:res_at + int(c["res_num"])]):
            harness.check(int(r["atom_idx"]) == atom_at + chain_atoms and int(r["atom_num"]) > 0 and int(r["res_idx"]) == k,
                          f"Residue {k + 1} of chain {cname} does not start where the previous residue ends",
                          check="residues contiguous", expected=(k, atom_at + chain_atoms),
                          got=(int(r["res_idx"]), int(r["atom_idx"])), why=WHY)
            lo, hi = int(r["atom_idx"]), int(r["atom_idx"]) + int(r["atom_num"])
            harness.check(lo <= int(r["atom_center"]) < hi and lo <= int(r["atom_disto"]) < hi,
                          f"The centre atom of residue {k + 1} of chain {cname} lies outside the residue",
                          check="centre atom inside residue", expected=f"between {lo} and {hi - 1}",
                          got=(int(r["atom_center"]), int(r["atom_disto"])),
                          why="The centre atom is the residue's position in the model; outside the residue it is "
                              "an atom of a neighbouring residue.")
            if e["kind"] in LETTERS:
                token = e["mods"].get(k + 1) or TOKENS[e["kind"]].get(e["seq"][k], const.unk_token[e["kind"].upper()])
                harness.check(str(r["name"]) == token,
                              f"Residue {k + 1} of chain {cname} is not the one the sequence names",
                              check="residue names", expected=token, got=str(r["name"]), why=WHY)
                if k + 1 not in e["mods"]:
                    harness.check(int(r["res_type"]) == const.token_ids[token],
                                  f"Residue {k + 1} of chain {cname} has the type of another residue",
                                  check="residue types", expected=const.token_ids[token], got=int(r["res_type"]), why=WHY)
            chain_atoms += int(r["atom_num"])
        harness.check(chain_atoms == int(c["atom_num"]), f"Chain {cname}'s atom count is not the sum of its residues",
                      check="chain atom count", expected=chain_atoms, got=int(c["atom_num"]), why=WHY)
        atom_at += chain_atoms
        res_at += int(c["res_num"])
    harness.check(atom_at == len(s.atoms) and res_at == len(s.residues), "The tables hold atoms or residues that no chain owns",
                  check="tables fully owned", expected=(len(s.atoms), len(s.residues)), got=(atom_at, res_at), why=WHY)

    # 3. copies are identical; bonds stay inside the tables
    view = chain_view(target)
    for e in entities:
        for other in e["ids"][1:]:
            harness.check(view[other] == view[e["ids"][0]], f"Chains {e['ids'][0]} and {other} are copies of one molecule "
                          "but were built differently", check="copies identical", expected=view[e["ids"][0]][1],
                          got=view[other][1], why=WHY)
    pairs = bond_pairs(s)
    harness.check(all(0 <= a < len(s.atoms) and 0 <= b < len(s.atoms) and a != b for a, b in pairs),
                  "A bond names an atom outside the atom table, or joins an atom to itself", check="bonds inside table",
                  expected=f"atom numbers below {len(s.atoms)}", got=[x for x in pairs if not (0 <= x[0] < len(s.atoms) and 0 <= x[1] < len(s.atoms) and x[0] != x[1])][:5])
    records = [(ci.chain_name, ci.mol_type, ci.entity_id, ci.num_residues) for ci in target.record.chains]
    harness.check(records == [(w[0], w[1], w[2], w[4]) for w in want], "The record's chain list disagrees with the structure",
                  check="record chains", expected=[(w[0], w[1], w[2], w[4]) for w in want], got=records, priority=harness.MID)

    # 4. constraints (tail draws)
    index = {w[0]: i for i, w in enumerate(want)}
    polymers = [(w[0], w[4]) for w in want if w[1] != const.chain_type_ids["NONPOLYMER"]]
    constraints, expect_bond, expect_pocket, expect_contact = [], None, None, None
    if polymers and p.int(0, 2) == 0:
        picks = []
        for _ in range(2):
            cname, n = p.pick(polymers)
            r = p.int(1, n)
            local = view[cname][2][r - 1]
            picks.append((cname, r, p.pick(local)))
        if picks[0] != picks[1]:
            constraints.append({"bond": {"atom1": list(picks[0]), "atom2": list(picks[1])}})
            expect_bond = picks
    if polymers and len(want) > 1 and p.int(0, 2) == 0:
        binder = p.pick([w[0] for w in want])
        contacts = []
        for _ in range(p.int(1, 3)):
            cname, n = p.pick(polymers)
            contacts.append([cname, p.int(1, n)])
        dist = harness.setting("pocket max_distance", p.pick([6.0, 4.0, 10.5]) if boltz2 else 6.0, 6.0)
        pocket = {"binder": binder, "contacts": contacts}
        if dist != 6.0:
            pocket["max_distance"] = dist
        constraints.append({"pocket": pocket})
        expect_pocket = (index[binder], [(index[c], r - 1) for c, r in contacts], dist, False)
    if boltz2 and polymers and p.int(0, 3) == 0:
        (c1, n1), (c2, n2) = p.pick(polymers), p.pick(polymers)
        r1, r2 = p.int(1, n1), p.int(1, n2)
        constraints.append({"contact": {"token1": [c1, r1], "token2": [c2, r2], "max_distance": 8.0}})
        expect_contact = ((index[c1], r1 - 1), (index[c2], r2 - 1), 8.0, False)
    if constraints:
        full = dict(schema, constraints=constraints)
        harness.note("constraints", constraints, limit=1500)
        harness.code(f"schema['constraints'] = {constraints!r}",
                     f"target = parse_boltz_schema('fuzz', schema, load_canonicals(str(mols)), mols, {boltz2})",
                     "print(target.structure.bonds[-1:], getattr(target.structure, 'connections', None))",
                     "print(target.record.inference_options)")
        t2 = parse(full, boltz2)
        opts = t2.record.inference_options
        why = ("Constraints tell the model which atoms are bonded or in contact. Attached to the wrong atom "
               "or residue, they steer the prediction toward a structure the user did not ask for.")
        if expect_bond:
            conn = t2.structure.bonds[-1] if boltz2 else (t2.structure.connections[-1] if len(t2.structure.connections) else None)
            n2 = atom_names(t2.structure)
            got = None
            if conn is not None:
                got = [(str(t2.structure.chains[int(conn[f"chain_{i}"])]["name"]),
                        int(conn[f"res_{i}"]) - int(t2.structure.chains[int(conn[f"chain_{i}"])]["res_idx"]) + 1
                        if int(conn[f"res_{i}"]) >= int(t2.structure.chains[int(conn[f"chain_{i}"])]["res_idx"]) and not boltz2
                        else int(conn[f"res_{i}"]) + 1, n2[int(conn[f"atom_{i}"])]) for i in (1, 2)]
            want_names = [(c, a) for c, _, a in expect_bond]
            harness.check(got is not None and [(g[0], g[2]) for g in got] == want_names,
                          "A bond constraint is attached to a different chain or atom than the request named",
                          check="bond constraint atoms", expected=expect_bond, got=got, why=why)
            if got is not None:
                for i, (cname, r, _) in enumerate(expect_bond):
                    c = t2.structure.chains[index[cname]]
                    res = t2.structure.residues[int(c["res_idx"]) + r - 1]
                    a = int(conn[f"atom_{i + 1}"])
                    harness.check(int(res["atom_idx"]) <= a < int(res["atom_idx"]) + int(res["atom_num"]),
                                  "A bond constraint is attached to an atom of a different residue than the request named",
                                  check="bond constraint residue", expected=f"an atom of residue {r} of chain {cname}",
                                  got=f"atom {a} ({n2[a]})", why=why)
        if expect_pocket:
            got = [(b, [tuple(int(v) for v in c) for c in cs], d, f) for b, cs, d, f in opts.pocket_constraints]
            harness.check(got == [expect_pocket], "A pocket constraint names different chains or residues than the request",
                          check="pocket constraint", expected=[expect_pocket], got=got, why=why)
        if expect_contact:
            got = [(tuple(int(v) for v in a), tuple(int(v) for v in b), d, f) for a, b, d, f in opts.contact_constraints]
            harness.check(got == [expect_contact], "A contact constraint names different chains or residues than the request",
                          check="contact constraint", expected=[expect_contact], got=got, why=why)
        harness.check(chain_view(t2) == view, "Adding constraints changed the chains, residues or atoms",
                      check="constraints leave structure alone", priority=harness.MID)

    # 5. the same request written another way
    why = "Two ways of writing the same request must give the same molecule; here the answer depends on the spelling."
    variant = p.pick(["yaml", "respell", "reverse", "version", "fasta"])
    harness.feature("variant", variant)
    if variant == "yaml":
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fuzz.yaml"
            path.write_text(yaml.safe_dump(schema, sort_keys=False))
            other = chain_view(parse_yaml(path, CCD, MOLS, boltz2))
        harness.check(other == view, "The YAML file gives a different structure from the same request passed as a dictionary",
                      check="YAML equals dictionary", expected=view, got=other, why=why)
    elif variant == "respell":
        alt = {"version": 1, "sequences": [it for e in entities for it in items(e, split=p.pick(["split", "list"]))]}
        harness.note("respelled request", yaml.safe_dump(alt, sort_keys=False), limit=3000)
        other = chain_view(parse(alt, boltz2))
        harness.check(other == view, "Writing chain ids as a list or as separate entries changes the structure",
                      check="id spelling", expected=view, got=other, why=why)
    elif variant == "reverse":
        alt = {"version": 1, "sequences": [it for e in reversed(entities) for it in items(e)]}
        other = chain_view(parse(alt, boltz2))
        harness.check(other == view, "Listing the molecules in another order changes how a chain is built",
                      check="entity order", expected=view, got=other, why=why)
    elif variant == "version":
        other = chain_view(parse(schema, not boltz2))
        harness.check(other == view, "Boltz-1 and Boltz-2 parsing disagree on the chains, residues or atom names",
                      check="Boltz-1 equals Boltz-2", expected=view, got=other, priority=harness.MID, why=why)
    elif not any(e["mods"] or e["cyclic"] for e in entities):
        lines = []
        for e in entities:
            for name in e["ids"]:
                lines.append(f">{name}|{e['kind']}" + ("|empty" if e["kind"] == "protein" else ""))
                lines.append(e["seq"])
        fasta = "\n".join(lines) + "\n"
        harness.note("fasta", fasta, limit=1500)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fuzz.fasta"
            path.write_text(fasta)
            other = chain_view(parse_fasta(path, CCD, MOLS, boltz2))
        harness.check(other == view, "The FASTA file gives a different structure from the same request in YAML",
                      check="FASTA equals YAML", expected=view, got=other, why=why)


if __name__ == "__main__":
    harness.run(test_one_input)
