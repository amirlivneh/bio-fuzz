#!/usr/bin/env python3
"""Fuzz BLAST+ databases: ``blastdbcmd`` must return what ``makeblastdb`` stored.

The sequences have the ambiguity letters of DNA or the rare letters of proteins, in runs of drawn length. Checked: all sequences, their
titles and lengths, one entry by its name, a range of it on either strand, several entries from a file, the line length of
FASTA output, and an alias database of a list of names.
"""

import random
import re

import blastgen as bg

from biofuzz import harness

DNA, PROTEIN = "ACGT", bg.AMINO
RARE = {DNA: "NRYSWKMBDHV", PROTEIN: "XBZUOJ*"}
ACTIONS = ["all", "entry", "range", "several", "fasta", "alias", "parts", "join", "taxa", "titles", "volumes"]
WHY = "A database is the only copy that later searches and extractions use. A changed sequence, name or range is a wrong result without a warning."


def test_one_input(data: bytes) -> None:
    if not bg.installed():
        return
    p = harness.Params(data)
    action = p.pick(ACTIONS)
    letters = p.pick([DNA, PROTEIN])
    rng = random.Random(p.int(0, 2**32 - 1))
    share, longest = p.pick([0.0, 0.01, 0.2]), p.pick([1, 3, 20, 300])
    records = {}
    for k in range(p.int(1, 8)):
        size, text = p.int(1, 1200), ""
        while len(text) < size:
            text += rng.choice(RARE[letters]) * rng.randint(1, longest) if rng.random() < share else rng.choice(letters)
        records[f"seq{k + 1}"] = text[:size]
    titles = {name: rng.choice(["", f"protein of species {k}", "a longer title; with [marks] = 5"]) for k, name in enumerate(records)}
    kind = "nucl" if letters == DNA else "prot"
    version = harness.setting("blastdb_version", p.pick([5, 4]), 5)
    harness.note("action", action)
    harness.note("sequences", {k: len(v) for k, v in records.items()})
    name = p.pick(list(records))
    start = p.int(1, len(records[name]))
    end = p.int(start, len(records[name]))
    minus = letters == DNA and p.bool()
    chosen = [n for n in records if p.bool()] or [name]
    width = p.pick([80, 1, 60, 1000])
    with bg.Folder() as folder:
        text = "".join(f">{n} {titles[n]}".rstrip() + f"\n{t}\n" for n, t in records.items())
        (folder.path / "input.fa").write_text(text)
        make = ["makeblastdb", "-in", "input.fa", "-dbtype", kind, "-parse_seqids", "-blastdb_version", version, "-out", "db"]
        if folder.run(*make) is None:
            return
        commands, base = [make], ["blastdbcmd", "-db", "db", "-dbtype", kind]
        if action == "all":
            get, want = [*base, "-entry", "all", "-outfmt", "%a %l %s"], [f"{n} {len(t)} {t}" for n, t in records.items()]
        elif action == "entry":
            get, want = [*base, "-entry", name, "-outfmt", "%a %l %s"], [f"{name} {len(records[name])} {records[name]}"]
        elif action == "range":
            part = records[name][start - 1:end]
            get = [*base, "-entry", name, "-range", f"{start}-{end}", *(["-strand", "minus"] if minus else []), "-outfmt", "%s"]
            want = [bg.reverse_complement(part) if minus else part]
        elif action == "several":
            (folder.path / "names.txt").write_text("\n".join(chosen) + "\n")
            get, want = [*base, "-entry_batch", "names.txt", "-outfmt", "%a %s"], [f"{n} {records[n]}" for n in chosen]
        elif action == "fasta":
            get = [*base, "-entry", name, "-line_length", width]
            want = [f">{name} {titles[name]}".rstrip(), *[records[name][i:i + width] for i in range(0, len(records[name]), width)]]
        elif action == "parts":  # a list of names, ranges and strands
            rows, want = [], []
            for n in chosen:
                a = rng.randint(1, len(records[n]))
                b = rng.randint(a, len(records[n]))
                back = letters == DNA and rng.random() < 0.5
                rows.append(f"{n} {a}-{b}" + (" minus" if back else " plus" if letters == DNA else ""))
                part = records[n][a - 1:b]
                want.append(bg.reverse_complement(part) if back else part)
            (folder.path / "names.txt").write_text("\n".join(rows) + "\n")
            get = [*base, "-entry_batch", "names.txt", "-outfmt", "%s"]
        elif action == "join":  # two databases under one name
            other = {f"more{k}": "".join(rng.choice(letters) for _ in range(rng.randint(1, 300))) for k in range(rng.randint(1, 4))}
            (folder.path / "other.fa").write_text(bg.fasta(other))
            commands += [["makeblastdb", "-in", "other.fa", "-dbtype", kind, "-parse_seqids", "-blastdb_version", version, "-out", "db2"],
                         ["blastdb_aliastool", "-dblist", "db db2", "-dbtype", kind, "-out", "joined", "-title", "joined"]]
            if folder.run(*commands[1]) is None or folder.run(*commands[2]) is None:
                return
            get = ["blastdbcmd", "-db", "joined", "-dbtype", kind, "-entry", "all", "-outfmt", "%a %l %s"]
            want = [f"{n} {len(t)} {t}" for n, t in (*records.items(), *other.items())]
        elif action == "taxa":  # the species of each sequence
            taxa = {n: rng.choice([9606, 10090, 562]) for n in records}
            (folder.path / "names.txt").write_text("".join(f"{n} {t}\n" for n, t in taxa.items()))
            commands = [[*make, "-taxid_map", "names.txt"]]
            if folder.run(*commands[0]) is None:
                return
            wanted = rng.choice(list(taxa.values()))
            if version == 5 and p.bool():
                get, want = [*base, "-taxids", wanted, "-outfmt", "%a %T %s"], [f"{n} {t} {records[n]}" for n, t in taxa.items() if t == wanted]
            else:
                get, want = [*base, "-entry", "all", "-outfmt", "%a %T %s"], [f"{n} {t} {records[n]}" for n, t in taxa.items()]
        elif action == "titles":
            get = [*base, "-entry", "all", "-outfmt", "%o;%a;%l;%t"]
            want = [f"{k};{n};{len(t)};{titles[n]}" for k, (n, t) in enumerate(records.items())]
        elif action == "volumes":  # a small limit of the file size spreads the sequences over several files
            commands = [[*make, "-max_file_sz", f"{p.pick([1, 2, 5])}KB"]]
            if folder.run(*commands[0]) is None:
                return
            get, want = [*base, "-entry", "all", "-outfmt", "%a %l %s"], [f"{n} {len(t)} {t}" for n, t in records.items()]
        else:
            (folder.path / "names.txt").write_text("\n".join(chosen) + "\n")
            convert = ["blastdb_aliastool", "-seqid_file_in", "names.txt", "-seqid_file_out", "names.bsl"]
            alias = ["blastdb_aliastool", "-db", "db", "-dbtype", kind, "-seqidlist", "names.bsl", "-out", "part", "-title", "part"]
            commands += [convert, alias]
            if folder.run(*convert) is None or folder.run(*alias) is None:
                return
            get = ["blastdbcmd", "-db", "part", "-dbtype", kind, "-entry", "all", "-outfmt", "%a %s"]
            want = [f"{n} {records[n]}" for n in records if n in chosen]
        result = folder.run(*get)
        got = ["the program refuses the request"] if result is None else [line.rstrip() for line in result.split("\n")[:-1]]
        # all requests with an own layout write the letters in one place
        stop = got != want and [line.replace("*", "?") for line in want] == [re.sub(r"[^ -~]", "?", line).replace("*", "?") for line in got]
        harness.feature("database", action, kind, version, share > 0, longest, len(records) > 1)
        if got != want:
            if (folder.path / "names.txt").exists():
                harness.code(f"open('names.txt', 'w').write({(folder.path / 'names.txt').read_text()!r})")
            bg.script(folder, *commands, get)
            harness.code("value = [line.rstrip() for line in done.stdout.splitlines()]", "print(value)")
        harness.check(got == want, f"blastdbcmd does not return what makeblastdb stored ({action})", check="database: stop letter" if stop else f"database: {action}", expected=want, got=got, why=WHY)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: harness.mode_seeds(len(ACTIONS), 2, per=4))
