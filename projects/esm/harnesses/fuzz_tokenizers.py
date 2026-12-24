#!/usr/bin/env python3
"""Fuzz the tokenizers: sequence, solvent accessibility, secondary structure, structure ids.

Every input a model sees passes through a tokenizer, and every output a user reads passes
back out through it. A token that decodes to the wrong amino acid, a value that lands in
the wrong bin, or a special token counted as data changes the answer without any error.
Each input draws a sequence or a list of values and checks one tokenizer:

1. Round trip: encoding and decoding returns what was encoded, including the mask
   character and the chain break.
2. The discrete solvent accessibility bins agree with the boundaries their own vocabulary
   names, and a decoded midpoint lies inside the range of its token.
3. Special tokens: ``get_special_tokens_mask`` marks exactly the special positions, the
   special ids are distinct, and ``all_token_ids`` covers the whole vocabulary.
4. Padding and batching: encoding a batch with padding gives the same tokens per sequence
   as encoding each one alone, and the attention mask marks the padding.
5. The default tensors have length ``L + 2`` and carry the BOS and EOS tokens.

The function and residue annotation tokenizers are left out: they need a model snapshot
that is not available offline.
"""

import math

import torch

from biofuzz import harness

with harness.instrumented_imports("esm"):
    # esm.utils.decoding cannot be the first esm import: it and esm.sdk import each
    # other, so the package has to be brought up through the SDK first.
    import esm.sdk.api  # noqa: F401
    from esm.tokenization import (
        EsmSequenceTokenizer,
        SASADiscretizingTokenizer,
        SecondaryStructureTokenizer,
        StructureTokenizer,
        get_invalid_tokenizer_ids,
    )
    from esm.utils import encoding, decoding
    from esm.utils.constants import esm3 as C

import esmgen  # noqa: E402

torch.set_num_threads(1)

IMPORTS = [
    "import torch",
    "from esm.tokenization import EsmSequenceTokenizer, SASADiscretizingTokenizer, "
    "SecondaryStructureTokenizer, StructureTokenizer",
]

WHY = (
    "A tokenizer stands between the user and the model in both directions, so a token "
    "that means the wrong thing changes the prediction and the reported result alike."
)

SEQUENCE_CHARS = "LAGVSERTIDPKQNFYMHWCXBUZO.-|_"


def sequence_text(p, length: int) -> str:
    """A sequence of residues, with mask characters, chain breaks and unusual letters."""
    style = p.int(0, 3)
    harness.feature("sequence", "style", style)
    if style == 0:
        alphabet = esmgen.AMINO_ACIDS
    elif style == 1:
        alphabet = SEQUENCE_CHARS
    elif style == 2:
        alphabet = esmgen.AMINO_ACIDS + "_|"
    else:
        alphabet = esmgen.AMINO_ACIDS + "jo*1"  # letters the vocabulary does not hold
    out = "".join(alphabet[p.int(0, len(alphabet) - 1)] for _ in range(length))
    harness.note("sequence", out)
    return out


def sequence_round_trip(p):
    """Encoding a sequence and decoding it returns the sequence."""
    tokenizer = EsmSequenceTokenizer()
    text = sequence_text(p, p.int(0, 24))
    add_special = harness.setting("add_special_tokens", p.bool(), True)
    harness.code(f"tokenizer = EsmSequenceTokenizer()",
                 f"tokens = tokenize_sequence({text!r}, tokenizer, add_special_tokens={add_special})",
                 "back = decode_sequence(tokens, tokenizer)",
                 imports=IMPORTS + ["from esm.utils.encoding import tokenize_sequence",
                                    "from esm.utils.decoding import decode_sequence"])
    with harness.rejects(strict=True) as r:
        tokens = encoding.tokenize_sequence(text, tokenizer, add_special_tokens=add_special)
    if not r.ok:
        return
    harness.check(tokens.dtype == torch.int64, "the sequence tokens are not integers",
                  check="sequence token dtype", expected=torch.int64, got=tokens.dtype)
    known = all(ch in C.SEQUENCE_VOCAB or ch == C.MASK_STR_SHORT for ch in text)
    if add_special:
        harness.check(len(tokens) == len(text) + 2 or not known,
                      "the sequence tokens do not have one token per residue plus BOS and EOS",
                      check="sequence token count", expected=len(text) + 2, got=len(tokens), why=WHY)
        harness.check(not len(tokens) or (int(tokens[0]) == tokenizer.cls_token_id
                                          and int(tokens[-1]) == tokenizer.eos_token_id),
                      "the sequence tokens do not start with BOS and end with EOS",
                      check="sequence BOS and EOS",
                      expected=(tokenizer.cls_token_id, tokenizer.eos_token_id),
                      got=(int(tokens[0]), int(tokens[-1])), why=WHY)
        with harness.rejects(strict=True) as r2:
            back = decoding.decode_sequence(tokens, tokenizer)
        if r2.ok and known:
            harness.check(back == text, "decoding the sequence tokens gives a different sequence",
                          check="sequence round trip", expected=text, got=back, why=WHY)
    invalid = get_invalid_tokenizer_ids(tokenizer)
    body = tokens[1:-1] if add_special else tokens
    if known and "_" not in text:
        harness.check(not any(int(t) in invalid for t in body),
                      "a residue is encoded as a token the model is not allowed to see",
                      check="sequence tokens are valid", expected=f"none of {invalid}",
                      got=[int(t) for t in body],
                      why="These ids mark padding and masking, so a residue encoded as one of them is "
                          "read as missing data.")


def sequence_batch(p):
    """A padded batch encodes each sequence the same way as encoding it alone."""
    tokenizer = EsmSequenceTokenizer()
    count = p.int(1, 4)
    texts = [sequence_text(p, p.int(0, 16)) for _ in range(count)]
    harness.code("tokenizer = EsmSequenceTokenizer()",
                 f"batch = tokenizer({texts!r}, padding=True, return_tensors='pt')", imports=IMPORTS)
    with harness.rejects(strict=True) as r:
        batch = tokenizer(texts, padding=True, return_tensors="pt")
        alone = [tokenizer(t)["input_ids"] for t in texts]
    if not r.ok:
        return
    ids = batch["input_ids"]
    attention = batch["attention_mask"]
    for i, one in enumerate(alone):
        got = [int(t) for t in ids[i][: len(one)]]
        harness.check(got == [int(t) for t in one],
                      "a sequence in a padded batch is encoded differently from the same sequence alone",
                      check="batch matches single", expected=[int(t) for t in one], got=got,
                      why="Batching is only a way to run several sequences at once, so it must not change "
                          "any one of them.")
        harness.check(int(attention[i].sum()) == len(one),
                      "the attention mask does not cover exactly the tokens of the sequence",
                      check="attention mask length", expected=len(one), got=int(attention[i].sum()),
                      why="The attention mask tells the model which positions are real, so a wrong mask "
                          "makes it read padding as sequence.")
        pad = [int(t) for t in ids[i][len(one):]]
        harness.check(all(t == tokenizer.pad_token_id for t in pad),
                      "a padded batch fills the end of a short sequence with something other than padding",
                      check="batch padding", expected=tokenizer.pad_token_id, got=pad, why=WHY)


def sasa_values(p, length: int):
    """Solvent accessibility values, including the boundaries themselves and masks."""
    boundaries = C.SASA_DISCRETIZATION_BOUNDARIES
    out = []
    for _ in range(length):
        kind = p.int(0, 5)
        if kind == 0:
            out.append(float(boundaries[p.int(0, len(boundaries) - 1)]))  # exactly on a boundary
        elif kind == 1:
            out.append(p.float(0.0, 200.0))
        elif kind == 2:
            out.append(0.0)
        elif kind == 3:
            out.append(None)
        elif kind == 4:
            out.append(p.pick(["<pad>", "<motif>", "<unk>"]))
        else:
            out.append(p.float(-10.0, 1e6))
    harness.note("sasa values", out)
    return out


def sasa_round_trip(p):
    """The discrete bins agree with their own vocabulary, and decoding stays in range."""
    tokenizer = SASADiscretizingTokenizer()
    values = sasa_values(p, p.int(0, 16))
    add_special = harness.setting("add_special_tokens", p.bool(), True)
    harness.code("tokenizer = SASADiscretizingTokenizer()",
                 f"tokens = tokenize_sasa({values!r}, tokenizer, add_special_tokens={add_special})",
                 imports=IMPORTS + ["from esm.utils.encoding import tokenize_sasa"])
    with harness.rejects(strict=True) as r:
        tokens = encoding.tokenize_sasa(values, tokenizer, add_special_tokens=add_special)
    if not r.ok:
        return
    harness.check(len(tokens) == len(values) + (2 if add_special else 0),
                  "the solvent accessibility tokens do not have one token per residue",
                  check="sasa token count", expected=len(values) + (2 if add_special else 0),
                  got=len(tokens), why=WHY)
    harness.check(all(0 <= int(t) < len(tokenizer.vocab) for t in tokens),
                  "a solvent accessibility token is outside the vocabulary", check="sasa token range",
                  expected=f"0 to {len(tokenizer.vocab) - 1}", got=[int(t) for t in tokens], why=WHY)
    body = tokens[1:-1] if add_special else tokens
    for value, token in zip(values, body):
        name = tokenizer.vocab[int(token)]
        if value is None:
            harness.check(name == tokenizer.mask_token,
                          "a masked solvent accessibility position is not encoded as the mask token",
                          check="sasa mask", expected=tokenizer.mask_token, got=name, why=WHY)
            continue
        if isinstance(value, str):
            harness.check(name == value, "a solvent accessibility token is not the token that was asked for",
                          check="sasa token passthrough", expected=value, got=name, why=WHY)
            continue
        low, high = name.strip("<>").split("-")
        low = float(low)
        high = math.inf if high == "inf" else float(high)
        # A value exactly on a boundary belongs to either neighbouring bin: the ranges in
        # the vocabulary are named by their boundaries and both bins carry that number.
        harness.check(low <= value <= high or (value < 0 and low == 0),
                      "a solvent accessibility value lands in a bin that does not contain it",
                      check="sasa bin contains the value", expected=f"a bin containing {value}", got=name,
                      why="The bin is what the model is told about the residue, so the wrong bin describes "
                          "the wrong surface.")
    if add_special:
        with harness.rejects(strict=True) as r2:
            back = decoding.decode_sasa(tokens, tokenizer)
        if r2.ok:
            harness.check(len(back) == len(values), "decoding the solvent accessibility loses positions",
                          check="sasa decode length", expected=len(values), got=len(back), why=WHY)
            again = encoding.tokenize_sasa(back, tokenizer, add_special_tokens=True)
            harness.check([int(t) for t in again] == [int(t) for t in tokens],
                          "encoding the decoded solvent accessibility gives different tokens",
                          check="sasa round trip", expected=[int(t) for t in tokens],
                          got=[int(t) for t in again], why=WHY)
            for value, token in zip(back, body):
                if isinstance(value, float) and not math.isnan(value):
                    name = tokenizer.vocab[int(token)]
                    low, high = name.strip("<>").split("-")
                    low = float(low)
                    high = math.inf if high == "inf" else float(high)
                    harness.check(low <= value <= high,
                                  "a decoded solvent accessibility value lies outside the range of its token",
                                  check="sasa midpoint in range", expected=f"between {low} and {high}",
                                  got=value, why=WHY)


def secondary_structure(p):
    """The secondary structure tokenizer round trips its own alphabet."""
    kind = harness.setting("kind", p.pick(["ss8", "ss3"]), "ss8")
    tokenizer = SecondaryStructureTokenizer(kind=kind)
    alphabet = (C.SSE_8CLASS_VOCAB if kind == "ss8" else C.SSE_3CLASS_VOCAB)
    pool = alphabet + (C.MASK_STR_SHORT if p.bool() else "")
    text = "".join(pool[p.int(0, len(pool) - 1)] for _ in range(p.int(0, 20)))
    add_special = harness.setting("add_special_tokens", p.bool(), True)
    harness.note("secondary structure", text)
    harness.code(f"tokenizer = SecondaryStructureTokenizer(kind={kind!r})",
                 f"tokens = tokenize_secondary_structure({text!r}, tokenizer, "
                 f"add_special_tokens={add_special})",
                 imports=IMPORTS + ["from esm.utils.encoding import tokenize_secondary_structure"])
    with harness.rejects(strict=True) as r:
        tokens = encoding.tokenize_secondary_structure(text, tokenizer, add_special_tokens=add_special)
    if not r.ok:
        return
    harness.check(len(tokens) == len(text) + (2 if add_special else 0),
                  "the secondary structure tokens do not have one token per residue",
                  check="ss token count", expected=len(text) + (2 if add_special else 0),
                  got=len(tokens), why=WHY)
    if add_special:
        with harness.rejects(strict=True) as r2:
            back = decoding.decode_secondary_structure(tokens, tokenizer)
        if r2.ok:
            harness.check(back == text, "decoding the secondary structure gives a different string",
                          check="ss round trip", expected=text, got=back, why=WHY)


def special_tokens(p):
    """The special token ids and masks describe the same positions the vocabulary does."""
    which = p.pick(["sasa", "ss8", "ss3", "structure"])
    harness.feature("tokenizer", which)
    if which == "sasa":
        tokenizer = SASADiscretizingTokenizer()
    elif which == "structure":
        tokenizer = StructureTokenizer()
    else:
        tokenizer = SecondaryStructureTokenizer(kind=which)
    harness.code(f"tokenizer = {type(tokenizer).__name__}()", imports=IMPORTS)
    ids = tokenizer.all_token_ids
    harness.check(len(set(ids)) == len(ids), "a token id appears twice in the vocabulary",
                  check="token ids are distinct", expected=len(ids), got=len(set(ids)), why=WHY)
    for name in ("bos_token_id", "eos_token_id", "pad_token_id", "mask_token_id", "chain_break_token_id"):
        value = getattr(tokenizer, name)
        harness.check(value in ids, f"{name} is not a token of the vocabulary", check=f"{name} in vocabulary",
                      expected=f"one of 0 to {max(ids)}", got=value, why=WHY)
    if which != "structure":
        count = p.int(0, 12)
        tokens = torch.tensor([p.int(0, len(tokenizer.vocab) - 1) for _ in range(count)], dtype=torch.int64)
        harness.code(f"mask = tokenizer.get_special_tokens_mask(torch.tensor({tokens.tolist()!r}))",
                     imports=IMPORTS)
        got = tokenizer.get_special_tokens_mask(tokens)
        want = [tokenizer.vocab[int(t)] in tokenizer.special_tokens for t in tokens]
        harness.check([bool(v) for v in got] == want,
                      "the special token mask marks the wrong positions", check="special token mask",
                      expected=want, got=[bool(v) for v in got],
                      why="A special position counted as data is read as a residue that does not exist.")


def defaults(p):
    """The default token tensors are the right length and carry BOS and EOS."""
    length = p.int(0, 32)
    which = p.pick(["sequence", "structure", "secondary_structure", "sasa"])
    harness.feature("default", which)
    if which == "sequence":
        tokenizer = EsmSequenceTokenizer()
        tokens = encoding.get_default_sequence_tokens(length, tokenizer)
        text = encoding.get_default_sequence(length)
        harness.check(len(text) == length, "the default sequence has the wrong length",
                      check="default sequence length", expected=length, got=len(text), why=WHY)
    elif which == "structure":
        tokenizer = StructureTokenizer()
        tokens = encoding.get_default_structure_tokens(length, tokenizer)
    elif which == "secondary_structure":
        tokenizer = SecondaryStructureTokenizer()
        tokens = encoding.get_default_secondary_structure_tokens(length, tokenizer)
    else:
        tokenizer = SASADiscretizingTokenizer()
        tokens = encoding.get_default_sasa_tokens(length, tokenizer)
    harness.code(f"tokens = get_default_{which}_tokens({length}, tokenizer)",
                 imports=IMPORTS + ["from esm.utils import encoding"])
    harness.check(len(tokens) == length + 2, f"the default {which} tokens have the wrong length",
                  check=f"default {which} length", expected=length + 2, got=len(tokens), why=WHY)
    harness.check(int(tokens[0]) == tokenizer.bos_token_id and int(tokens[-1]) == tokenizer.eos_token_id,
                  f"the default {which} tokens do not start with BOS and end with EOS",
                  check=f"default {which} BOS and EOS",
                  expected=(tokenizer.bos_token_id, tokenizer.eos_token_id),
                  got=(int(tokens[0]), int(tokens[-1])), why=WHY)
    middle = tokens[1:-1]
    harness.check(all(int(t) == tokenizer.mask_token_id for t in middle),
                  f"the default {which} tokens are not all masked", check=f"default {which} is masked",
                  expected=tokenizer.mask_token_id, got=[int(t) for t in middle],
                  why="A default track stands for \"nothing is known here\", so any other token tells the "
                      "model something that was never given.")


FUNCTIONS = [sequence_round_trip, sequence_batch, sasa_round_trip, secondary_structure,
             special_tokens, defaults]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    fn(p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: esmgen.seeds(len(FUNCTIONS)),
                time_limit=20)
