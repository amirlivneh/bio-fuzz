#!/usr/bin/env python3
"""Guided and constrained generation with ESM3: a scoring function steers which residues are filled in.

A user gives ESM3 a protein with open positions and a function that scores a candidate. The
decoder fills the open positions in rounds: in every round it draws several candidates, scores
each one and keeps the best. The constrained decoder also takes limits ("at most two
cysteines") and weighs them against the score with one multiplier per limit. The model here
is small and has random weights, so the checks are about the search, not about the proteins.

Checks:

- guided generation fills every open position, keeps the length and keeps what was given
- the scoring function is asked once per candidate, about a full protein of the right length
- the same seed gives the same protein
- the helpers count open positions and fill exactly as many as asked, without changing their
  input
- the constrained decoder keeps the candidate that a plain calculation picks, and its
  multipliers and its record of the run follow the documented update rule
- the constraints that the caller passed stay unchanged
- the same holds when the candidates are drawn through the client for the online service,
  which scores them in parallel
"""

from __future__ import annotations

import math
import threading
import warnings

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from biofuzz import harness  # noqa: E402

import fuzz_esm3  # noqa: E402 - the small ESM3 and the tokenizer files

with harness.instrumented_imports("esm"):
    from esm.sdk.api import ESMProtein, ESMProteinTensor
    from esm.sdk.experimental.constrained_generation import (
        ConstraintType,
        ESM3GuidedDecodingWithConstraints,
        GenerationConstraint,
        TrajectoryRecorder,
    )
    from esm.sdk.experimental.guided_generation import (
        ESM3GuidedDecoding,
        GuidedDecodingScoringFunction,
    )
    from esm.sdk.forge import ESM3ForgeInferenceClient

import esmgen  # noqa: E402

torch.set_num_threads(1)

IMPORTS = fuzz_esm3.IMPORTS + [
    "from esm.sdk.experimental.constrained_generation import ConstraintType, "
    "ESM3GuidedDecodingWithConstraints, GenerationConstraint",
    "from esm.sdk.experimental.guided_generation import ESM3GuidedDecoding, "
    "GuidedDecodingScoringFunction",
]

WHY = (
    "Guided generation is how a user asks ESM3 for a protein with a property. If the search "
    "keeps the wrong candidate, changes the given residues or leaves positions open, the "
    "protein that comes back is not the one that the scores describe."
)

HYDROPHOBIC = "AVILMFWY"


class Score(GuidedDecodingScoringFunction):
    """A scoring function that remembers every protein it was asked about."""

    def __init__(self, kind: str, residue: str):
        self.kind, self.residue = kind, residue
        self.seen: list[str | None] = []
        self.values: list[float] = []
        self._lock = threading.Lock()

    def value(self, sequence: str) -> float:
        if self.kind == "count":
            return float(sequence.count(self.residue))
        if self.kind == "fraction":
            return sequence.count(self.residue) / max(len(sequence), 1)
        if self.kind == "hydrophobic":
            return float(sum(c in HYDROPHOBIC for c in sequence))
        if self.kind == "distinct":
            return float(len(set(sequence)))
        return 1.0  # "constant": every candidate ties

    def __call__(self, protein: ESMProtein) -> float:
        value = self.value(protein.sequence or "")
        with self._lock:
            self.seen.append(protein.sequence)
            self.values.append(value)
        return value

    def text(self) -> str:
        body = {
            "count": f"float(protein.sequence.count({self.residue!r}))",
            "fraction": f"protein.sequence.count({self.residue!r}) / max(len(protein.sequence), 1)",
            "hydrophobic": f"float(sum(c in {HYDROPHOBIC!r} for c in protein.sequence))",
            "distinct": "float(len(set(protein.sequence)))",
            "constant": "1.0",
        }[self.kind]
        return body


def score(p, name: str) -> Score:
    kind = p.pick(["count", "fraction", "hydrophobic", "distinct", "constant"])
    made = Score(kind, p.pick(esmgen.AMINO_ACIDS))
    harness.note(name, f"{kind} of {made.residue!r}" if kind in ("count", "fraction") else kind)
    harness.code(
        f"class {name.title()}(GuidedDecodingScoringFunction):",
        "    def __call__(self, protein):",
        f"        return {made.text()}",
    )
    return made


class Remote(ESM3ForgeInferenceClient):
    """The client for the online service, answered by the local model in place of a server."""

    def __init__(self, model):
        super().__init__(model="esm3-stand-in", url="https://stand-in.invalid", token="stand-in")
        self._local = model
        self._one = threading.Lock()

    def encode(self, input, config=None):
        with self._one:
            return self._local.encode(input)

    def decode(self, input, config=None):
        with self._one:
            return self._local.decode(input)

    def forward_and_sample(self, input, sampling_configuration):
        with self._one:
            return self._local.forward_and_sample(input, sampling_configuration)


def prompt(p):
    """A sequence with open positions, at least one of them."""
    length = p.int(2, 12)
    letters = [("_" if p.int(0, 2) else p.pick(esmgen.AMINO_ACIDS)) for _ in range(length)]
    if "_" not in letters:
        letters[p.int(0, length - 1)] = "_"
    sequence = "".join(letters)
    harness.note("prompt", sequence)
    harness.code(f"protein = ESMProtein(sequence={sequence!r})")
    return sequence


def run_settings(p, sequence: str):
    steps = p.int(1, min(4, sequence.count("_")))
    samples = p.int(1, 3)
    temperature = p.pick([0.0, 0.7, 1.0])
    seed = harness.setting("search seed", p.int(0, 99), 0)
    harness.note("search", f"{steps} rounds, {samples} candidates per round, temperature {temperature}")
    return steps, samples, temperature, seed


def check_result(out, sequence: str, what: str):
    harness.check(isinstance(out, ESMProtein) and isinstance(out.sequence, str),
                  f"{what} does not return a protein with a sequence", check=f"{what}: result",
                  expected="an ESMProtein with a sequence", got=type(out).__name__, why=WHY)
    harness.check(len(out.sequence) == len(sequence), f"{what} changes the length of the protein",
                  check=f"{what}: length", expected=len(sequence), got=len(out.sequence), why=WHY)
    harness.check("_" not in out.sequence, f"{what} leaves positions open", check=f"{what}: filled",
                  expected="no open position", got=out.sequence, why=WHY)
    changed = [(i, a, b) for i, (a, b) in enumerate(zip(sequence, out.sequence)) if a != "_" and a != b]
    harness.check(not changed, f"{what} changes residues that the prompt gave",
                  check=f"{what}: prompt kept", expected=sequence, got=out.sequence, why=WHY)


def check_asked(fn: Score, sequence: str, count: int, what: str):
    harness.check(len(fn.seen) == count, f"{what} does not score every candidate once",
                  check=f"{what}: score calls", expected=count, got=len(fn.seen), why=WHY)
    wrong = [s for s in fn.seen if not isinstance(s, str) or len(s) != len(sequence) or "_" in s][:3]
    harness.check(not wrong, f"{what} scores a candidate that is not a full protein",
                  check=f"{what}: scored proteins", expected=f"full sequences of length {len(sequence)}",
                  got=wrong, why=WHY)


def guided(p, model):
    """Guided generation with the local model."""
    sequence = prompt(p)
    fn = score(p, "score")
    steps, samples, temperature, seed = run_settings(p, sequence)
    call = (f"ESM3GuidedDecoding(model, Score()).guided_generate(protein, num_decoding_steps={steps}, "
            f"num_samples_per_step={samples}, denoised_prediction_temperature={temperature}, verbose=False)")
    harness.code(f"torch.manual_seed({seed})", f"out = {call}", "print(out.sequence)")
    decoder = ESM3GuidedDecoding(model, fn)
    torch.manual_seed(seed)
    with torch.no_grad():
        out = decoder.guided_generate(ESMProtein(sequence=sequence), steps, samples, temperature,
                                      verbose=False)
    check_result(out, sequence, "guided generation")
    check_asked(fn, sequence, steps * samples, "guided generation")
    again_fn = Score(fn.kind, fn.residue)
    torch.manual_seed(seed)
    with torch.no_grad():
        again = ESM3GuidedDecoding(model, again_fn).guided_generate(
            ESMProtein(sequence=sequence), steps, samples, temperature, verbose=False)
    harness.check(again.sequence == out.sequence and again_fn.values == fn.values,
                  "guided generation gives another protein for the same seed",
                  check="guided generation: repeats", expected=out.sequence, got=again.sequence, why=WHY)


def helpers(p, model):
    """The steps of the search, one at a time."""
    sequence = prompt(p)
    decoder = ESM3GuidedDecoding(model, Score("constant", "A"))
    with torch.no_grad():
        tensor = model.encode(ESMProtein(sequence=sequence))
    harness.code("decoder = ESM3GuidedDecoding(model, Score())", "tensor = model.encode(protein)")
    open_count = sequence.count("_")
    got = decoder.get_number_of_masked_positions(tensor)
    harness.check(got == open_count, "the count of open positions differs from the prompt",
                  check="open positions", expected=open_count, got=got, why=WHY)

    ask = p.int(0, open_count + 2)
    seed = p.int(0, 99)
    before = tensor.sequence.clone()
    harness.code(f"torch.manual_seed({seed})", f"step = decoder.randomly_unmask_positions(tensor, {ask})",
                 "print(decoder.get_number_of_masked_positions(step))")
    torch.manual_seed(seed)
    with torch.no_grad():
        step = decoder.randomly_unmask_positions(tensor, ask, temperature=p.pick([1.0, 0.0, 0.5]))
    harness.check(torch.equal(tensor.sequence, before), "filling positions changes the tensor that was passed in",
                  check="fill keeps input", expected=before.tolist(), got=tensor.sequence.tolist(), why=WHY)
    left = decoder.get_number_of_masked_positions(step)
    harness.check(left == open_count - min(ask, open_count),
                  "filling positions fills a different number than asked",
                  check="fill count", expected=open_count - min(ask, open_count), got=left, why=WHY)
    given = before != model.tokenizers.sequence.mask_token_id
    harness.check(torch.equal(step.sequence[given], before[given]),
                  "filling positions changes a position that was not open",
                  check="fill keeps given", expected=before.tolist(), got=step.sequence.tolist(), why=WHY)
    low, high = int(step.sequence.min()), int(step.sequence.max())
    harness.check(0 <= low and high < len(model.tokenizers.sequence.vocab),
                  "a filled position holds a token outside the vocabulary", check="fill token range",
                  expected=f"0 to {len(model.tokenizers.sequence.vocab) - 1}", got=(low, high), why=WHY)

    with torch.no_grad():
        full = decoder.predict_denoised(step, temperature=p.pick([0.0, 1.0]))
    check_result(full, sequence, "the denoised prediction")

    bare = ESMProteinTensor(sequence=before.clone())
    harness.code("bare = decoder.maybe_add_default_structure_tokens(ESMProteinTensor(sequence=tensor.sequence))")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        added = decoder.maybe_add_default_structure_tokens(bare)
    tokens = model.tokenizers.structure
    harness.check(added.structure is not None and added.structure.shape == before.shape,
                  "the default structure track has another length than the sequence",
                  check="default structure length", expected=tuple(before.shape),
                  got=None if added.structure is None else tuple(added.structure.shape), why=WHY)
    inner = added.structure[1:-1]
    harness.check(bool((inner == tokens.mask_token_id).all()) and int(added.structure[0]) == tokens.bos_token_id
                  and int(added.structure[-1]) == tokens.eos_token_id,
                  "the default structure track is not an open track between a start and an end token",
                  check="default structure tokens", expected="start, open positions, end",
                  got=added.structure.tolist(), why=WHY)
    structure_open = decoder.get_number_of_masked_positions(added, track="structure")
    harness.check(structure_open == len(sequence), "the count of open structure positions is wrong",
                  check="open structure positions", expected=len(sequence), got=structure_open, why=WHY)
    if p.bool():
        torch.manual_seed(seed)
        with torch.no_grad():
            filled = decoder.randomly_unmask_positions(added, ask, track="structure")
        left = decoder.get_number_of_masked_positions(filled, track="structure")
        harness.check(left == len(sequence) - min(ask, len(sequence)),
                      "filling structure positions fills a different number than asked",
                      check="structure fill count", expected=len(sequence) - min(ask, len(sequence)), got=left,
                      why=WHY)
        harness.check(torch.equal(filled.sequence, before), "filling structure positions changes the sequence",
                      check="structure fill keeps sequence", expected=before.tolist(),
                      got=filled.sequence.tolist(), why=WHY)


def structure_track(p, model):
    """Guided generation that fills the structure track for a given sequence."""
    length = p.int(2, 10)
    sequence = "".join(p.pick(esmgen.AMINO_ACIDS) for _ in range(length))
    fn = score(p, "score")
    steps, samples = p.int(1, min(3, length)), p.int(1, 2)
    seed = p.int(0, 99)
    harness.note("prompt", sequence)
    harness.code(
        f"protein = ESMProtein(sequence={sequence!r})", f"torch.manual_seed({seed})",
        f"out = ESM3GuidedDecoding(model, Score()).guided_generate(protein, {steps}, {samples}, "
        "track='structure', verbose=False)", "print(out.sequence, out.coordinates.shape)")
    torch.manual_seed(seed)
    with torch.no_grad():
        out = ESM3GuidedDecoding(model, fn).guided_generate(
            ESMProtein(sequence=sequence), steps, samples, track="structure", verbose=False)
    harness.check(out.sequence == sequence, "guided structure generation changes the given sequence",
                  check="structure track: sequence kept", expected=sequence, got=out.sequence, why=WHY)
    shape = None if out.coordinates is None else tuple(out.coordinates.shape)
    harness.check(shape == (length, 37, 3), "guided structure generation returns no structure of the right size",
                  check="structure track: coordinates", expected=(length, 37, 3), got=shape, why=WHY)
    harness.check(len(fn.seen) == steps * samples, "guided structure generation does not score every candidate once",
                  check="structure track: score calls", expected=steps * samples, got=len(fn.seen), why=WHY)


def constraint(p, index: int):
    fn = score(p, f"limit{index}")
    kind = p.pick(list(ConstraintType))
    value = float(p.int(0, 6)) if fn.kind != "fraction" else p.pick([0.0, 0.25, 0.5, 1.0])
    harness.note(f"constraint {index}", f"{kind.value} {value}")
    harness.code(f"c{index} = GenerationConstraint(Limit{index}(), {value}, ConstraintType.{kind.name})")
    return fn, GenerationConstraint(scoring_function=fn, value=value, constraint_type=kind)


def g_of(kind, value: float, x: float) -> float:
    return value - x if kind is ConstraintType.GREATER_EQUAL else x - value


def near(a, b) -> bool:
    return all(math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9) for x, y in zip(a, b)) and len(a) == len(b)


def constrained(p, model, remote: bool = False):
    """Constrained generation, compared with a plain calculation of every round."""
    what = "constrained generation through the client" if remote else "constrained generation"
    sequence = prompt(p)
    fn = score(p, "score")
    made = [constraint(p, i) for i in range(p.int(1, 3))]
    fns, constraints = [m[0] for m in made], [m[1] for m in made]
    single = len(constraints) == 1 and p.bool()
    damping = p.pick([10.0, 0.0, 1.0, 0.5])
    rate = p.pick([1.0, 0.1, 2.0])
    steps, samples, temperature, seed = run_settings(p, sequence)
    names = "c0" if single else "[" + ", ".join(f"c{i}" for i in range(len(constraints))) + "]"
    harness.code(
        f"decoder = ESM3GuidedDecodingWithConstraints(model, Score(), {names}, damping={damping}, "
        f"learning_rate={rate})",
        f"torch.manual_seed({seed})",
        f"out = decoder.guided_generate(protein, {steps}, {samples}, "
        f"denoised_prediction_temperature={temperature}, verbose=False)",
        "print(out.sequence, decoder.recorder.rewards, decoder.recorder.lambdas)")
    client = Remote(model) if remote else model
    decoder = ESM3GuidedDecodingWithConstraints(client, fn, constraints[0] if single else constraints,
                                                damping=damping, learning_rate=rate)
    torch.manual_seed(seed)
    with torch.no_grad():
        out = decoder.guided_generate(ESMProtein(sequence=sequence), steps, samples, temperature,
                                      verbose=False)
    check_result(out, sequence, what)
    check_asked(fn, sequence, steps * samples, what)
    for limit in fns:
        check_asked(limit, sequence, steps * samples, what)
    harness.check(all(c.lambda_ == 0.0 for c in constraints),
                  f"{what} changes the multipliers of the constraints that the caller passed",
                  check=f"{what}: caller constraints kept", expected=[0.0] * len(constraints),
                  got=[c.lambda_ for c in constraints], why=WHY)

    recorder = decoder.recorder
    harness.check(recorder is not None and recorder.steps == list(range(steps)),
                  f"{what} does not record one entry per round", check=f"{what}: rounds recorded",
                  expected=list(range(steps)), got=None if recorder is None else recorder.steps, why=WHY)

    # Replay the rule on what was recorded: multipliers follow the constraint values of the kept candidate.
    lambdas = [0.0] * len(constraints)
    for r in range(steps):
        for i, c in enumerate(constraints):
            moved = lambdas[i] + rate * recorder.g_vals[r][i]
            lambdas[i] = moved if c.constraint_type is ConstraintType.EQUAL else max(0.0, moved)
        harness.check(near(recorder.lambdas[r], lambdas),
                      f"{what} records multipliers that do not follow the update rule",
                      check=f"{what}: multiplier rule", expected=list(lambdas), got=recorder.lambdas[r], why=WHY)
    harness.check(near([c.lambda_ for c in decoder.constraints], lambdas),
                  f"{what} ends with multipliers that differ from its own record",
                  check=f"{what}: final multipliers", expected=lambdas,
                  got=[c.lambda_ for c in decoder.constraints], why=WHY)
    negative = [(c.constraint_type.value, c.lambda_) for c in decoder.constraints
                if c.constraint_type is not ConstraintType.EQUAL and c.lambda_ < 0]
    harness.check(not negative, f"{what} gives an inequality a negative multiplier",
                  check=f"{what}: multiplier sign", expected="at least 0", got=negative, why=WHY)

    if not remote:
        # The local model scores candidates in order, so the calls group into rounds: the kept
        # candidate is the one with the smallest value of the documented formula.
        lambdas = [0.0] * len(constraints)
        for r in range(steps):
            rows = range(r * samples, (r + 1) * samples)
            gs = [[g_of(c.constraint_type, c.value, limit.values[k]) for limit, c in zip(fns, constraints)]
                  for k in rows]
            lag = [-fn.values[k] + sum((lam - damping * g) * g for lam, g in zip(lambdas, row))
                   for k, row in zip(rows, gs)]
            best = min(lag)
            ties = [j for j, v in enumerate(lag) if math.isclose(v, best, rel_tol=1e-6, abs_tol=1e-6)]
            kept = [j for j in ties
                    if math.isclose(fn.values[r * samples + j], recorder.rewards[r], abs_tol=1e-9)
                    and near(gs[j], recorder.g_vals[r])]
            harness.check(bool(kept), f"{what} keeps a candidate that does not have the best value",
                          check=f"{what}: best candidate",
                          expected=f"one of candidates {ties} of round {r} (values {lag})",
                          got=f"reward {recorder.rewards[r]}, constraint values {recorder.g_vals[r]}", why=WHY)
            if not kept:
                return
            for i, c in enumerate(constraints):
                moved = lambdas[i] + rate * recorder.g_vals[r][i]
                lambdas[i] = moved if c.constraint_type is ConstraintType.EQUAL else max(0.0, moved)

    index = p.int(0, len(constraints) - 1)
    rounds, g_values, rewards = recorder.as_arrays(index)
    harness.check(rounds.tolist() == recorder.steps and near(rewards.tolist(), recorder.rewards)
                  and near(g_values.tolist(), [g[index] for g in recorder.g_vals]),
                  "the arrays of the record differ from the record", check="record arrays",
                  expected=(recorder.steps, recorder.rewards), got=(rounds.tolist(), rewards.tolist()), why=WHY)
    if p.bool():
        import matplotlib.pyplot as plt

        harness.code(f"decoder.visualize_latest_trajectory({index})")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                decoder.visualize_latest_trajectory(index)
            finally:
                plt.close("all")


def remote(p, model):
    """The same searches with the client for the online service, which scores candidates in parallel."""
    if p.bool():
        return constrained(p, model, remote=True)
    sequence = prompt(p)
    fn = score(p, "score")
    steps, samples, temperature, seed = run_settings(p, sequence)
    harness.note("client", "ESM3ForgeInferenceClient answered by the local model")
    torch.manual_seed(seed)
    with torch.no_grad():
        out = ESM3GuidedDecoding(Remote(model), fn).guided_generate(
            ESMProtein(sequence=sequence), steps, samples, temperature, verbose=False)
    check_result(out, sequence, "guided generation through the client")
    check_asked(fn, sequence, steps * samples, "guided generation through the client")


def rules(p, _model):
    """The constraint arithmetic on its own, and what the decoders refuse."""
    fn = Score("constant", "A")
    kind = p.pick(list(ConstraintType))
    value, x = p.float(-10.0, 10.0), p.float(-10.0, 10.0)
    c = GenerationConstraint(fn, value, kind)
    harness.code(f"c = GenerationConstraint(Score(), {value!r}, ConstraintType.{kind.name})", f"print(c.g({x!r}))")
    harness.check(math.isclose(c.g(x), g_of(kind, value, x), abs_tol=1e-12),
                  "a constraint reports a wrong distance from its limit", check="constraint value",
                  expected=g_of(kind, value, x), got=c.g(x), why=WHY)
    met = (x >= value) if kind is ConstraintType.GREATER_EQUAL else (x <= value)
    if kind is not ConstraintType.EQUAL:
        harness.check((c.g(x) <= 0) == met, "a met constraint is reported as broken, or the reverse",
                      check="constraint sign", expected=met, got=c.g(x), why=WHY)
    expected = 0.0
    for _ in range(p.int(1, 5)):
        g, eta = p.float(-5.0, 5.0), p.pick([1.0, 0.1, 3.0])
        c.update_lambda(g, eta, 10.0)
        expected = expected + eta * g if kind is ConstraintType.EQUAL else max(0.0, expected + eta * g)
    harness.check(math.isclose(c.lambda_, expected, abs_tol=1e-9), "a multiplier does not follow the update rule",
                  check="multiplier update", expected=expected, got=c.lambda_, why=WHY)
    twin = c.copy()
    harness.check((twin.value, twin.constraint_type, twin.lambda_, twin.scoring_function)
                  == (c.value, c.constraint_type, c.lambda_, c.scoring_function) and twin is not c,
                  "a copied constraint differs from the original", check="constraint copy",
                  expected=(c.value, c.constraint_type.value, c.lambda_),
                  got=(twin.value, twin.constraint_type.value, twin.lambda_), why=WHY)
    twin.update_lambda(1.0, 1.0, 1.0)
    harness.check(math.isclose(c.lambda_, expected, abs_tol=1e-9), "updating a copy changes the original constraint",
                  check="constraint copy is separate", expected=expected, got=c.lambda_, why=WHY)

    recorder = TrajectoryRecorder()
    rows = [(i, p.float(-3.0, 3.0), [p.float(-3.0, 3.0), p.float(-3.0, 3.0)], [p.float(0.0, 3.0)] * 2)
            for i in range(p.int(1, 5))]
    for row in rows:
        recorder.log(*row)
    index = p.int(0, 1)
    rounds, g_values, rewards = recorder.as_arrays(index)
    harness.check(rounds.tolist() == [r[0] for r in rows] and rewards.tolist() == [r[1] for r in rows]
                  and g_values.tolist() == [r[2][index] for r in rows],
                  "the record returns other values than were logged", check="record keeps values",
                  expected=[r[:3] for r in rows], got=(rounds.tolist(), g_values.tolist(), rewards.tolist()),
                  why=WHY)

    with harness.rejects(ValueError, TypeError):
        ESM3GuidedDecoding(p.pick([None, "esm3", object()]), fn)
        harness.check(False, "a decoder accepts a client that is not an ESM3 model or client",
                      check="client refused", expected="ValueError", got="no error", why=WHY)
    with harness.rejects(ValueError):
        ESM3GuidedDecodingWithConstraints(fuzz_esm3.build(p), fn, []).visualize_latest_trajectory()
        harness.check(False, "a decoder that never ran shows a trajectory", check="empty trajectory refused",
                      expected="ValueError", got="no error", why=WHY)


FUNCTIONS = [guided, helpers, constrained, remote, structure_track, rules]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    fuzz_esm3.function_decoder()  # built before the search: building it sets the random seed
    model = fuzz_esm3.build(p)
    fn(p, model)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: esmgen.seeds(len(FUNCTIONS), per_function=6),
                time_limit=60)
