#!/usr/bin/env python3
"""Fuzz the client for the hosted models against a stand-in for the server.

``esm.sdk.forge`` turns the user's proteins and settings into requests and turns the
replies back into proteins, tensors and scores. Nothing in a reply says which value was
lost on the way: a pLDDT list that shifts by one residue, a missing coordinate that comes
back as zero or a batch whose results are in another order than the requests all look
like a normal answer. No request leaves the process here. The client's HTTP transport is
replaced by a function that answers each request from its own content, so the harness
knows the answer every call must return. Each input draws a client, its settings, the
reply format and the data, and checks one family of calls:

1. ``values``: the helpers both directions use. A tensor survives the list form the wire
   carries, headers merge whatever their case, the polling intervals follow their
   documented staircase, and batch handles and errors survive being saved and restored.
2. ``esm3``: ``encode``, ``decode`` and ``generate`` of the ESM3 client return the values
   the reply holds, with missing coordinates kept as missing.
3. ``sampling``: ``forward_and_sample`` and ``logits`` return every track the reply holds,
   as JSON and as the compressed binary form.
4. ``esmc``: the ESM C client does the same for its three calls.
5. ``folding``: ``fold``, ``inverse_fold`` and ``fold_all_atom`` send every setting and
   return every score, per chain and per requested residue.
6. ``errors``: a failed request is returned as an error with the server's status, a
   temporary failure is retried as often as the client was told to, and a request that
   succeeds after temporary failures returns the same result as one that succeeds at once.
7. ``batch``: a batch of folds returns one result per request, in the order the server
   lists them, with failed and cancelled tasks as errors that name their task. Waiting
   never sleeps past its time limit, and a batch that times out is cancelled only when
   the caller asked for that.
8. ``parallel``: the parallel executor returns one result per input, in input order.
9. ``handles``: the steps of a batch on their own. A handle that was saved and restored
   collects the same results, one result is read by its task id, and the three batch
   endpoints send the complex and the settings of each request.
10. ``refusals``: a request the client must not send (no sequence, both a sequence and
    chains, an alignment deeper than the limit) is refused before any request leaves.
11. ``proteins``: an ``ESMProtein`` built from a chain or a complex converts back to the
    same residues, coordinates and confidence.

Every call is made through the blocking method and through its ``async_`` twin, and the
two must agree.
"""

import asyncio
import base64
import contextlib
import io
import json
import pickle
import warnings

import httpx
import numpy as np
import torch

from biofuzz import harness

with harness.instrumented_imports("esm"):
    import esm.sdk.api as api
    from esm.sdk import base_forge_client
    from esm.sdk import sagemaker as sagemaker_clients
    from esm.sdk.batch import BatchError, BatchSubmission, BatchTimeoutError
    from esm.sdk.forge import (
        ESM3ForgeInferenceClient,
        ESMCForgeInferenceClient,
        ForgeBatchClient,
        SequenceStructureForgeInferenceClient,
    )
    from esm.utils.constants.api import MIMETYPE_ES_PICKLE
    from esm.utils.forge_context_manager import AIMDRateLimiter, ForgeParallelExecutor
    from esm.utils.compression import decompress_state_dict
    from esm.utils.misc import maybe_list, maybe_tensor
    from esm.utils.msa import MSA
    from esm.utils.structure.input_builder import (
        DNAInput,
        LigandInput,
        Modification,
        ProteinInput,
        RNAInput,
        StructurePredictionInput,
    )
    from esm.utils.structure.molecular_complex import MolecularComplex
    from esm.utils.structure.protein_chain import ProteinChain
    from esm.utils.structure.protein_complex import ProteinComplex
    from esm.utils.types import FunctionAnnotation

import esmgen  # noqa: E402

torch.set_num_threads(1)

IMPORTS = [
    "import httpx",
    "import torch",
    "import esm.sdk.api as api",
    "from esm.sdk import forge",
]

WHY = (
    "The reply is the only copy of the result the user gets. A value the client drops, "
    "moves or converts on the way is a wrong prediction with nothing to show for it."
)
WHY_ASYNC = (
    "The blocking call and its async twin are documented as the same call, so code that "
    "moves from one to the other must get the same result."
)

URL = "http://stand-in.invalid"
STYLES = ["json", "pickle", "data"]


# --------------------------------------------------------------------------- stand-in server


class Clock:
    """Time that moves only when the client sleeps, so waiting costs no real time."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += max(0.0, seconds)


class _Asyncio:
    """``asyncio`` with a sleep that moves the stand-in clock."""

    def __init__(self, clock: Clock) -> None:
        self._clock = clock

    async def sleep(self, seconds: float) -> None:
        self._clock.sleep(seconds)

    def __getattr__(self, name: str):
        return getattr(asyncio, name)


class Server:
    """Answers each request from its own content. ``reply`` is set by each check."""

    def __init__(self, style: str = "json", failures=()) -> None:
        self.style = style
        self.failures = list(failures)
        self.calls: list[tuple[str, dict | None, dict]] = []
        self.reply = lambda endpoint, body, headers: {}
        self.sent: list = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content) if request.content else None
        headers = {k.lower(): v for k, v in request.headers.items()}
        self.calls.append((path, body, headers))
        if self.failures:
            return httpx.Response(self.failures.pop(0), text="stand-in failure")
        reply = self.reply(path.removeprefix("/api/v1/"), body, headers)
        if isinstance(reply, httpx.Response):
            return reply
        self.sent.append(reply)
        if self.style == "pickle":
            return httpx.Response(200, content=pickle.dumps(reply), headers={"Content-Type": MIMETYPE_ES_PICKLE})
        if self.style == "data" and "outputs" not in reply:
            return httpx.Response(200, json={"data": reply})
        return httpx.Response(200, json=reply)


def connect(client, server: Server):
    """Give ``client`` a transport that calls ``server`` instead of the network."""
    inner = getattr(client, "_batch_client", client)
    inner._client = httpx.Client(transport=httpx.MockTransport(server))
    inner._async_client = httpx.AsyncClient(transport=httpx.MockTransport(server))
    return client


def close(client) -> None:
    inner = getattr(client, "_batch_client", client)
    inner._client.close()
    asyncio.run(inner._async_client.aclose())
    inner._client = inner._async_client = None


def both(client, name: str, *args, **kwargs):
    """The result of ``client.name(...)`` and of ``client.async_name(...)``."""
    blocking = getattr(client, name)(*args, **kwargs)
    twin = asyncio.run(getattr(client, "async_" + name)(*args, **kwargs))
    return blocking, twin


def reproducer(call: str, reply, setup: list[str]) -> None:
    harness.code(
        *setup,
        f"reply = {reply!r}",
        "transport = httpx.MockTransport(lambda request: httpx.Response(200, json=reply))",
        "client._client = httpx.Client(transport=transport)",
        f"got = {call}",
        imports=IMPORTS,
    )


# --------------------------------------------------------------------------- comparing


def plain(value):
    """``value`` with tensors and attrs objects as plain lists and dicts, NaN as None."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        value = (value.float() if value.is_floating_point() else value).numpy()
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "f":
            out = value.astype(object)
            out[np.isnan(value)] = None
            return ["tensor", list(value.shape), out.tolist()]
        return ["tensor", list(value.shape), value.tolist()]
    if isinstance(value, float):
        return None if value != value else value
    if isinstance(value, BaseException) and hasattr(value, "error_code"):
        return ["error", value.error_code, getattr(value, "task_id", None), getattr(value, "task_status", None)]
    if hasattr(value, "__attrs_attrs__"):
        return {f.name: plain(getattr(value, f.name)) for f in value.__attrs_attrs__}
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def same(a, b, tol: float = 1e-5) -> bool:
    a, b = plain(a), plain(b)

    def eq(x, y) -> bool:
        if isinstance(x, dict) and isinstance(y, dict):
            return x.keys() == y.keys() and all(eq(x[k], y[k]) for k in x)
        if isinstance(x, list) and isinstance(y, list):
            return len(x) == len(y) and all(eq(i, j) for i, j in zip(x, y))
        if isinstance(x, bool) or isinstance(y, bool):
            return x is y
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            return abs(x - y) <= tol * max(1.0, abs(x), abs(y))
        return x == y

    return eq(a, b)


def agree(blocking, twin, what: str) -> None:
    harness.check(same(blocking, twin), f"{what} and its async twin return different results",
                  check=f"{what} matches async", expected=plain(blocking), got=plain(twin), why=WHY_ASYNC)


# --------------------------------------------------------------------------- data


def coords(p, length: int):
    """``[length, 37, 3]`` coordinates with missing atoms, or None."""
    kind = p.int(0, 3)
    harness.feature("coordinates", kind)
    if kind == 0:
        return None
    out = torch.tensor(p.floats(length * 37 * 3, -50.0, 50.0), dtype=torch.float32).reshape(length, 37, 3)
    out = torch.round(out * 1000) / 1000
    if kind >= 2:
        out[:, 4:] = float("nan")
    if kind == 3:
        for i in range(length):
            if p.bool():
                out[i] = float("nan")
    return out


def tokens(p, length: int, high: int = 63):
    if p.int(0, 3) == 0:
        return None
    return torch.tensor([p.int(0, high) for _ in range(length)], dtype=torch.int64)


def protein(p):
    """An :class:`ESMProtein` with a drawn subset of its tracks."""
    length = p.int(1, 6)
    seq = esmgen.sequence(p, length) if p.int(0, 4) else None
    ss = "".join(p.pick("HEC_") for _ in range(length)) if p.bool() else None
    sasa = [p.pick([None, 0.0, 1.5, 120.25]) for _ in range(length)] if p.bool() else None
    function = None
    if p.int(0, 2) == 0:
        function = [FunctionAnnotation(p.pick(["IPR000001", "kinase", "DNA binding"]), p.int(1, length), length)
                    for _ in range(p.int(1, 2))]
    out = api.ESMProtein(sequence=seq, secondary_structure=ss, sasa=sasa, function_annotations=function,
                         coordinates=coords(p, length))
    harness.note("protein", plain(out))
    return out, length


def protein_tensor(p):
    length = p.int(1, 6)
    out = api.ESMProteinTensor(
        sequence=tokens(p, length), structure=tokens(p, length, 4100), secondary_structure=tokens(p, length, 10),
        sasa=tokens(p, length, 20), coordinates=coords(p, length),
        function=None if p.bool() else torch.tensor([[p.int(0, 260) for _ in range(8)] for _ in range(length)]),
        residue_annotations=None if p.bool() else torch.tensor([[p.int(0, 1400) for _ in range(16)] for _ in range(length)]),
    )
    harness.note("protein tensor", plain(out))
    return out, length


def as_json(tensor):
    """The list form a tensor has on the wire, with missing values as null."""
    if tensor is None:
        return None
    if tensor.is_floating_point():
        arr = tensor.numpy().astype(object)
        arr[torch.isnan(tensor).numpy()] = None
        return arr.tolist()
    return tensor.tolist()


def scores(p, length: int):
    """Per-residue scores with gaps, as the server sends them: a list with nulls."""
    return [None if p.int(0, 5) == 0 else round(p.float(0.0, 1.0), 4) for _ in range(length)]


def tensor_text(name: str, tensor) -> str:
    if tensor is None:
        return f"{name} = None"
    return f"{name} = torch.tensor({as_json(tensor)!r}, dtype=torch.{str(tensor.dtype).split('.')[-1]})".replace(
        "None", "float('nan')")


def protein_setup(prot) -> list[str]:
    return [
        tensor_text("coordinates", prot.coordinates),
        f"protein = api.ESMProtein(sequence={prot.sequence!r}, secondary_structure={prot.secondary_structure!r}, "
        f"sasa={prot.sasa!r}, coordinates=coordinates)",
    ]


def tensor_setup(prot) -> list[str]:
    names = ["sequence", "structure", "secondary_structure", "sasa", "function", "residue_annotations", "coordinates"]
    return [tensor_text(n, getattr(prot, n)) for n in names] + [
        "protein = api.ESMProteinTensor(" + ", ".join(f"{n}={n}" for n in names) + ")"]


# --------------------------------------------------------------------------- 1. values


def values(p):
    """The helpers both directions use keep every value."""
    kind = p.pick(["tensor", "headers", "polling", "submission", "error", "response"])
    harness.feature("values", kind)
    if kind == "tensor":
        # A list cannot say how wide an empty tensor is, so only a flat tensor may be empty.
        shape = [p.int(1, 3) for _ in range(p.int(1, 3))]
        if len(shape) == 1:
            shape = [max(p.pick([2, 1, 3, 0]), 1)]
        size = int(np.prod(shape))
        floating = p.bool()
        if floating:
            t = torch.tensor(p.floats(size, -1e3, 1e3), dtype=torch.float32).reshape(shape)
            for i in range(size):
                if p.int(0, 5) == 0:
                    t.view(-1)[i] = float("nan")
        else:
            t = torch.tensor([p.int(-5, 4100) for _ in range(size)], dtype=torch.int64).reshape(shape)
        harness.note("tensor", plain(t))
        harness.code(tensor_text("t", t), "from esm.utils.misc import maybe_list, maybe_tensor",
                     f"got = maybe_tensor(maybe_list(t, convert_nan_to_none={floating}), convert_none_to_nan={floating})",
                     imports=["import torch"])
        with harness.rejects(strict=True) as r:
            wire = maybe_list(t, convert_nan_to_none=floating)
            json.dumps(wire)
            got = maybe_tensor(wire, convert_none_to_nan=floating)
        if not r.ok:
            return
        harness.check(list(got.shape) == list(t.shape) and same(got, t),
                      "a tensor changes when it is written as a list and read back",
                      check="tensor survives the list form", expected=plain(t), got=plain(got), why=WHY)
        return
    if kind == "headers":
        names = ["Authorization", "authorization", "AUTHORIZATION", "Accept", "accept", "X-Disable-Cache", "x-trace"]
        base, over = {}, {}
        for target in (base, over):  # each side names a header once, in any case
            for i in range(p.int(0, 3)):
                name = p.pick(names)
                if name.lower() not in {k.lower() for k in target}:
                    target[name] = f"{'b' if target is base else 'o'}{i}"
        harness.code(f"got = base_forge_client.merge_headers({base!r}, {over!r})",
                     imports=["from esm.sdk import base_forge_client"])
        got = base_forge_client.merge_headers(dict(base), dict(over))
        want = {k.lower(): v for k, v in base.items()}
        want.update({k.lower(): v for k, v in over.items()})
        lowered = [k.lower() for k in got]
        harness.check(len(set(lowered)) == len(lowered) and {k.lower(): v for k, v in got.items()} == want,
                      "merged headers hold a name twice or the wrong value",
                      check="headers merge by name", expected=want, got=got,
                      why="A header that appears twice with different values is sent twice, and the server picks one.")
        return
    if kind == "polling":
        initial, maximum = p.int(1, 40), p.pick([None, 1, 5, 30, 600])
        harness.code(f"got = list(itertools.islice(base_forge_client._poll_intervals({initial}, {maximum}), 12))",
                     imports=["import itertools", "from esm.sdk import base_forge_client"])
        import itertools

        got = list(itertools.islice(base_forge_client._poll_intervals(initial, maximum), 12))
        ceiling = initial if maximum is None else maximum
        want, interval = [], min(initial, ceiling)
        while len(want) < 12:
            want += [interval] * 3
            interval = min(interval * 2, ceiling)
        harness.check(got == want[:12], "the polling intervals do not follow the documented staircase",
                      check="polling staircase", expected=want[:12], got=got,
                      why="The intervals decide how often a long batch is polled and when a wait gives up.")
        a, b = p.pick([None, 1, 7, 90]), p.pick([None, 1, 7, 90])
        c, d = p.pick([None, 3, 45]), p.pick([None, 3, 45])
        resolved = base_forge_client._resolve_polling((a, c), (b, d))
        first = a if a is not None else c if c is not None else base_forge_client.DEFAULT_POLL_INTERVAL
        cap = b if b is not None else d if d is not None else first
        harness.check(resolved == (first, max(first, cap)), "the polling settings resolve to the wrong pair",
                      check="polling settings", expected=(first, max(first, cap)), got=resolved,
                      why="The most specific setting must win, and the ceiling must never be below the interval.")
        return
    if kind == "submission":
        ids = tuple(f"task-{p.int(0, 4)}" for _ in range(p.int(0, 3)))
        batch_id = p.pick([None, "", "batch-1"])
        replayed = p.bool()
        harness.code(f"s = BatchSubmission(endpoint='fold', task_ids={ids!r}, batch_id={batch_id!r}, replayed={replayed})",
                     "got = BatchSubmission.from_dict(s.to_dict())", imports=["from esm.sdk.batch import BatchSubmission"])
        with harness.rejects(ValueError, strict=True) as r:
            sub = BatchSubmission(endpoint="fold", task_ids=ids, batch_id=batch_id, replayed=replayed)
        if not r.ok:
            return
        again = BatchSubmission.from_dict(json.loads(json.dumps(sub.to_dict())))
        harness.check(again == sub, "a saved batch handle is restored as a different handle",
                      check="batch handle round trip", expected=repr(sub), got=repr(again),
                      why="The saved handle is the only way back to a batch that is still running or already paid for.")
        return
    if kind == "error":
        sub = BatchSubmission(endpoint="fold", task_ids=("t0",), batch_id=p.pick([None, "b"]))
        if p.bool():
            err = BatchTimeoutError(sub, p.pick([1, 2.5, 600]))
        else:
            err = BatchError(p.pick([408, 409, 500, 502]), p.pick(["", "failed", "Job t0 is cancelled."]),
                             sub if p.bool() else None, p.pick([None, "t0"]), task_status=p.pick([None, "failed"]))
        err.partial_results = [("t0", p.pick([None, 1.5, "x"]))] if p.bool() else []
        harness.code("error = BatchError(500, 'failed', BatchSubmission(endpoint='fold', task_ids=('t0',)), 't0')",
                     "got = pickle.loads(pickle.dumps(error))",
                     imports=["import pickle", "from esm.sdk.batch import BatchError, BatchSubmission"])
        again = pickle.loads(pickle.dumps(err))
        fields = ["error_code", "error_msg", "submission", "task_id", "task_status", "partial_results", "batch_id", "task_ids"]
        want = {f: getattr(err, f) for f in fields}
        got = {f: getattr(again, f) for f in fields}
        harness.check(type(again) is type(err) and got == want, "a batch error changes when it is pickled",
                      check="batch error pickles", expected=want, got=got,
                      why="A worker process returns its errors pickled, so a lost task id loses the task.")
        return
    count = p.int(1, 3)
    data = {}
    if p.bool():
        data["batch_id"] = p.pick(["b1", "", None, 7])
    if p.bool():
        data["task_id"] = p.pick(["t1", "", None])
    if p.bool():
        data["total_items"] = p.pick([count, count + 1, 0, True, str(count)])
    if p.bool():
        data["replayed"] = p.pick([True, False, "yes"])
    harness.code(f"got = base_forge_client._BaseForgeBatchClient._submission_response('fold', {count}, {data!r})",
                 imports=["from esm.sdk import base_forge_client"])
    with harness.rejects(BatchError, strict=True) as r:
        sub = base_forge_client._BaseForgeBatchClient._submission_response("fold", count, dict(data))
    if not r.ok:
        return
    task_ok = isinstance(data.get("task_id"), str) and bool(data.get("task_id"))
    batch_ok = isinstance(data.get("batch_id"), str) and bool(data.get("batch_id"))
    harness.check(task_ok or batch_ok, "a reply without any usable id was accepted as a submission",
                  check="submission needs an id", expected="an error", got=repr(sub),
                  why="A handle without an id can never be waited on or collected.")
    harness.check(sub.batch_id == (data["batch_id"] if batch_ok else None)
                  and sub.task_ids == ((data["task_id"],) if task_ok else ())
                  and sub.replayed is (data.get("replayed") is True),
                  "the submission handle holds other ids than the reply",
                  check="submission keeps the ids", expected=data, got=repr(sub),
                  why="The ids in the handle are what every later call asks the server about.")


# --------------------------------------------------------------------------- 2. esm3


def esm3_client(p, server):
    client = ESM3ForgeInferenceClient(p.pick(["esm3-open", "esm3-medium-2024-08"]), url=URL, token="token",
                                      min_retry_wait=0, max_retry_wait=0, max_retry_attempts=p.int(1, 3))
    return connect(client, server)


def function_wire(annotations):
    return None if annotations is None else [[a.label, a.start, a.end] for a in annotations]


def esm3(p):
    """encode, decode and generate return what the reply holds."""
    call = p.pick(["encode", "decode", "generate", "generate_tensor"])
    style = p.pick(STYLES)
    harness.feature("esm3", call, style)
    harness.setting("reply format", style, "json")
    server = Server(style)
    client = esm3_client(p, server)
    setup = ["client = forge.ESM3ForgeInferenceClient('esm3-open', url='http://stand-in.invalid', token='token')"]
    try:
        if call == "encode":
            prot, length = protein(p)
            structure = [p.int(0, 4100) for _ in range(length)] if prot.coordinates is not None else None

            def reply(endpoint, body, headers):
                inp = body["inputs"]
                return {"outputs": {
                    "sequence": None if inp["sequence"] is None else [ord(c) for c in inp["sequence"]],
                    "structure": structure,
                    "coordinates": inp["coordinates"],
                    "secondary_structure": None if inp["secondary_structure"] is None else [ord(c) for c in inp["secondary_structure"]],
                    "sasa": None if inp["sasa"] is None else [-1.0 if v is None else v for v in inp["sasa"]],
                    "function": None if inp.get("function") is None else [[len(f[0]), f[1], f[2]] for f in inp["function"]],
                    "residue_annotation": None,
                }, "potential_sequence_of_concern": bool(body.get("potential_sequence_of_concern", False)),
                    "_endpoint": endpoint}

            server.reply = reply
            want = api.ESMProteinTensor(
                sequence=None if prot.sequence is None else torch.tensor([ord(c) for c in prot.sequence]),
                structure=None if structure is None else torch.tensor(structure),
                coordinates=prot.coordinates,
                secondary_structure=None if prot.secondary_structure is None else torch.tensor([ord(c) for c in prot.secondary_structure]),
                sasa=None if prot.sasa is None else torch.tensor([-1.0 if v is None else v for v in prot.sasa]),
                function=None if prot.function_annotations is None else torch.tensor(
                    [[len(a.label), a.start, a.end] for a in prot.function_annotations]),
            )
            got, twin = both(client, "encode", prot)
            reproducer("client.encode(protein)", server.sent[0], setup + protein_setup(prot))
            endpoint = "encode"
        elif call == "decode":
            prot, length = protein_tensor(p)
            plddt = scores(p, length)
            ptm = p.pick([None, 0.0, 0.42])
            function = [[p.pick(["kinase", "IPR000001"]), 1, length]] if p.bool() else p.pick([None, []])

            def reply(endpoint, body, headers):
                inp = body["inputs"]
                return {"outputs": {
                    "sequence": None if inp["sequence"] is None else "".join(chr(65 + t % 26) for t in inp["sequence"]),
                    "secondary_structure": None if inp["secondary_structure"] is None else "".join("HEC"[t % 3] for t in inp["secondary_structure"]),
                    "sasa": inp["sasa"], "function": function, "coordinates": inp["coordinates"],
                    "plddt": None if None in plddt else plddt, "ptm": ptm}, "_endpoint": endpoint}

            server.reply = reply
            want = api.ESMProtein(
                sequence=None if prot.sequence is None else "".join(chr(65 + int(t) % 26) for t in prot.sequence),
                secondary_structure=None if prot.secondary_structure is None else "".join("HEC"[int(t) % 3] for t in prot.secondary_structure),
                sasa=None if prot.sasa is None else prot.sasa.tolist(),
                function_annotations=[FunctionAnnotation(*f) for f in function] if function else None,
                coordinates=prot.coordinates,
                plddt=None if None in plddt else torch.tensor(plddt),
                ptm=None if ptm is None else torch.tensor(ptm),
            )
            got, twin = both(client, "decode", prot)
            reproducer("client.decode(protein)", server.sent[0], setup + tensor_setup(prot))
            endpoint = "decode"
        else:
            config = api.GenerationConfig(
                track=p.pick(["sequence", "structure", "secondary_structure", "sasa", "function"]),
                num_steps=p.int(1, 8), temperature=p.pick([1.0, 0.0, 0.7]), top_p=p.pick([1.0, 0.5]),
                schedule=p.pick(["cosine", "linear"]), strategy=p.pick(["random", "entropy"]),
                invalid_ids=[p.int(0, 30) for _ in range(p.int(0, 2))],
                condition_on_coordinates_only=p.bool(), temperature_annealing=p.bool(), include_pae=p.bool(),
            )
            sent_config = {k: getattr(config, k) for k in ("track", "schedule", "strategy", "temperature", "top_p",
                                                           "condition_on_coordinates_only", "temperature_annealing")}
            sent_config["invalid_ids"] = list(config.invalid_ids)
            if call == "generate":
                prot, length = protein(p)
                plddt = [round(p.float(0.0, 1.0), 4) for _ in range(length)] if p.bool() else None
                extra = {"plddt": plddt, "ptm": p.pick([None, 0.31]), "pae": None, "crmsd": p.pick([None, 1.25]),
                         "globularity": p.pick([None, 0.9]), "interface_ptm": p.pick([None, 0.5])}
                if config.include_pae and p.bool():
                    extra["pae"] = [[float(i + j) for j in range(length)] for i in range(length)]

                def reply(endpoint, body, headers):
                    inp = body["inputs"]
                    return {"outputs": {"sequence": inp["sequence"], "secondary_structure": inp["secondary_structure"],
                                        "sasa": inp["sasa"], "function": inp.get("function"),
                                        "coordinates": inp["coordinates"], **extra},
                            "_endpoint": endpoint, "_config": {k: body.get(k) for k in sent_config}}

                server.reply = reply
                want = api.ESMProtein(
                    sequence=prot.sequence, secondary_structure=prot.secondary_structure, sasa=prot.sasa,
                    function_annotations=prot.function_annotations, coordinates=prot.coordinates,
                    **{k: None if v is None else torch.tensor(v) for k, v in extra.items()})
                steps = min(config.num_steps, len(prot.sequence)) if prot.sequence is not None else config.num_steps
                setup += protein_setup(prot)
            else:
                prot, length = protein_tensor(p)

                def reply(endpoint, body, headers):
                    return {"outputs": dict(body["inputs"]), "_endpoint": endpoint,
                            "_config": {k: body.get(k) for k in sent_config}}

                server.reply = reply
                want = prot.copy()
                steps = min(config.num_steps, len(prot.sequence)) if prot.sequence is not None else config.num_steps
                setup += tensor_setup(prot)
            harness.note("config", repr(config))
            with harness.rejects(strict=True) as r:
                got, twin = both(client, "generate", prot.copy(), config)
            if not r.ok:
                return
            reproducer(f"client.generate(protein, api.{config!r})", server.sent[0], setup)
            endpoint = call
            for _, body, _ in server.calls:
                seen = {k: body.get(k) for k in sent_config}
                harness.check(seen == sent_config and body.get("num_steps") == steps,
                              "generate sends other settings than the caller's",
                              check="generate sends the settings", expected={**sent_config, "num_steps": steps},
                              got={**seen, "num_steps": body.get("num_steps")},
                              why="A setting that is not sent is replaced by the server's default without a word.")
        harness.check(not isinstance(got, api.ESMProteinError), f"{call} returns an error for a reply the server sent",
                      check=f"{call} succeeds", expected="a result", got=repr(got)[:300], why=WHY)
        paths = {c[0] for c in server.calls}
        harness.check(paths == {f"/api/v1/{endpoint}"}, f"{call} calls another endpoint",
                      check=f"{call} endpoint", expected=f"/api/v1/{endpoint}", got=sorted(paths), why=WHY)
        harness.check(same(got, want), f"{call} returns other values than the reply holds",
                      check=f"{call} keeps the reply", expected=plain(want), got=plain(got), why=WHY)
        agree(got, twin, call)
        for _, _, headers in server.calls:
            harness.check(headers.get("authorization") == "Bearer token" and "x-biohub-component" in headers,
                          "a request is sent without the token",
                          check="requests carry the token", expected="Bearer token", got=headers.get("authorization"),
                          why="A request without the token is refused, or billed to nobody.")
    finally:
        close(client)


# --------------------------------------------------------------------------- 3. sampling


def packed(obj) -> str:
    """Tensors in the compressed binary form the logits endpoint uses."""
    import zstd

    buf = io.BytesIO()
    torch.save(obj, buf)
    return base64.b64encode(zstd.ZSTD_compress(buf.getvalue())).decode()


TRACKS = ["sequence", "structure", "secondary_structure", "sasa", "function"]


def sampling(p):
    """forward_and_sample and logits return every track of the reply."""
    call = p.pick(["forward_and_sample", "logits"])
    style = p.pick(STYLES[:2] if call == "logits" else STYLES)
    harness.feature("sampling", call, style)
    harness.setting("reply format", style, "json")
    server = Server(style)
    client = esm3_client(p, server)
    prot, length = protein_tensor(p)
    setup = ["client = forge.ESM3ForgeInferenceClient('esm3-open', url='http://stand-in.invalid', token='token')"]
    setup += tensor_setup(prot)
    try:
        if call == "forward_and_sample":
            tracks = {}
            for t in TRACKS:
                if p.bool():
                    tracks[t] = api.SamplingTrackConfig(
                        temperature=p.pick([1.0, 0.0, 0.5]), top_p=p.pick([1.0, 0.9]),
                        only_sample_masked_tokens=p.bool(), invalid_ids=[p.int(0, 30) for _ in range(p.int(0, 2))],
                        topk_logprobs=p.int(0, 3))
                else:
                    tracks[t] = None
            config = api.SamplingConfig(**tracks, return_per_residue_embeddings=p.bool(), return_mean_embedding=p.bool())
            harness.note("config", repr(config))
            logprobs = {t: [round(-p.float(0.0, 5.0), 3) for _ in range(length)] for t in TRACKS}
            embedding = None
            if style == "pickle":  # the binary form carries tensors as they are
                embedding = torch.arange(length * 2, dtype=torch.float32).reshape(length, 2)

            def reply(endpoint, body, headers):
                out = {"_endpoint": endpoint}
                for t in TRACKS:
                    cfg = body["sampling_config"][t]
                    if cfg is None:
                        out[t] = None
                        continue
                    k = cfg["topk_logprobs"]
                    toks = body["inputs"][t]
                    out[t] = {
                        "tokens": toks, "logprobs": logprobs[t], "entropy": [abs(v) / 2 for v in logprobs[t]],
                        "topk_logprobs": [[v - j for j in range(k)] for v in logprobs[t]] if k else None,
                        "topk_tokens": [[j for j in range(k)] for _ in range(length)] if k else None,
                        "_config": cfg,
                    }
                e = body["embedding_config"]
                out["embeddings"] = {"per_residue": embedding if e["per_residue"] else None,
                                     "sequence": None if embedding is None or not e["sequence"] else embedding.mean(0)}
                return out

            server.reply = reply
            with harness.rejects(strict=True) as r:
                got, twin = both(client, "forward_and_sample", prot, config)
            if not r.ok:
                return
            if isinstance(got, api.ESMProteinError):
                # A drawn track has no tokens to sample from; the stand-in fails on it as the server would.
                harness.feature("sampling", "error", got.error_code)
                return
            reproducer(f"client.forward_and_sample(protein, api.{config!r})", plain(server.sent[0]), setup)
            for t in TRACKS:
                cfg = tracks[t]
                sent = server.sent[0][t]
                if cfg is None:
                    harness.check(getattr(got.protein_tensor, t) is None and getattr(got.logprob, t) is None,
                                  f"forward_and_sample returns the {t} track that was not asked for",
                                  check="unsampled track is empty", expected=None,
                                  got=plain(getattr(got.protein_tensor, t)), why=WHY)
                    continue
                want_cfg = {"temperature": cfg.temperature, "top_p": cfg.top_p,
                            "only_sample_masked_tokens": cfg.only_sample_masked_tokens,
                            "invalid_ids": list(cfg.invalid_ids), "topk_logprobs": cfg.topk_logprobs}
                harness.check(sent["_config"] == want_cfg, f"forward_and_sample sends other {t} settings than the caller's",
                              check="sampling settings are sent", expected=want_cfg, got=sent["_config"],
                              why="A setting that is not sent is replaced by the server's default without a word.")
                want_tokens = getattr(prot, t)
                harness.check(same(getattr(got.protein_tensor, t), want_tokens)
                              and same(getattr(got.logprob, t), torch.tensor(logprobs[t]))
                              and same(getattr(got.entropy, t), torch.tensor([abs(v) / 2 for v in logprobs[t]]))
                              and same(getattr(got.prob, t), torch.exp(torch.tensor(logprobs[t])), tol=1e-4),
                              f"forward_and_sample returns other {t} values than the reply holds",
                              check="sampling keeps the reply",
                              expected=plain([want_tokens, logprobs[t]]),
                              got=plain([getattr(got.protein_tensor, t), getattr(got.logprob, t)]), why=WHY)
                k = cfg.topk_logprobs
                topk = getattr(got.topk_logprob, t)
                harness.check((topk is None) == (k == 0) and (k == 0 or list(topk.shape) == [length, k]),
                              f"forward_and_sample returns the wrong number of top {t} tokens",
                              check="top-k shape", expected=[length, k] if k else None,
                              got=None if topk is None else list(topk.shape), why=WHY)
            agree(got, twin, "forward_and_sample")
            return
        config = api.LogitsConfig(**{t: p.bool() for t in TRACKS}, residue_annotations=p.bool(),
                                  return_embeddings=p.bool(), return_hidden_states=p.bool(),
                                  return_mean_embedding=p.bool(), return_mean_hidden_states=p.bool(),
                                  ith_hidden_layer=p.pick([-1, 0, 3]))
        return_bytes = harness.setting("return_bytes", p.bool(), True)
        harness.note("config", repr(config))
        width = p.int(1, 4)
        want = {}

        def reply(endpoint, body, headers):
            cfg = body["logits_config"]
            logits = {t: torch.arange(length * width, dtype=torch.float32).reshape(length, width) + i
                      for i, t in enumerate(TRACKS) if cfg[t]}
            if cfg["residue_annotations"]:
                logits["residue_annotation"] = torch.ones(length, 3)
            emb = torch.full((length, 2), 0.5) if cfg["return_embeddings"] else None
            hid = torch.full((2, length, 2), 0.25) if cfg["return_hidden_states"] else None
            mean_emb = [0.5, 0.5] if cfg["return_mean_embedding"] else None
            mean_hid = [[0.25, 0.25]] if cfg["return_mean_hidden_states"] else None
            want.update(logits=logits, emb=emb, hid=hid, mean_emb=mean_emb, mean_hid=mean_hid,
                        bytes=headers.get("return-bytes"), cfg=cfg)
            binary = headers.get("return-bytes") == "true"
            wire = (lambda v: None if v is None else packed(v)) if binary else plain_lists
            return {"logits": wire(logits), "embeddings": wire(emb), "hidden_states": wire(hid),
                    "mean_embedding": mean_emb, "mean_hidden_state": mean_hid, "_endpoint": endpoint}

        def plain_lists(v):
            if v is None:
                return None
            return {k: t.tolist() for k, t in v.items()} if isinstance(v, dict) else v.tolist()

        server.reply = reply
        with harness.rejects(strict=True) as r:
            got, twin = both(client, "logits", prot, config, return_bytes=return_bytes)
        if not r.ok:
            return
        harness.code(*setup, f"got = client.logits(protein, api.{config!r}, return_bytes={return_bytes})", imports=IMPORTS)
        harness.check(not isinstance(got, api.ESMProteinError), "logits returns an error for a reply the server sent",
                      check="logits succeeds", expected="a result", got=repr(got)[:300], why=WHY)
        harness.check(want["bytes"] == ("true" if return_bytes else None),
                      "logits asks for the wrong reply format",
                      check="return_bytes is sent", expected=return_bytes, got=want["bytes"], why=WHY)
        asked = {t: getattr(config, t) for t in TRACKS}
        harness.check({t: want["cfg"][t] for t in TRACKS} == asked
                      and want["cfg"]["ith_hidden_layer"] == config.ith_hidden_layer,
                      "logits sends other settings than the caller's", check="logits settings are sent",
                      expected=asked, got=want["cfg"],
                      why="A setting that is not sent is replaced by the server's default without a word.")
        for t in TRACKS:
            harness.check(same(getattr(got.logits, t), want["logits"].get(t)),
                          f"logits returns other {t} values than the reply holds", check="logits keeps the reply",
                          expected=plain(want["logits"].get(t)), got=plain(getattr(got.logits, t)), why=WHY)
        harness.check(same(got.residue_annotation_logits, want["logits"].get("residue_annotation"))
                      and same(got.embeddings, want["emb"]) and same(got.hidden_states, want["hid"])
                      and same(got.mean_hidden_state, None if want["mean_hid"] is None else torch.tensor(want["mean_hid"])),
                      "logits returns other embeddings than the reply holds", check="logits keeps the embeddings",
                      expected=plain([want["emb"], want["hid"]]), got=plain([got.embeddings, got.hidden_states]), why=WHY)
        agree(got, twin, "logits")
    finally:
        close(client)


# --------------------------------------------------------------------------- 4. esmc


def esmc(p):
    """The ESM C client keeps the tokens, logits and feature activations of the reply."""
    call = p.pick(["encode", "decode", "logits"])
    style = p.pick(STYLES[:2] if call == "logits" else STYLES)
    harness.feature("esmc", call, style)
    harness.setting("reply format", style, "json")
    server = Server(style)
    client = connect(ESMCForgeInferenceClient(p.pick(["esmc-300m-2024-12", "esmc-6b-2024-12"]), url=URL, token="token",
                                              min_retry_wait=0, max_retry_wait=0), server)
    setup = ["client = forge.ESMCForgeInferenceClient('esmc-300m-2024-12', url='http://stand-in.invalid', token='token')"]
    length = p.int(1, 8)
    try:
        if call == "encode":
            seq = esmgen.sequence(p, length)
            server.reply = lambda endpoint, body, headers: {
                "outputs": {"sequence": [ord(c) for c in body["inputs"]["sequence"]]},
                "potential_sequence_of_concern": False, "_endpoint": endpoint}
            got, twin = both(client, "encode", api.ESMProtein(sequence=seq))
            reproducer(f"client.encode(api.ESMProtein(sequence={seq!r}))", server.sent[0], setup)
            want = api.ESMProteinTensor(sequence=torch.tensor([ord(c) for c in seq]))
        elif call == "decode":
            toks = torch.tensor([p.int(0, 32) for _ in range(length)])
            server.reply = lambda endpoint, body, headers: {
                "outputs": {"sequence": "".join(chr(65 + t % 26) for t in body["inputs"]["sequence"])}, "_endpoint": endpoint}
            got, twin = both(client, "decode", api.ESMProteinTensor(sequence=toks))
            reproducer(f"client.decode(api.ESMProteinTensor(sequence=torch.tensor({toks.tolist()!r})))", server.sent[0], setup)
            want = api.ESMProtein(sequence="".join(chr(65 + int(t) % 26) for t in toks))
        else:
            toks = torch.tensor([p.int(0, 32) for _ in range(length)])
            sae = None
            if p.bool():
                sae = api.SAEConfig(models=[p.pick(["esmc-600m-l20-k64", "esmc-6b-l40-k128"])], normalize_features=p.bool())
            config = api.LogitsConfig(sequence=p.bool(), return_embeddings=p.bool(), return_hidden_states=p.bool(),
                                      return_mean_embedding=p.bool(), return_mean_hidden_states=p.bool(),
                                      ith_hidden_layer=p.pick([-1, 2]), sae_config=sae)
            return_bytes = harness.setting("return_bytes", p.bool(), True)
            dtype = p.pick([torch.float32, torch.float16, torch.bfloat16])
            harness.note("config", repr(config))
            want = {}

            def reply(endpoint, body, headers):
                cfg = body["logits_config"]
                binary = headers.get("return-bytes") == "true"
                kind = dtype if binary else torch.float32
                logits = {"sequence": (torch.arange(length * 4).reshape(length, 4) / 4).to(kind)} if cfg["sequence"] else {}
                emb = torch.full((length, 2), 0.5, dtype=kind) if cfg["return_embeddings"] else None
                hid = torch.full((1, length, 2), 0.25, dtype=kind) if cfg["return_hidden_states"] else None
                feats = None
                if cfg["sae_config"]:
                    feats = {m: torch.full((length, 3), 2.0, dtype=kind) for m in cfg["sae_config"]["models"]}
                want.update(logits=logits, emb=emb, hid=hid, feats=feats, cfg=cfg)
                wire = (lambda v: None if v is None else packed(v)) if binary else (
                    lambda v: None if v is None else {k: t.tolist() for k, t in v.items()} if isinstance(v, dict) else v.tolist())
                return {"logits": wire(logits), "embeddings": wire(emb), "hidden_states": wire(hid),
                        "mean_embedding": None, "mean_hidden_state": None,
                        "sae_outputs": None if feats is None else packed(feats), "_endpoint": endpoint}

            server.reply = reply
            with harness.rejects(strict=True) as r:
                got, twin = both(client, "logits", api.ESMProteinTensor(sequence=toks), config, return_bytes=return_bytes)
            if not r.ok:
                return
            harness.code(*setup, f"got = client.logits(api.ESMProteinTensor(sequence=torch.tensor({toks.tolist()!r})), "
                         f"api.{config!r}, return_bytes={return_bytes})", imports=IMPORTS)
            harness.check(not isinstance(got, api.ESMProteinError), "logits returns an error for a reply the server sent",
                          check="esmc logits succeeds", expected="a result", got=repr(got)[:300], why=WHY)
            sent_sae = None if sae is None else {"models": sae.models, "normalize_features": sae.normalize_features}
            harness.check(want["cfg"]["sae_config"] == sent_sae and want["cfg"]["sequence"] == config.sequence,
                          "logits sends other settings than the caller's", check="esmc logits settings are sent",
                          expected=sent_sae, got=want["cfg"]["sae_config"],
                          why="A setting that is not sent is replaced by the server's default without a word.")
            floats = [got.logits.sequence, got.embeddings, got.hidden_states] + list((got.sae_outputs or {}).values())
            harness.check(all(t is None or t.dtype == torch.float32 for t in floats),
                          "logits returns reduced-precision tensors", check="esmc logits are float32",
                          expected="float32", got=[None if t is None else str(t.dtype) for t in floats],
                          why="The client promises float32 results; half-precision tensors fail in ordinary CPU maths.")
            harness.check(same(got.logits.sequence, want["logits"].get("sequence"))
                          and same(got.embeddings, want["emb"]) and same(got.hidden_states, want["hid"])
                          and same(got.sae_outputs, want["feats"]),
                          "logits returns other values than the reply holds", check="esmc logits keep the reply",
                          expected=plain([want["logits"].get("sequence"), want["emb"], want["feats"]]),
                          got=plain([got.logits.sequence, got.embeddings, got.sae_outputs]), why=WHY)
            agree(got, twin, "esmc logits")
            return
        harness.check(same(got, want), f"{call} returns other values than the reply holds",
                      check=f"esmc {call} keeps the reply", expected=plain(want), got=plain(got), why=WHY)
        agree(got, twin, f"esmc {call}")
    finally:
        close(client)


# --------------------------------------------------------------------------- 5. folding

FOLD_MODELS = ["esmfold2", "esmfold2-fast", "esmfold2.1", "esmfold2.1-fast", "esm3-open"]


def folding_config(p):
    config = api.FoldingConfig(
        include_pae=p.bool(), include_pair_chains_iptm=p.bool(), num_sampling_steps=p.pick([100, 1, 20]),
        num_loops=p.pick([20, 1, 3]), lm_dropout=p.pick([0.3, 0.0]), lm_mask_pct=p.pick([None, 0.0, 0.25]),
        msa_max_depth=p.pick([1024, None, 16]), msa_column_mask_rate=p.pick([0.1, 0.0]), include_embeddings=p.bool())
    harness.note("config", repr(config))
    return config


def config_wire(config, model):
    fast = model in ("esmfold2-fast", "esmfold2.1-fast") or model is None
    mask = config.lm_mask_pct if config.lm_mask_pct is not None else (0.1 if fast else 0.0)
    return {"include_distogram": False, "include_pae": config.include_pae,
            "include_pair_chains_iptm": config.include_pair_chains_iptm,
            "num_sampling_steps": config.num_sampling_steps, "num_loops": config.num_loops,
            "lm_dropout": config.lm_dropout, "lm_mask_pct": mask, "msa_max_depth": config.msa_max_depth,
            "msa_column_mask_rate": config.msa_column_mask_rate, "include_embeddings": config.include_embeddings}


def fold_inputs(p):
    """What to fold: a plain sequence or named chains, and the residues to measure."""
    chains = [esmgen.sequence(p, p.int(1, 5)) for _ in range(p.int(1, 3))]
    named = p.bool()
    harness.feature("fold input", "chains" if named else "sequence", len(chains))
    kwargs = {}
    if named:
        kwargs["chains"] = [api.ChainInput(id="ABC"[i], sequence=s) for i, s in enumerate(chains)]
    else:
        kwargs["sequence"] = p.pick(["|", ":"]).join(chains) if p.bool() else "|".join(chains)
    if p.bool():
        refs = []
        for _ in range(p.int(1, 3)):
            c = p.int(0, len(chains) - 1)
            refs.append(api.ResidueRef(position=p.int(1, len(chains[c])), chain="ABC"[c]))
        kwargs["residues_of_interest"] = refs
        if len(chains) > 1 and p.bool():
            kwargs["interface_chain_id"] = "ABC"[p.int(0, len(chains) - 1)]
    harness.note("fold input", repr(kwargs))
    return chains, kwargs


def alignment(p, query: str):
    """A small alignment whose first row is ``query``, or None."""
    if p.int(0, 2):
        return None
    rows = [query]
    for _ in range(p.int(0, 3)):
        rows.append("".join(p.pick([c, "-", "A"]) for c in query))
    harness.note("alignment", rows)
    return MSA.from_sequences(rows)


def fold_reply(body, plddt_gaps: bool = True):
    """The stand-in's fold: every number is a function of the request, so it can be checked."""
    if "chains" in body:
        chains = [c["sequence"] for c in body["chains"]]
        raw = "|".join(chains)
    else:
        raw = body["sequence"]
        chains = raw.replace(":", "|").split("|")
    n = len(raw)
    coordinates = [[[None, None, None] if raw[i] in "|:" else [float(i), float(a), 0.5] for a in range(37)] for i in range(n)]
    plddt = [None if raw[i] in "|:" and plddt_gaps else round(0.5 + i / 100, 4) for i in range(n)]
    out = {"sequence": raw, "coordinates": coordinates, "plddt": plddt, "ptm": 0.25 + len(chains) / 10,
           "chains": ["ABC"[i] for i in range(len(chains))],
           "chain_plddt": [[None if j == 0 and len(c) > 2 else round(0.9 - j / 100, 4) for j in range(len(c))] for c in chains],
           "residue_index": list(range(1, n + 1)), "entity_id": [0] * n,
           "_model": body.get("model")}
    if body.get("include_pae"):
        out["pae"] = [[float(abs(i - j)) for j in range(n)] for i in range(n)]
    if body.get("include_pair_chains_iptm"):
        out["pair_chains_iptm"] = [[round(0.1 * (i + j), 3) for j in range(len(chains))] for i in range(len(chains))]
        out["interface_ptm"] = 0.6
    if body.get("include_embeddings"):
        out["output_embedding_sequence"] = [[float(i), None] for i in range(n)]
    refs = body.get("residues_of_interest")
    if refs is not None:
        out["resolved_residues"] = [
            {"chain": r["chain"], "position": r["position"],
             "residue": chains["ABC".index(r["chain"])][r["position"] - 1], "added_by_newer_server": 1} for r in refs]
        out["residue_plddt"] = [None if i == 1 else 0.75 for i in range(len(refs))]
        out["residue_geometry"] = {"max_ca_distance_angstrom": None if len(refs) < 2 else 4.5,
                                   "pairwise_ca_distances_angstrom": [
                                       {"i": 0, "j": j, "distance_angstrom": 4.5} for j in range(1, len(refs))]}
        if body.get("interface_chain_id") is not None or len(chains) > 1:
            out["min_distances_to_interface_angstrom"] = [3.0 + i for i in range(len(refs))]
        out["residue_relative_sasa"] = None if len(refs) == 3 else [0.5] * len(refs)
    return out


def nan_tensor(values):
    return torch.tensor(np.asarray([[np.nan if v is None else v for v in row] if isinstance(row, list) else
                                    (np.nan if row is None else row) for row in values], dtype=np.float32))


def fold_expected(chains, kwargs, config):
    """The protein a fold of ``chains`` must come back as, built without the client."""
    if "chains" in kwargs:
        raw = "|".join(chains)
    else:
        raw = kwargs["sequence"]
    n = len(raw)
    coordinates = torch.full((n, 37, 3), float("nan"))
    for i in range(n):
        if raw[i] not in "|:":
            for a in range(37):
                coordinates[i, a] = torch.tensor([float(i), float(a), 0.5])
    want = api.ESMProtein(
        sequence=raw.replace(":", "|"), coordinates=coordinates,
        plddt=torch.tensor([float("nan") if raw[i] in "|:" else round(0.5 + i / 100, 4) for i in range(n)]),
        ptm=torch.tensor(0.25 + len(chains) / 10),
        chains=["ABC"[i] for i in range(len(chains))],
        chain_plddt=[torch.tensor([float("nan") if j == 0 and len(c) > 2 else round(0.9 - j / 100, 4) for j in range(len(c))])
                     for c in chains],
        residue_index=torch.arange(1, n + 1, dtype=torch.float32), entity_id=torch.zeros(n),
    )
    if config.include_pae:
        want.pae = torch.tensor([[float(abs(i - j)) for j in range(n)] for i in range(n)])
    if config.include_pair_chains_iptm:
        want.pair_chains_iptm = torch.tensor([[round(0.1 * (i + j), 3) for j in range(len(chains))] for i in range(len(chains))])
        want.interface_ptm = torch.tensor(0.6)
    if config.include_embeddings:
        want.output_embedding_sequence = torch.tensor([[float(i), float("nan")] for i in range(n)])
    refs = kwargs.get("residues_of_interest")
    if refs is not None:
        many = len(chains) > 1 or kwargs.get("interface_chain_id") is not None
        want.residue_metrics = api.ResidueMetrics(
            resolved=[api.ResolvedResidue(chain=r.chain, position=r.position,
                                          residue=chains["ABC".index(r.chain)][r.position - 1]) for r in refs],
            plddt=[None if i == 1 else 0.75 for i in range(len(refs))],
            geometry=api.ResidueGeometry(
                max_ca_distance_angstrom=None if len(refs) < 2 else 4.5,
                pairwise_ca_distances_angstrom=[{"i": 0, "j": j, "distance_angstrom": 4.5} for j in range(1, len(refs))]),
            min_distances_to_interface_angstrom=[3.0 + i for i in range(len(refs))] if many else [],
            relative_sasa=None if len(refs) == 3 else [0.5] * len(refs),
        )
    return want


def fold_setup(kwargs, config, model) -> list[str]:
    args = ", ".join(f"{k}={v!r}" for k, v in kwargs.items())
    args = args.replace("ChainInput(", "api.ChainInput(").replace("ResidueRef(", "api.ResidueRef(")
    return [f"client = forge.SequenceStructureForgeInferenceClient(model={model!r}, url='http://stand-in.invalid', token='token')",
            f"kwargs = dict({args})", f"config = api.{config!r}"]


def complex_state(p):
    """The state of a small folded complex, as the fold_all_atom reply carries it."""
    count = p.int(1, 2)
    chains = []
    for i in range(count):
        length = p.int(1, 4)
        seq = esmgen.sequence(p, length)
        xyz = np.asarray(p.floats(length * 37 * 3, -20.0, 20.0), dtype=np.float32).reshape(length, 37, 3)
        chains.append(ProteinChain.from_atom37(xyz, sequence=seq, chain_id="AB"[i], entity_id=i + 1))
    mc = MolecularComplex.from_protein_complex(ProteinComplex.from_chains(chains))
    return mc, sum(len(c) for c in chains)


def folding(p):
    """fold, inverse_fold and fold_all_atom send every setting and keep every score."""
    call = p.pick(["fold", "inverse_fold", "fold_all_atom"])
    style = p.pick(STYLES)
    model = p.pick(FOLD_MODELS)
    override = p.pick([None, None, "esmfold2", "esmfold2-fast"])
    used = override if override is not None else model
    harness.feature("folding", call, style)
    harness.setting("reply format", style, "json")
    harness.note("model", used)
    server = Server(style)
    client = connect(SequenceStructureForgeInferenceClient(model=model, url=URL, token="token",
                                                           min_retry_wait=0, max_retry_wait=0), server)
    try:
        if call == "fold":
            config = folding_config(p)
            chains, kwargs = fold_inputs(p)
            server.reply = lambda endpoint, body, headers: fold_reply(body)
            disable_cache = p.bool()
            msa = alignment(p, "".join(chains)) if len(chains) == 1 else None
            if msa is not None:
                kwargs["msa"] = msa
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                got, twin = both(client, "fold", config=config, model_name=override, disable_cache=disable_cache, **kwargs)
            reproducer("client.fold(config=config, **kwargs)", server.sent[0] if server.sent else None,
                       fold_setup(kwargs, config, used))
            harness.check(not isinstance(got, api.ESMProteinError), "fold returns an error for a reply the server sent",
                          check="fold succeeds", expected="a result", got=repr(got)[:300], why=WHY)
            path, body, headers = server.calls[0]
            want_wire = config_wire(config, used)
            seen = {k: body.get(k, "missing") for k in want_wire}
            harness.check(seen == want_wire and body.get("model") == used and path == "/api/v1/fold",
                          "fold sends other settings than the caller's", check="fold sends the settings",
                          expected={**want_wire, "model": used}, got={**seen, "model": body.get("model")},
                          why="A setting that is not sent is replaced by the server's default, and the fold differs "
                              "from the one the caller configured.")
            harness.check((headers.get("x-disable-cache") == "true") == disable_cache,
                          "fold sends the wrong cache setting", check="fold cache header",
                          expected=disable_cache, got=headers.get("x-disable-cache"),
                          why="A cached fold is returned for a caller who asked for a fresh one, or the other way round.")
            if kwargs.get("msa") is not None:
                sent_msa = decompress_state_dict(body["msa"]) if isinstance(body.get("msa"), str) else body.get("msa")
                harness.check(sent_msa == {"sequences": kwargs["msa"].sequences},
                              "fold sends another alignment than the caller's", check="fold sends the alignment",
                              expected=kwargs["msa"].sequences, got=sent_msa,
                              why="The alignment steers the fold. Rows that are lost or changed give a worse "
                                  "structure with no error.")
            else:
                harness.check("msa" in body and body["msa"] is None, "fold sends an alignment the caller did not give",
                              check="fold sends no alignment", expected=None, got=body.get("msa"), why=WHY)
            refs = kwargs.get("residues_of_interest")
            harness.check(body.get("residues_of_interest") == (None if refs is None else
                                                               [{"position": r.position, "chain": r.chain} for r in refs])
                          and body.get("interface_chain_id") == kwargs.get("interface_chain_id"),
                          "fold sends other residues than the caller named", check="fold sends the residues",
                          expected=repr(refs), got=body.get("residues_of_interest"), why=WHY)
            want = fold_expected(chains, kwargs, config)
            harness.check(same(got, want), "fold returns other values than the reply holds",
                          check="fold keeps the reply", expected=plain(want), got=plain(got), why=WHY)
            agree(got, twin, "fold")
            with harness.rejects(strict=True) as r:
                folded = got.to_protein_complex()
            if r.ok:
                parts = list(folded.chain_iter())
                harness.check([c.sequence for c in parts] == chains and [c.chain_id for c in parts] == got.chains,
                              "a folded protein converts to a complex with other chains than were folded",
                              check="folded chains convert", expected=[chains, got.chains],
                              got=[[c.sequence for c in parts], [c.chain_id for c in parts]],
                              why="The complex is what gets written to a file, so a chain with the wrong name or "
                                  "residues is saved as the prediction.")
        elif call == "inverse_fold":
            length = p.int(1, 6)
            xyz = coords(p, length)
            if xyz is None:
                xyz = torch.zeros(length, 37, 3)
            config = api.InverseFoldingConfig(invalid_ids=[p.int(0, 30) for _ in range(p.int(0, 2))],
                                              temperature=p.pick([0.1, 0.0, 1.0]))
            partial = esmgen.sequence(p, length) if p.bool() else None
            seen = {}

            def reply(endpoint, body, headers):
                seen.update(body)
                return {"sequence": "".join("G" if row[1][0] is None else "A" for row in body["coordinates"]),
                        "_endpoint": endpoint}

            server.reply = reply
            got, twin = both(client, "inverse_fold", xyz, config, sequence=partial, model_name=override)
            reproducer(f"client.inverse_fold(coordinates, api.{config!r})", server.sent[0] if server.sent else None,
                       [f"client = forge.SequenceStructureForgeInferenceClient(model={used!r}, url='http://stand-in.invalid', token='token')",
                        tensor_text("coordinates", xyz)])
            harness.check(not isinstance(got, api.ESMProteinError), "inverse_fold returns an error for a reply the server sent",
                          check="inverse_fold succeeds", expected="a result", got=repr(got)[:300], why=WHY)
            want_seq = "".join("G" if bool(torch.isnan(xyz[i, 1, 0])) else "A" for i in range(length))
            harness.check(got.sequence == want_seq, "inverse_fold sends other coordinates than the caller's",
                          check="inverse_fold sends the coordinates", expected=want_seq, got=got.sequence,
                          why="A missing residue sent as present, or the other way round, changes the designed sequence.")
            want_cfg = {"invalid_ids": list(config.invalid_ids), "temperature": config.temperature}
            harness.check(seen.get("inverse_folding_config") == want_cfg and seen.get("sequence") == partial
                          and seen.get("model") == used,
                          "inverse_fold sends other settings than the caller's", check="inverse_fold sends the settings",
                          expected=want_cfg, got=seen.get("inverse_folding_config"), why=WHY)
            agree(got, twin, "inverse_fold")
        else:
            config = folding_config(p)
            sequences = []
            for i in range(p.int(1, 3)):
                kind = p.pick(["protein", "protein", "rna", "dna", "ligand"])
                cid = "ABC"[i] if p.bool() else ["ABC"[i], "DEF"[i]]
                if kind == "protein":
                    seq = esmgen.sequence(p, p.int(1, 5))
                    mods = [Modification(position=p.int(1, len(seq)), ccd=p.pick(["SEP", "MSE"]))] if p.int(0, 3) == 0 else None
                    sequences.append(ProteinInput(id=cid, sequence=seq, modifications=mods))
                elif kind == "rna":
                    sequences.append(RNAInput(id=cid, sequence="".join(p.pick("ACGU") for _ in range(p.int(1, 5)))))
                elif kind == "dna":
                    sequences.append(DNAInput(id=cid, sequence="".join(p.pick("ACGT") for _ in range(p.int(1, 5)))))
                elif p.bool():
                    sequences.append(LigandInput(id=cid, smiles=p.pick(["CCO", "c1ccccc1", "O"])))
                else:
                    sequences.append(LigandInput(id=cid, ccd=[p.pick(["ATP", "HEM", "NAG"])]))
            spi = StructurePredictionInput(sequences=sequences)
            harness.note("complex", repr(spi))
            mc, tokens_n = complex_state(p)
            state = mc.state_dict()  # half precision by design, so the reply is what is compared
            positions = torch.tensor(state["atom_positions"], dtype=torch.float32)
            plddt = [None if i == 0 and tokens_n > 1 else round(0.4 + i / 50, 3) for i in range(tokens_n)]
            seen = {}

            def reply(endpoint, body, headers):
                seen.update(body)
                out = {"complex": state, "plddt": plddt, "ptm": 0.7, "interface_ptm": 0.3, "_endpoint": endpoint}
                if body.get("include_pae"):
                    out["pae"] = [[None if i == j else 1.5 for j in range(tokens_n)] for i in range(tokens_n)]
                if body.get("include_pair_chains_iptm"):
                    out["pair_chains_iptm"] = [[0.2]]
                return out

            server.reply = reply
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with harness.rejects(strict=True) as r:
                    got, twin = both(client, "fold_all_atom", spi, config=config, model_name=override)
            if not r.ok:
                return
            harness.code(f"client = forge.SequenceStructureForgeInferenceClient(model={used!r}, url='http://stand-in.invalid', token='token')",
                         f"got = client.fold_all_atom({spi!r}, config=api.{config!r})",
                         imports=IMPORTS + ["from esm.utils.structure.input_builder import *"])
            harness.check(not isinstance(got, api.ESMProteinError), "fold_all_atom returns an error for a reply the server sent",
                          check="fold_all_atom succeeds", expected="a result", got=repr(got)[:300], why=WHY)
            want_wire = config_wire(config, used)
            sent = {k: seen.get(k, "missing") for k in want_wire}
            harness.check(sent == want_wire and seen.get("model") == used,
                          "fold_all_atom sends other settings than the caller's",
                          check="fold_all_atom sends the settings", expected={**want_wire, "model": used},
                          got={**sent, "model": seen.get("model")},
                          why="A setting that is not sent is replaced by the server's default, and the fold differs "
                              "from the one the caller configured.")
            wire = seen["all_atom_input"]["sequences"]
            want_seqs = []
            for s in sequences:
                if isinstance(s, LigandInput):
                    want_seqs.append({"smiles": s.smiles, "id": s.id, "ccd": s.ccd, "type": "ligand"})
                    continue
                kind = {ProteinInput: "protein", RNAInput: "rna", DNAInput: "dna"}[type(s)]
                entry = {"sequence": s.sequence, "id": s.id, "type": kind}
                if getattr(s, "modifications", None):
                    entry["modifications"] = [{"position": m.position, "ccd": m.ccd} for m in s.modifications]
                if hasattr(s, "msa"):
                    entry["msa"] = None
                want_seqs.append(entry)
            harness.check(wire == want_seqs, "fold_all_atom sends another complex than the caller's",
                          check="fold_all_atom sends the complex", expected=want_seqs, got=wire,
                          why="A chain, ligand or modification that is not sent is missing from the predicted complex.")
            harness.check(same(got.plddt, nan_tensor(plddt)) and got.ptm == 0.7 and got.iptm == 0.3
                          and (got.pae is None) == (not config.include_pae)
                          and same(got.complex.atom_positions, positions)
                          and list(got.complex.sequence) == list(mc.sequence),
                          "fold_all_atom returns other values than the reply holds",
                          check="fold_all_atom keeps the reply", expected=plain([plddt, 0.7, 0.3]),
                          got=plain([got.plddt, got.ptm, got.iptm]), why=WHY)
            harness.check(same(got.plddt, twin.plddt) and same(got.complex.atom_positions, twin.complex.atom_positions)
                          and same(got.pae, twin.pae),
                          "fold_all_atom and its async twin return different results",
                          check="fold_all_atom matches async", expected=plain(got.plddt), got=plain(twin.plddt), why=WHY_ASYNC)
    finally:
        close(client)


# --------------------------------------------------------------------------- 6. errors

RETRIED = [429, 500, 502, 503, 504]
# The state of a one-chain complex, for replies that must hold one.
STATE = MolecularComplex.from_protein_complex(ProteinComplex.from_chains(
    [ProteinChain.from_atom37(np.zeros((3, 37, 3), dtype=np.float32), sequence="ACD", chain_id="A")])).state_dict()
FINAL = [400, 401, 403, 404, 413, 422]


def errors(p):
    """Failures come back with the server's status, and only temporary ones are retried."""
    attempts = p.int(1, 4)
    failures = [p.pick(RETRIED + FINAL) for _ in range(p.int(0, 4))]
    call = p.pick(["fold", "encode", "decode", "status", "logits", "inverse_fold", "fold_all_atom", "esm3_encode",
                   "esm3_decode", "esm3_generate", "esm3_generate_tensor", "esm3_forward_and_sample", "esm3_logits"])
    harness.feature("errors", call, len(failures), attempts)
    harness.note("failures before a success", failures)
    harness.setting("max_retry_attempts", attempts, 3)
    # What the stand-in sends: every failure that is retried, then a success or the first final failure.
    want_calls, want_code = 0, None
    for code in failures:
        want_calls += 1
        if code in FINAL or want_calls == attempts:
            want_code = code
            break
    else:
        want_calls += 1
    results = []
    for mode in ("blocking", "async"):
        server = Server("json", failures)
        if call == "fold":
            client = connect(SequenceStructureForgeInferenceClient(model="esmfold2", url=URL, token="token", min_retry_wait=0,
                                                                   max_retry_wait=0, max_retry_attempts=attempts), server)
            server.reply = lambda endpoint, body, headers: fold_reply(body)
            args, name = ("ACD",), "fold"
        elif call in ("inverse_fold", "fold_all_atom"):
            client = connect(SequenceStructureForgeInferenceClient(model="esmfold2", url=URL, token="token", min_retry_wait=0,
                                                                   max_retry_wait=0, max_retry_attempts=attempts), server)
            server.reply = lambda endpoint, body, headers: {"sequence": "ACD", "complex": json.loads(json.dumps(STATE))}
            name = call
            args = (torch.zeros(3, 37, 3), api.InverseFoldingConfig()) if call == "inverse_fold" else (
                StructurePredictionInput(sequences=[ProteinInput(id="A", sequence="ACD")]),)
        elif call == "status":
            client = connect(ForgeBatchClient(url=URL, token="token", min_retry_wait=0, max_retry_wait=0,
                                              max_retry_attempts=attempts), server)
            server.reply = lambda endpoint, body, headers: {"task_id": body["task_id"], "status": "queued"}
            args, name = ("task-1",), "get_status"
        elif call.startswith("esm3"):
            client = connect(ESM3ForgeInferenceClient("esm3-open", url=URL, token="token", min_retry_wait=0,
                                                      max_retry_wait=0, max_retry_attempts=attempts), server)
            track = {"tokens": [1, 2, 3], "logprobs": [0.0] * 3, "entropy": [0.0] * 3, "topk_logprobs": None, "topk_tokens": None}
            outputs = {"sequence": "ACD", "secondary_structure": None, "sasa": None, "function": None, "coordinates": None,
                       "plddt": None, "ptm": None, "pae": None, "crmsd": None, "globularity": None, "interface_ptm": None,
                       "structure": None, "residue_annotation": None}
            server.reply = lambda endpoint, body, headers: {
                "outputs": dict(outputs, sequence=[1, 2, 3]) if endpoint in ("encode", "generate_tensor") else outputs,
                "potential_sequence_of_concern": False, "sequence": track, "structure": None, "secondary_structure": None,
                "sasa": None, "function": None,
                "embeddings": None if endpoint == "logits" else {"per_residue": None, "sequence": None},
                "logits": {"sequence": [[0.0, 1.0]] * 3}, "hidden_states": None, "mean_embedding": None,
                "mean_hidden_state": None}
            name = call[5:]
            tensor = api.ESMProteinTensor(sequence=torch.tensor([1, 2, 3]))
            args = {"encode": (api.ESMProtein(sequence="ACD"),), "decode": (tensor,),
                    "generate": (api.ESMProtein(sequence="A_D"), api.GenerationConfig(track="sequence", num_steps=1)),
                    "generate_tensor": (tensor, api.GenerationConfig(track="sequence", num_steps=1)),
                    "forward_and_sample": (tensor, api.SamplingConfig(sequence=api.SamplingTrackConfig())),
                    "logits": (tensor, api.LogitsConfig(sequence=True), False)}[name]
            name = "generate" if name == "generate_tensor" else name
        else:
            client = connect(ESMCForgeInferenceClient("esmc-300m-2024-12", url=URL, token="token", min_retry_wait=0,
                                                      max_retry_wait=0, max_retry_attempts=attempts), server)
            server.reply = lambda endpoint, body, headers: {
                "outputs": {"sequence": [1, 2, 3] if endpoint == "encode" else "ACD"},
                "potential_sequence_of_concern": False, "logits": {"sequence": [[0.0, 1.0]] * 3}, "embeddings": None,
                "hidden_states": None, "mean_embedding": None, "mean_hidden_state": None, "sae_outputs": None}
            args = (api.ESMProtein(sequence="ACD"),) if call == "encode" else (api.ESMProteinTensor(sequence=torch.tensor([1, 2, 3])),)
            if call == "logits":
                args += (api.LogitsConfig(sequence=True), False)
            name = call
        try:
            with contextlib.redirect_stdout(io.StringIO()):  # every retry prints a line
                try:
                    if mode == "blocking":
                        out = getattr(client, name)(*args)
                    else:
                        out = asyncio.run(getattr(client, "async_" + name)(*args))
                except api.ESMProteinError as error:  # the status call raises its errors
                    out = error
        finally:
            close(client)
        results.append(out)
        harness.code(f"statuses = {failures!r}",
                     "def answer(request):",
                     "    if statuses:",
                     "        return httpx.Response(statuses.pop(0), text='stand-in failure')",
                     "    return httpx.Response(200, json={'outputs': {'sequence': [1, 2, 3]}, 'potential_sequence_of_concern': False})",
                     f"client = forge.ESMCForgeInferenceClient('esmc-300m-2024-12', url='http://stand-in.invalid', token='token', "
                     f"min_retry_wait=0, max_retry_wait=0, max_retry_attempts={attempts})",
                     "client._client = httpx.Client(transport=httpx.MockTransport(answer))",
                     "got = client.encode(api.ESMProtein(sequence='ACD'))  # the harness drew: " + call,
                     imports=IMPORTS) if mode == "blocking" else None
        got_code = out.error_code if isinstance(out, api.ESMProteinError) else None
        harness.check(got_code == want_code, f"the {mode} {call} call reports the wrong outcome of a failed request",
                      check="failure status is kept", expected=want_code, got=repr(out)[:200],
                      why="The status tells the caller whether to fix the request, wait or give up. A failure "
                          "returned as a success, or with another status, hides that.")
        harness.check(len(server.calls) == want_calls,
                      f"the {mode} {call} call sends the wrong number of requests after failures",
                      check="retry count", expected=want_calls, got=len(server.calls),
                      why="A temporary failure must be retried as often as max_retry_attempts says, and a final "
                          "one not at all: every extra request is billed or rate limited.")
    if call != "fold_all_atom":  # its result holds a complex, which the checks above already compared by outcome
        agree(results[0], results[1], f"a failing {call}")
    if call == "esm3_generate" and not failures:
        # A batch of generations is the same calls side by side.
        server = Server("json")
        server.reply = lambda endpoint, body, headers: {"outputs": dict(
            sequence=body["inputs"]["sequence"], secondary_structure=None, sasa=None, function=None, coordinates=None,
            plddt=None, ptm=None, pae=None, crmsd=None, globularity=None, interface_ptm=None)}
        client = connect(ESM3ForgeInferenceClient("esm3-open", url=URL, token="token", min_retry_wait=0, max_retry_wait=0), server)
        inputs = [api.ESMProtein(sequence=esmgen.sequence(p, p.int(1, 5))) for _ in range(p.int(1, 4))]
        configs = [api.GenerationConfig(track="sequence", num_steps=1) for _ in inputs]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                many = client.batch_generate(inputs, configs)
                twin = asyncio.run(client.async_batch_generate(inputs, configs))
        finally:
            close(client)
        want = [i.sequence for i in inputs]
        harness.check([m.sequence for m in many] == want and [m.sequence for m in twin] == want,
                      "batch_generate returns its results in another order than its inputs",
                      check="batch_generate order", expected=want, got=[m.sequence for m in many],
                      why="Results are matched to inputs by position, so a result in the wrong place belongs "
                          "to another protein.")


# --------------------------------------------------------------------------- 7. batch


class Batches:
    """The stand-in's batch service: tasks finish after a number of polls."""

    def __init__(self, p, clock: Clock) -> None:
        self.clock = clock
        self.tasks: list[dict] = []
        self.batch_id = "batch-1"
        self.polls = 0
        self.cancels: list[dict] = []
        self.listing = p.pick(["batch", "batch", "tasks", "legacy"])
        self.delivery = p.pick(["inline", "url", "status"])
        self.page_limit = p.pick([None, 1, 2])
        self.ends = [p.pick(["done", "done", "done", "failed", "cancelled"]) for _ in range(8)]
        self.needs = [p.int(0, 4) for _ in range(8)]
        self.order = p.pick(["submitted", "reversed"])
        self.results: dict[str, dict] = {}

    def state(self, task) -> str:
        if task["cancelled"]:
            return "cancelled"
        return task["end"] if self.polls >= task["need"] else "in_progress"

    def entry(self, task, with_response: bool) -> dict:
        state = self.state(task)
        out = {"task_id": task["id"], "status": state}
        if state == "failed":
            out["error"] = "stand-in failure"
        if state == "done" and with_response:
            if self.delivery == "url":
                out["response"] = f"https://results.invalid/{task['id']}"
            else:
                out["response"] = task["result"]
        return out

    def __call__(self, endpoint: str, body, headers):
        if endpoint.startswith("https://") or body is None:
            return httpx.Response(404, text="not found")
        if endpoint == "batch/submit":
            payload = body["payload"]
            for i, item in enumerate(payload):
                self.tasks.append({"id": f"task-{i}", "end": self.ends[i % 8], "need": self.needs[i % 8],
                                   "cancelled": False, "request": item,
                                   "result": fold_reply(item) if "sequence" in item or "chains" in item else {}})
            if self.listing == "legacy" and len(payload) == 1:
                return {"task_id": "task-0"}
            if self.listing == "tasks" and len(payload) == 1:
                return {"batch_id": self.batch_id, "task_id": "task-0", "total_items": 1}
            return {"batch_id": self.batch_id, "total_items": len(payload)}
        if endpoint == "batch/status":
            self.polls += 1
            task = next(t for t in self.tasks if t["id"] == body["task_id"])
            return self.entry(task, True)
        if endpoint == "batch/cancel":
            self.cancels.append(dict(body))
            for t in self.tasks:
                if self.state(t) == "in_progress":
                    t["cancelled"] = True
            return {"cancelled": True}
        if endpoint == "batch/list":
            if not body.get("include_responses"):
                self.polls += 1
            counts: dict[str, int] = {}
            for t in self.tasks:
                counts[self.state(t)] = counts.get(self.state(t), 0) + 1
            running = counts.get("in_progress", 0)
            out = {"batch_id": self.batch_id, "endpoint": "fold", "counts": counts, "total": len(self.tasks),
                   "status": "in_progress" if running else "done"}
            if body.get("include_responses"):
                tasks = self.tasks[::-1] if self.order == "reversed" else self.tasks
                start = int(body.get("cursor") or 0)
                limit = body.get("limit") or len(tasks)
                if self.page_limit is not None:
                    limit = min(limit, self.page_limit)
                page = tasks[start:start + limit]
                out["items"] = [self.entry(t, self.delivery != "status") for t in page]
                out["cursor"] = str(start + limit) if start + limit < len(tasks) else None
            return out
        return httpx.Response(404, text="unknown endpoint")


def batch(p):
    """A batch returns one result per request, in listing order, and waits no longer than asked."""
    count = p.int(1, 4)
    as_list = count > 1 or p.bool()
    config = folding_config(p)
    inputs = [fold_inputs(p) for _ in range(count)]
    timeout = harness.setting("timeout", p.pick([1800, 1, 7, 30, 120]), 1800)
    interval = harness.setting("poll_interval", p.pick([None, 1, 5, 60]), None)
    ceiling = harness.setting("poll_max_interval", p.pick([None, 5, 60, 300]), None)
    cancel = harness.setting("cancel_on_timeout", p.bool(), True)
    page_size = harness.setting("page_size", p.pick([100, 1, 2]), 100)
    concurrency = harness.setting("max_concurrency", p.pick([8, 1, 2]), 8)
    model = p.pick(["esmfold2", "esmfold2-fast"])
    seed_bytes = p.bytes(24)
    outcomes = []
    for mode in ("blocking", "async"):
        clock = Clock()
        service = Batches(harness.Params(seed_bytes), clock)
        harness.feature("batch", service.listing, service.delivery, service.order, count)
        server = Server("json")

        def reply(endpoint, body, headers, service=service):
            return service(endpoint, body, headers)

        server.reply = reply

        def routed(request: httpx.Request, server=server, service=service) -> httpx.Response:
            if request.method == "GET":  # the download of a stored result
                task = next(t for t in service.tasks if request.url.path.endswith("/" + t["id"]))
                return httpx.Response(200, json=task["result"])
            return server(request)

        client = ForgeBatchClient(url=URL, token="token", model=model, min_retry_wait=0, max_retry_wait=0)
        client._batch_client._client = httpx.Client(transport=httpx.MockTransport(routed))
        client._batch_client._async_client = httpx.AsyncClient(transport=httpx.MockTransport(routed))
        requests = [api.FoldRequest(config=config if i % 2 else None, **kwargs) for i, (_, kwargs) in enumerate(inputs)]
        kwargs = dict(timeout=timeout, poll_interval=interval, poll_max_interval=ceiling, cancel_on_timeout=cancel,
                      page_size=page_size, max_concurrency=concurrency)
        real_time, real_asyncio = base_forge_client.time, base_forge_client.asyncio
        base_forge_client.time, base_forge_client.asyncio = clock, _Asyncio(clock)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with harness.rejects(ValueError, strict=True) as r:
                    if as_list:
                        args = (requests,)
                        extra = {"config": config}
                    else:
                        args = ()
                        extra = {"config": config, **inputs[0][1]}
                    if mode == "blocking":
                        out = client.fold.run(*args, **kwargs, **extra)
                    else:
                        out = asyncio.run(client.fold.async_run(*args, **kwargs, **extra))
        finally:
            base_forge_client.time, base_forge_client.asyncio = real_time, real_asyncio
            close(client)
        if not r.ok:
            # The only refusal these settings allow is a ceiling below its interval.
            harness.check(interval is not None and ceiling is not None and ceiling < interval,
                          "a batch with valid settings is refused", check="batch settings accepted",
                          expected="a run", got=repr(r.error), why=WHY)
            return
        if mode == "blocking":
            harness.code(
                f"client = forge.ForgeBatchClient(url='http://stand-in.invalid', token='token', model={model!r})",
                f"# the stand-in lists by {service.listing}, delivers results {service.delivery}, order {service.order}",
                f"requests = {[kw for _, kw in inputs]!r}",
                f"got = client.fold.run([api.FoldRequest(**r) for r in requests], timeout={timeout}, "
                f"poll_interval={interval}, poll_max_interval={ceiling}, cancel_on_timeout={cancel}, "
                f"page_size={page_size}, max_concurrency={concurrency})",
                imports=IMPORTS)
        slept = sum(clock.sleeps)
        harness.check(slept <= timeout + 1e-6 and all(s >= 0 for s in clock.sleeps),
                      "waiting for a batch sleeps past its time limit", check="wait respects the timeout",
                      expected=timeout, got=clock.sleeps,
                      why="A caller who allows 30 seconds must get the answer or a timeout after 30 seconds.")
        first = interval if interval is not None else base_forge_client.DEFAULT_POLL_INTERVAL
        top = max(first, ceiling) if ceiling is not None else max(first, 30)
        harness.check(all(s <= top + 1e-6 for s in clock.sleeps),
                      "a batch is polled less often than the ceiling allows", check="poll ceiling",
                      expected=top, got=clock.sleeps,
                      why="The ceiling is the longest a finished batch may sit unnoticed.")
        finished = all(service.state(t) != "in_progress" for t in service.tasks)
        if isinstance(out, BatchError) and not isinstance(out, BatchTimeoutError) and out.error_code == 408:
            harness.feature("batch", "timeout-like")
        if isinstance(out, BatchTimeoutError):
            harness.feature("batch", "timeout", cancel)
            harness.check(slept >= timeout - 1e-6, "a batch times out before its time limit",
                          check="timeout not early", expected=timeout, got=slept,
                          why="A batch that is given up early is paid for and thrown away.")
            harness.check(bool(service.cancels) == cancel,
                          "a timed-out batch is cancelled against the caller's setting", check="cancel_on_timeout",
                          expected=cancel, got=service.cancels,
                          why="cancel_on_timeout=False promises that the work keeps running and can be collected later.")
            harness.check(out.submission is not None and (out.submission.batch_id or out.submission.task_ids),
                          "a timeout loses the batch handle", check="timeout keeps the handle",
                          expected="a submission", got=repr(out.submission),
                          why="The handle is the only way back to work that is still running.")
            outcomes.append(("timeout", slept))
            continue
        harness.check(finished, "a batch run returns while tasks are still running",
                      check="run waits for every task", expected="all tasks finished",
                      got=[service.state(t) for t in service.tasks], why=WHY)
        harness.check(not service.cancels, "a finished batch is cancelled", check="no cancel after success",
                      expected=[], got=service.cancels, why=WHY)
        results = out if as_list else [out]
        harness.check(isinstance(results, list) and len(results) == count,
                      "a batch returns another number of results than requests", check="one result per request",
                      expected=count, got=repr(out)[:300], why=WHY)
        # A reply with a task id and no batch id (the old form) has one task and no listing.
        task_only = service.listing == "legacy" and count == 1
        listed = service.tasks[::-1] if service.order == "reversed" and not task_only else service.tasks
        want_plain = []
        for task in listed:
            index = int(task["id"].split("-")[1])
            chains, kw = inputs[index]
            state = service.state(task)
            if state == "done":
                want_plain.append(plain(fold_expected(chains, kw, requests[index].config or config)))
            else:
                want_plain.append(["error", 500 if state == "failed" else 409, task["id"], state])
        got_plain = [plain(r) for r in results]
        harness.check(same(got_plain, want_plain),
                      "a batch returns other results than its tasks produced, or in another order",
                      check="batch results match the tasks", expected=want_plain, got=got_plain,
                      why="Results are matched to requests by position. One result in the wrong place gives a "
                          "protein the structure of another.")
        for task in service.tasks:
            index = int(task["id"].split("-")[1])
            want_wire = config_wire(requests[index].config or config, model)
            seen = {k: task["request"].get(k, "missing") for k in want_wire}
            harness.check(seen == want_wire and task["request"].get("model") == model,
                          "a batch task is sent with other settings than its request",
                          check="batch sends the settings", expected=want_wire, got=seen,
                          why="The shared config fills in only requests that have none; a request's own config must win.")
        outcomes.append(("done", got_plain))
    if len(outcomes) == 2 and outcomes[0][0] == outcomes[1][0] == "done":
        harness.check(outcomes[0][1] == outcomes[1][1], "run and async_run return different results",
                      check="batch run matches async", expected=outcomes[0][1], got=outcomes[1][1], why=WHY_ASYNC)
    elif len(outcomes) == 2:
        harness.check(outcomes[0][0] == outcomes[1][0], "run and async_run disagree on whether the batch timed out",
                      check="batch timeout matches async", expected=outcomes[0], got=outcomes[1], why=WHY_ASYNC)


# --------------------------------------------------------------------------- 8. parallel


def parallel(p):
    """The parallel executor returns one result per input, in input order."""
    count = p.int(1, 6)
    workers = harness.setting("max_workers", p.pick([64, 1, 2, 8]), 64)
    attempts = harness.setting("max_attempts", p.int(1, 4), 10)
    fails = [[p.pick(RETRIED + FINAL) for _ in range(p.int(0, 3))] if p.int(0, 2) == 0 else [] for _ in range(count)]
    harness.note("failures per input", fails)
    left = [list(f) for f in fails]
    calls = [0] * count

    def work(index: int, scale: int):
        calls[index] += 1
        if left[index]:
            code = left[index].pop(0)
            error = api.ESMProteinError(code, "stand-in failure")
            if calls[index] % 2:
                return error
            raise error
        return index * scale

    limiter = AIMDRateLimiter(initial_concurrency=p.int(1, 8), min_concurrency=1, max_concurrency=8, step_up=p.int(1, 3))
    seen = [limiter.adjust_concurrency(p.bool()) for _ in range(p.int(0, 6))]
    harness.check(all(1 <= c <= 8 for c in seen), "the rate limiter leaves its concurrency bounds",
                  check="rate limiter bounds", expected="1..8", got=seen,
                  why="A concurrency of zero stops every request; one above the limit gets the account rate limited.")
    harness.code(f"failures = {fails!r}",
                 "def work(index, scale):",
                 "    if failures[index]:",
                 "        return api.ESMProteinError(failures[index].pop(0), 'stand-in failure')",
                 "    return index * scale",
                 f"with ForgeParallelExecutor(max_attempts={attempts}, max_workers={workers}, show_progress=False) as executor:",
                 f"    got = executor.execute_batch(work, list(range({count})), scale=3)",
                 imports=["import esm.sdk.api as api", "from esm.utils.forge_context_manager import ForgeParallelExecutor"])
    with ForgeParallelExecutor(max_attempts=attempts, max_workers=workers, show_progress=False) as executor:
        got = executor.execute_batch(work, list(range(count)), scale=3)
    want, want_calls = [], []
    for index, codes in enumerate(fails):
        outcome, used = index * 3, 0
        for code in codes:
            used += 1
            if code in FINAL or used == attempts:
                outcome = ("error", code)
                break
        else:
            used += 1
        want.append(outcome)
        want_calls.append(used)
    shown = [("error", g.error_code) if isinstance(g, api.ESMProteinError) else g for g in got]
    harness.check(shown == want, "the parallel executor returns results in the wrong place or with the wrong outcome",
                  check="parallel results in input order", expected=want, got=shown,
                  why="Results are matched to inputs by position, so a result in the wrong place belongs to another protein.")
    harness.check(calls == want_calls, "the parallel executor calls an input the wrong number of times",
                  check="parallel attempts", expected=want_calls, got=calls,
                  why="A final failure must not be retried, and a temporary one only max_attempts times: every "
                      "extra call is billed.")


# --------------------------------------------------------------------------- 9. handles


def small_complex(p):
    """A :class:`StructurePredictionInput` of one to three chains and ligands."""
    sequences = []
    for i in range(p.int(1, 3)):
        kind = p.pick(["protein", "protein", "rna", "dna", "ligand"])
        cid = "ABC"[i]
        if kind == "protein":
            sequences.append(ProteinInput(id=cid, sequence=esmgen.sequence(p, p.int(1, 5))))
        elif kind == "rna":
            sequences.append(RNAInput(id=cid, sequence="".join(p.pick("ACGU") for _ in range(p.int(1, 5)))))
        elif kind == "dna":
            sequences.append(DNAInput(id=cid, sequence="".join(p.pick("ACGT") for _ in range(p.int(1, 5)))))
        else:
            sequences.append(LigandInput(id=cid, ccd=[p.pick(["ATP", "HEM", "NAG"])]))
    return StructurePredictionInput(sequences=sequences)


def handles(p):
    """submit, a saved handle, wait, results, iter_results and result agree with each other."""
    endpoint = p.pick(["fold", "fold_all_atom", "fold_max_accuracy"])
    count = p.int(1, 3)
    model = "esmfold2"
    harness.feature("handles", endpoint, count)
    clock = Clock()
    service = Batches(harness.Params(p.bytes(24)), clock)
    service.ends = ["done"] * 8 if p.bool() else service.ends
    mc, tokens_n = complex_state(p)
    state = mc.state_dict()
    if endpoint == "fold":
        inputs = [fold_inputs(p) for _ in range(count)]
        requests = [api.FoldRequest(**kw) for _, kw in inputs]
        marks = None
    else:
        inputs = [small_complex(p) for _ in range(count)]
        if endpoint == "fold_all_atom":
            requests = [api.FoldAllAtomRequest(all_atom_input=spi) for spi in inputs]
        else:
            requests = [api.FoldMaxAccuracyRequest(all_atom_input=spi) for spi in inputs]
        # Every all-atom result carries the position of its request, so the order can be checked.
        marks = {}
    harness.note("requests", repr(requests))
    server = Server("json")
    submitted = {}

    def reply(ep, body, headers):
        if ep == "batch/submit":
            submitted.update(body)
        out = service(ep, body, headers)
        if ep == "batch/submit" and marks is not None:
            for i, task in enumerate(service.tasks):
                task["result"] = {"complex": json.loads(json.dumps(state)), "plddt": [0.5] * tokens_n, "ptm": i / 10}
                marks[task["id"]] = i / 10
        return out

    server.reply = reply

    def routed(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            task = next(t for t in service.tasks if request.url.path.endswith("/" + t["id"]))
            return httpx.Response(200, json=task["result"])
        return server(request)

    client = ForgeBatchClient(url=URL, token="token", model=model, min_retry_wait=0, max_retry_wait=0)
    client._batch_client._client = httpx.Client(transport=httpx.MockTransport(routed))
    client._batch_client._async_client = httpx.AsyncClient(transport=httpx.MockTransport(routed))
    handler = getattr(client, endpoint)
    real_time, real_asyncio = base_forge_client.time, base_forge_client.asyncio
    base_forge_client.time, base_forge_client.asyncio = clock, _Asyncio(clock)
    harness.code(f"client = forge.ForgeBatchClient(url='http://stand-in.invalid', token='token', model={model!r})",
                 f"# the stand-in lists by {service.listing}, delivers results {service.delivery}, order {service.order}",
                 f"submission = client.{endpoint}.submit({requests!r})",
                 f"client.{endpoint}.wait(submission)",
                 f"got = client.{endpoint}.results(submission)",
                 imports=IMPORTS + ["from esm.sdk.api import *", "from esm.utils.structure.input_builder import *"])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            submission_id = p.pick([None, "0b7a2f0e-6c1d-4a55-9d3e-2f1c8a7b6e5d"])
            if p.bool():
                submission = handler.submit(requests, disable_cache=p.bool(), submission_id=submission_id)
            else:
                submission = asyncio.run(handler.async_submit(requests, submission_id=submission_id))
            harness.check(submitted.get("endpoint") == endpoint and len(submitted.get("payload", [])) == count
                          and submitted.get("submission_id") == submission_id,
                          "submit sends another batch than the caller's", check="submit sends the batch",
                          expected=[endpoint, count, submission_id],
                          got=[submitted.get("endpoint"), len(submitted.get("payload", [])), submitted.get("submission_id")],
                          why=WHY)
            if endpoint != "fold":
                want_model = "esmfold2-2026-05-cutoff-2025" if endpoint == "fold_max_accuracy" else model
                for spi, sent in zip(inputs, submitted["payload"]):
                    ids = [seq.id for seq in spi.sequences]
                    harness.check([c["id"] for c in sent["all_atom_input"]["sequences"]] == ids
                                  and sent.get("model") == want_model,
                                  f"{endpoint} sends another complex or model than the request's",
                                  check="batch sends the complex", expected=[ids, want_model],
                                  got=[[c["id"] for c in sent["all_atom_input"]["sequences"]], sent.get("model")],
                                  why="A chain that is not sent is missing from the predicted complex.")
            # The handle is saved and restored, as a caller does between two sessions.
            restored = BatchSubmission.from_dict(json.loads(json.dumps(submission.to_dict())))
            harness.check(restored == submission, "a saved batch handle is restored as a different handle",
                          check="batch handle round trip", expected=repr(submission), got=repr(restored), why=WHY)
            waited = handler.wait(restored, timeout=10_000) if p.bool() else asyncio.run(
                handler.async_wait(restored, timeout=10_000))
            finished = all(service.state(t) != "in_progress" for t in service.tasks)
            harness.check(finished, "wait returns while tasks are still running", check="wait waits for every task",
                          expected="all tasks finished", got=[service.state(t) for t in service.tasks],
                          why="Results collected after an early return are missing the unfinished tasks.")
            if isinstance(waited, dict):
                harness.check(waited["total"] == count, "wait returns the summary of another batch",
                              check="wait summary", expected=count, got=waited, why=WHY)
            page_size, concurrency = p.pick([100, 1, 2]), p.pick([8, 1, 2])
            collected = handler.results(restored, page_size=page_size, max_concurrency=concurrency)
            streamed = list(handler.iter_results(restored, page_size=page_size, max_concurrency=concurrency))
            twin = asyncio.run(handler.async_results(restored, page_size=page_size, max_concurrency=concurrency))

            async def stream():
                return [item async for item in handler.async_iter_results(restored, page_size=page_size,
                                                                           max_concurrency=concurrency)]

            twin_streamed = asyncio.run(stream())
            task_only = restored.batch_id is None
            listed = service.tasks[::-1] if service.order == "reversed" and not task_only else service.tasks
            ids = [t["id"] for t in listed]
            harness.check([i for i, _ in streamed] == ids and [i for i, _ in twin_streamed] == ids,
                          "iter_results yields other task ids than the server lists",
                          check="iter_results ids", expected=ids, got=[i for i, _ in streamed],
                          why="The task id is how a streamed result is matched to its request.")

            def summary(result, task):
                if isinstance(result, api.ESMProteinError):
                    return plain(result)
                if marks is not None:
                    return round(float(result.ptm), 3)
                return plain(result.sequence)

            want = []
            for task in listed:
                st = service.state(task)
                if st != "done":
                    want.append(["error", 500 if st == "failed" else 409, task["id"], st])
                elif marks is not None:
                    want.append(round(marks[task["id"]], 3))
                else:
                    want.append(task["result"]["sequence"].replace(":", "|"))
            for name, got in (("results", collected), ("iter_results", [r for _, r in streamed]),
                              ("async_results", twin), ("async_iter_results", [r for _, r in twin_streamed])):
                shown = [summary(r, t) for r, t in zip(got, listed)]
                harness.check(len(got) == count and shown == want,
                              f"{name} returns other results than the tasks produced, or in another order",
                              check="collected results match the tasks", expected=want, got=shown,
                              why="Results are matched to requests by position or task id. One result in the "
                                  "wrong place gives a protein the structure of another.")
            # One result read by its task id, and the plain status and listing calls.
            task = service.tasks[p.int(0, count - 1)]
            st = service.state(task)
            for name in ("result", "async_result"):
                try:
                    one = handler.result(task["id"]) if name == "result" else asyncio.run(handler.async_result(task["id"]))
                    outcome = summary(one, task)
                except BatchError as error:
                    outcome = plain(error)
                expected = want[listed.index(task)]
                harness.check(outcome == expected, f"{name} returns another outcome than the task's",
                              check="result by task id", expected=expected, got=outcome,
                              why="A failed or cancelled task must be reported as such, not as a result.")
            status = client.get_status(task["id"])
            status_twin = asyncio.run(client.async_get_status(task["id"]))
            harness.check(status["status"] == st and status_twin["status"] == st,
                          "get_status reports another state than the task's", check="get_status state",
                          expected=st, got=[status["status"], status_twin["status"]], why=WHY)
            filters = p.pick([None, ["done"], ["failed", "cancelled"]])
            page = client.list_batch(service.batch_id, status=filters, include_responses=True, limit=p.pick([None, 1, 50]))
            page_twin = asyncio.run(client.async_list_batch(service.batch_id, include_responses=False))
            harness.check(page["total"] == count and page_twin["total"] == count and "items" in page,
                          "list_batch returns another batch", check="list_batch total", expected=count,
                          got=[page.get("total"), page_twin.get("total")], why=WHY)
            if p.bool():
                target = {"task_id": task["id"]} if p.bool() else {"batch_id": service.batch_id}
                done = client.cancel(target.get("task_id"), batch_id=target.get("batch_id")) if p.bool() else asyncio.run(
                    client.async_cancel(target.get("task_id"), batch_id=target.get("batch_id")))
                harness.check(service.cancels == [target] and done == {"cancelled": True},
                              "cancel names another task or batch than the caller's", check="cancel target",
                              expected=target, got=service.cancels,
                              why="Cancelling the wrong work throws away results that were wanted and leaves "
                                  "the unwanted work running.")
            if st == "done" or p.bool():
                with harness.rejects(BatchError, strict=True) as r:
                    final = client._batch_client.wait_for_completion(task["id"], timeout=10_000) if p.bool() else asyncio.run(
                        client._batch_client.async_wait_for_completion(task["id"], timeout=10_000))
                harness.check(r.ok == (st == "done"), "wait_for_completion reports the wrong end of a task",
                              check="wait_for_completion outcome", expected=st,
                              got="returned" if r.ok else repr(r.error),
                              why="A failed or cancelled task must raise, or its missing result is read as done.")
                if r.ok:
                    harness.check(final["task_id"] == task["id"], "wait_for_completion returns another task",
                                  check="wait_for_completion task", expected=task["id"], got=final, why=WHY)
    finally:
        base_forge_client.time, base_forge_client.asyncio = real_time, real_asyncio
        if p.bool():
            close(client)
        else:  # the documented way to close: leaving the context
            with client:
                pass
            asyncio.run(client.aclose())


# --------------------------------------------------------------------------- 10. refusals


def refusals(p):
    """A request that cannot be served is refused before anything is sent."""
    kind = p.pick(["no target", "two targets", "empty", "empty chains", "distogram", "deep alignment", "empty residues",
                   "empty complex", "max accuracy alignment", "max accuracy model", "no model", "shared field",
                   "wrong request", "no requests", "no token", "polling", "paging", "cancel target", "not a tensor"])
    harness.feature("refusal", kind)
    harness.note("refused request", kind)
    server = Server("json")
    server.reply = lambda endpoint, body, headers: fold_reply(body) if "sequence" in (body or {}) else {}
    fold_client = connect(SequenceStructureForgeInferenceClient(model="esmfold2", url=URL, token="token",
                                                                min_retry_wait=0, max_retry_wait=0), server)
    batch_client = connect(ForgeBatchClient(url=URL, token="token", model=p.pick(["esmfold2", None, " "]),
                                            min_retry_wait=0, max_retry_wait=0), server)
    spi = small_complex(p)
    calls = {
        "no target": lambda: fold_client.fold(),
        "two targets": lambda: fold_client.fold("ACD", chains=[api.ChainInput(id="A", sequence="ACD")]),
        "empty": lambda: fold_client.fold(""),
        "empty chains": lambda: fold_client.fold(chains=[]),
        "distogram": lambda: fold_client.fold("ACD", config=api.FoldingConfig(include_distogram=True)),
        "deep alignment": lambda: fold_client.fold("AC", msa=MSA.from_sequences(["AC"] * 16385)),
        "empty residues": lambda: fold_client.fold("ACD", residues_of_interest=[]),
        "empty complex": lambda: fold_client.fold_all_atom(StructurePredictionInput(sequences=[])),
        "max accuracy alignment": lambda: batch_client.fold_max_accuracy.submit(all_atom_input=StructurePredictionInput(
            sequences=[ProteinInput(id="A", sequence="AC", msa=MSA.from_sequences(["AC"]))])),
        "max accuracy model": lambda: batch_client.fold_max_accuracy.submit(all_atom_input=spi, model_name="esmfold2"),
        "no model": lambda: ForgeBatchClient(url=URL, token="token", model=p.pick([None, "", "  "])).fold.submit(sequence="AC"),
        "shared field": lambda: batch_client.fold.submit([api.FoldRequest(sequence="AC")], sequence="AC", model_name="esmfold2"),
        "wrong request": lambda: batch_client.fold.submit([api.FoldAllAtomRequest(all_atom_input=spi)], model_name="esmfold2"),
        "no requests": lambda: batch_client.fold.submit([], model_name="esmfold2"),
        "no token": lambda: p.pick([SequenceStructureForgeInferenceClient, ForgeBatchClient])(url=URL, token=""),
        "polling": lambda: ForgeBatchClient(url=URL, token="token", poll_interval=p.pick([0, -1, 90]), poll_max_interval=p.pick([30, 0])),
        "paging": lambda: batch_client.fold.results(BatchSubmission(endpoint="fold", batch_id="b"),
                                                      page_size=p.pick([0, 1001, 10]), max_concurrency=p.pick([0, -1])),
        "cancel target": lambda: batch_client.cancel(*p.pick([(None,), ("",)])) if p.bool() else batch_client.cancel("t", batch_id="b"),
        "not a tensor": lambda: ESM3ForgeInferenceClient("esm3-open", url=URL, token="token").decode(
            p.pick([api.ESMProtein(sequence="AC"), api.ESMProteinError(500, "failed")])),
    }
    harness.code(f"# the harness drew the refusal {kind!r}; see `refusals` in fuzz_client.py for the call", imports=IMPORTS)
    refused = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = calls[kind]()
    except (ValueError, TypeError, RuntimeError, AttributeError) as error:
        if not harness.is_refusal(error):
            raise
        refused = error
    finally:
        close(fold_client)
        close(batch_client)
    harness.check(refused is not None or isinstance(out, api.ESMProteinError),
                  f"a request that cannot be served ({kind}) is accepted", check="unservable request is refused",
                  expected="an error", got=repr(locals().get("out"))[:300],
                  why="A request the server cannot serve must fail with a message that says why, before it is "
                      "sent, billed or queued.")
    harness.check(not server.calls, f"a refused request ({kind}) is sent to the server anyway",
                  check="refused request is not sent", expected=[], got=[c[0] for c in server.calls],
                  why="A request that is refused locally must not also be queued and billed.")


# --------------------------------------------------------------------------- 11. proteins


def proteins(p):
    """An ESMProtein built from a chain or a complex converts back to the same structure."""
    count = p.int(1, 3)
    chains = []
    lines = []
    for i in range(count):
        length = p.int(1, 5)
        seq = esmgen.sequence(p, length)
        xyz = np.round(np.asarray(p.floats(length * 37 * 3, -90.0, 90.0), dtype=np.float32).reshape(length, 37, 3), 3)
        if p.bool():
            xyz[:, 5:] = np.nan
        conf = np.round(np.asarray(p.floats(length, 0.0, 1.0), dtype=np.float32), 3)
        chains.append(ProteinChain.from_atom37(xyz, sequence=seq, chain_id="ABC"[i], confidence=conf))
        lines.append(f"ProteinChain.from_atom37(np.array({xyz.tolist()!r}, dtype=np.float32), sequence={seq!r}, "
                     f"chain_id={'ABC'[i]!r}, confidence=np.array({conf.tolist()!r}, dtype=np.float32))")
    harness.note("chains", [c.sequence for c in chains])
    imports = ["import numpy as np", "import esm.sdk.api as api",
               "from esm.utils.structure.protein_chain import ProteinChain",
               "from esm.utils.structure.protein_complex import ProteinComplex"]
    if count == 1 and p.bool():
        harness.code(f"chain = {lines[0]}", "protein = api.ESMProtein.from_protein_chain(chain)",
                     "got = protein.to_protein_chain()", imports=imports)
        with harness.rejects(strict=True) as r:
            prot = api.ESMProtein.from_protein_chain(chains[0])
            back = prot.to_protein_chain()
        if not r.ok:
            return
        harness.check(len(prot) == len(chains[0]) and same(prot.copy(), prot),
                      "an ESMProtein has another length than its chain, or its copy differs",
                      check="protein length and copy", expected=len(chains[0]), got=len(prot), why=WHY)
        harness.check(back.sequence == chains[0].sequence and same(back.atom37_positions, chains[0].atom37_positions)
                      and same(back.confidence, chains[0].confidence),
                      "a chain changes when it is converted to an ESMProtein and back",
                      check="chain round trip", expected=plain([chains[0].sequence, chains[0].confidence]),
                      got=plain([back.sequence, back.confidence]),
                      why="ESMProtein is how a structure enters and leaves every model, so the conversion must "
                          "not move or drop a residue.")
        return
    harness.code("chains = [", *[f"    {line}," for line in lines], "]",
                 "protein = api.ESMProtein.from_protein_complex(ProteinComplex.from_chains(chains))",
                 "got = protein.to_protein_complex()", imports=imports)
    with harness.rejects(strict=True) as r:
        complex_ = ProteinComplex.from_chains(chains)
        prot = api.ESMProtein.from_protein_complex(complex_)
        if p.bool():
            prot.chains = ["XYZ"[i] for i in range(count)]
        if p.bool():
            # Some servers leave the chain separators out of the confidence; the conversion puts them back.
            prot.plddt = torch.cat([torch.tensor(c.confidence) for c in chains]) if count > 1 else prot.plddt
        back = prot.to_protein_complex()
    if not r.ok:
        return
    parts = list(back.chain_iter())
    harness.check(prot.sequence == "|".join(c.sequence for c in chains) and len(prot) == len(prot.sequence),
                  "an ESMProtein of a complex has the wrong sequence or length", check="complex sequence",
                  expected="|".join(c.sequence for c in chains), got=prot.sequence, why=WHY)
    harness.check(len(parts) == count and [c.sequence for c in parts] == [c.sequence for c in chains],
                  "a complex converts back with other chains", check="complex chains round trip",
                  expected=[c.sequence for c in chains], got=[c.sequence for c in parts],
                  why="A chain that is merged, split or dropped changes every interface score of the complex.")
    for i, (a, b) in enumerate(zip(parts, chains)):
        harness.check(same(a.atom37_positions, b.atom37_positions) and same(a.confidence, b.confidence),
                      "a complex converts back with other coordinates or confidence",
                      check="complex values round trip", expected=plain(b.confidence), got=plain(a.confidence),
                      why="Coordinates or confidence that move by one residue at a chain boundary give every "
                          "later chain the wrong values.")
        want_id = prot.chains[i] if prot.chains is not None else "ABC"[i]
        harness.check(a.chain_id == want_id, "a complex converts back with other chain names",
                      check="complex chain names", expected=want_id, got=a.chain_id,
                      why="Chain names are how residues of interest and interfaces are addressed.")
    tensor = api.ESMProteinTensor(sequence=torch.zeros(len(prot), dtype=torch.int64), coordinates=prot.coordinates)
    moved = tensor.copy().to(torch.float64) if p.bool() else tensor.copy().to("cpu")
    harness.check(len(tensor) == len(prot) and len(moved) == len(prot) and str(tensor.device) == "cpu",
                  "an ESMProteinTensor reports the wrong length", check="tensor length", expected=len(prot),
                  got=len(tensor), why=WHY)
    with harness.rejects(ValueError, strict=True) as r:
        length = len(api.ESMProteinTensor(sequence=torch.zeros(len(prot) + 1, dtype=torch.int64),
                                          coordinates=prot.coordinates))
    harness.check(not r.ok, "tracks of different lengths are accepted as one protein",
                  check="inconsistent tracks are refused", expected="an error", got=locals().get("length"),
                  why="Tracks of different lengths pair each residue with the structure of another.")


def task_handles(p):
    """A handle that names tasks without a batch: wait, wait for one task, cancel, pages, closing."""
    clock = Clock()
    service = Batches(harness.Params(p.bytes(24)), clock)
    count = p.int(1, 5)
    server = Server("json")
    server.reply = service
    client = connect(ForgeBatchClient(url=URL, token="token", model="esmfold2", min_retry_wait=0, max_retry_wait=0), server)
    low = client._batch_client
    action = p.pick(["wait", "one task", "cancel", "pages", "closing"])
    blocking = p.bool()
    harness.feature("task handle", action)
    harness.note("task handle", dict(action=action, tasks=count, blocking=blocking, ends=service.ends[:count], polls_needed=service.needs[:count]))
    why = ("A saved handle is the only link to work that the service already runs and bills. A wait that returns the state of another task, or a cancel that names another "
           "target, loses results or stops the wrong work.")
    real_time, real_asyncio = base_forge_client.time, base_forge_client.asyncio
    base_forge_client.time, base_forge_client.asyncio = clock, _Asyncio(clock)
    try:
        low.submit("fold", [{"item": i} for i in range(count)])
        ids = tuple(t["id"] for t in service.tasks)
        handle = BatchSubmission(endpoint="fold", task_ids=ids)
        harness.code(f"handle = BatchSubmission(endpoint='fold', task_ids={ids!r})  # no batch id", imports=IMPORTS)
        if action == "wait":
            timeout = p.pick([10_000, 10_000, 0, 2])
            harness.code(f"states = client._batch_client.wait(handle, timeout={timeout})")
            with harness.rejects(BatchTimeoutError, strict=True) as r:
                states = low.wait(handle, timeout) if blocking else asyncio.run(low.async_wait(handle, timeout))
            if not r.ok:
                harness.check(timeout != 10_000, "wait gives up although every task ends within a few polls and the time limit is hours away", check="task handle: wait ends in time",
                              expected="the task states", got=repr(r.error), why=why)
                harness.check(r.error.submission == handle, "The timeout error carries another handle than the one that was waited for", check="task handle: timeout error keeps the handle",
                              expected=handle, got=r.error.submission, why=why)
                return
            want = [(t["id"], "cancelled" if t["cancelled"] else t["end"]) for t in service.tasks]
            got = [(s.get("task_id"), s.get("status")) for s in states] if isinstance(states, list) else states
            harness.check(got == want, "wait returns task states in another order, or before a task has ended", check="task handle: wait returns the end state of each task in order",
                          expected=want, got=got, why=why)
        elif action == "one task":
            task = service.tasks[p.int(0, count - 1)]
            harness.code(f"state = client._batch_client.wait_for_completion({task['id']!r}, timeout=10000)")
            with harness.rejects(BatchError, strict=True) as r:
                state = low.wait_for_completion(task["id"], 10_000) if blocking else asyncio.run(low.async_wait_for_completion(task["id"], 10_000))
            if r.ok:
                harness.check(task["end"] == "done" and state.get("task_id") == task["id"] and state.get("status") == "done", "wait_for_completion returns a task that did not succeed, or another task",
                              check="task handle: a returned task is the named one and is done", expected=(task["id"], task["end"]), got=state, why=why)
            else:
                error = r.error
                harness.check(not isinstance(error, BatchTimeoutError) and task["end"] != "done" and error.task_id == task["id"] and error.task_status == task["end"]
                              and error.error_code == (500 if task["end"] == "failed" else 409),
                              "wait_for_completion reports a failure for a task that succeeded, or names another task or state", check="task handle: a failed or cancelled task is reported as such",
                              expected=(task["id"], task["end"]), got=(error.task_id, error.task_status, error.error_code), why=why)
        elif action == "cancel":
            task_id = p.pick([None, "", ids[0], ids[-1]])
            batch_id = p.pick([None, "", service.batch_id])
            harness.code(f"client._batch_client.cancel({task_id!r}, batch_id={batch_id!r})")
            with harness.rejects(ValueError, strict=True) as r:
                low.cancel(task_id, batch_id=batch_id) if blocking else asyncio.run(low.async_cancel(task_id, batch_id=batch_id))
            one = bool(task_id) != bool(batch_id)
            harness.check(r.ok == one, "cancel accepts no target or two targets, or refuses one target", check="task handle: cancel takes exactly one target", expected=one, got=r.ok, why=why)
            if r.ok:
                want = {"task_id": task_id} if task_id else {"batch_id": batch_id}
                harness.check(service.cancels == [want], "cancel sends another target than the one given", check="task handle: cancel names the given target", expected=[want], got=service.cancels, why=why)
            else:
                harness.check(not service.cancels, "A refused cancel still reaches the service", check="task handle: a refused cancel sends nothing", expected=[], got=service.cancels, why=why)
        elif action == "pages":
            size = p.int(1, 6)
            if blocking:
                pages = list(low._result_pages(handle, size))
            else:
                async def collect():
                    return [page async for page in low._async_result_pages(handle, size)]
                pages = asyncio.run(collect())
            flat = [item["task_id"] for page in pages for item in page]
            harness.check(flat == list(ids) and all(1 <= len(page) <= size for page in pages), "The pages of a task handle skip, repeat or reorder tasks, or exceed the page size",
                          check="task handle: pages hold every task once within the page size", expected=list(ids), got=pages, why=why)
        else:
            sync_http, async_http = low._client, low._async_client
            if blocking:
                with low as entered:
                    pass
                closed = (sync_http.is_closed,)
            else:
                async def use():
                    async with low as inner:
                        return inner
                entered = asyncio.run(use())
                closed = (sync_http.is_closed, async_http.is_closed)
            harness.check(entered is low and all(closed), "Leaving the client's with block leaves a connection pool open, or the block yields another object",
                          check="task handle: leaving the with block closes the connections", expected="the client, closed", got=(entered is low, closed), why=why)
    finally:
        base_forge_client.time, base_forge_client.asyncio = real_time, real_asyncio
        close(client)


class _Endpoint:
    """Stand-in for the boto3 SageMaker runtime: it answers an invocation from ``server.reply``."""

    def __init__(self, server: Server, wrong_endpoint: bool, fails: bool) -> None:
        self.server, self.wrong_endpoint, self.fails = server, wrong_endpoint, fails
        self.calls: list[dict] = []

    def invoke_endpoint(self, **kwargs):
        self.calls.append(kwargs)
        if self.fails:
            raise ConnectionError("stand-in failure")
        body = json.loads(kwargs["Body"])
        endpoint = body["endpoint"]
        reply = self.server.reply(endpoint, body[endpoint], {})
        self.server.sent.append(reply)
        named = "other" if self.wrong_endpoint else endpoint
        return {"Body": io.BytesIO(json.dumps({"endpoint": named, endpoint: reply}).encode())}


def sagemaker(p):
    """A SageMaker client returns what the Forge client returns for the same reply."""
    call = p.pick(["encode", "decode", "fold"])
    trouble = p.pick(["", "", "", "wrong endpoint", "failure"])
    harness.feature("sagemaker", call, trouble)
    server = Server("json")
    runtime = _Endpoint(server, trouble == "wrong endpoint", trouble == "failure")
    name = p.pick(["endpoint-a", "esm3-open-endpoint"])
    model = p.pick(FOLD_MODELS) if call == "fold" else p.pick(["esm3-open", "esm3-medium-2024-08"])
    import boto3

    real = boto3.client
    boto3.client = lambda *args, **kwargs: runtime
    try:
        if call == "fold":
            client = sagemaker_clients.SequenceStructureSageMakerClient(name, model=model)
            forge_client = SequenceStructureForgeInferenceClient(model=model, url=URL, token="token", min_retry_wait=0, max_retry_wait=0)
        else:
            client = sagemaker_clients.ESM3SageMakerClient(name, model=model)
            forge_client = ESM3ForgeInferenceClient(model, url=URL, token="token", min_retry_wait=0, max_retry_wait=0)
    finally:
        boto3.client = real
    connect(forge_client, server)
    try:
        if call == "encode":
            prot, length = protein(p)
            structure = [p.int(0, 4100) for _ in range(length)] if prot.coordinates is not None else None
            server.reply = lambda endpoint, body, headers: {"outputs": {
                "sequence": None if body["inputs"]["sequence"] is None else [ord(c) for c in body["inputs"]["sequence"]],
                "structure": structure, "coordinates": body["inputs"]["coordinates"], "secondary_structure": None,
                "sasa": None, "function": None, "residue_annotation": None},
                "potential_sequence_of_concern": bool(body.get("potential_sequence_of_concern", False))}
            args, kwargs, setup = (prot,), {}, protein_setup(prot)
        elif call == "decode":
            prot, length = protein_tensor(p)
            server.reply = lambda endpoint, body, headers: {"outputs": {
                "sequence": None if body["inputs"]["sequence"] is None else "".join(chr(65 + t % 26) for t in body["inputs"]["sequence"]),
                "secondary_structure": None, "sasa": None, "function": None, "coordinates": body["inputs"]["coordinates"],
                "plddt": None, "ptm": None}}
            args, kwargs, setup = (prot,), {}, tensor_setup(prot)
        else:
            chains, kwargs = fold_inputs(p)
            server.reply = lambda endpoint, body, headers: fold_reply(body)
            args, setup = (), [f"kwargs = {kwargs!r}"]
        made = "SequenceStructureSageMakerClient" if call == "fold" else "ESM3SageMakerClient"
        harness.code(
            "import io, json, boto3",
            "import esm.sdk.api as api",
            "from esm.sdk import sagemaker",
            "class Runtime:",
            "    def invoke_endpoint(self, **kwargs):",
            "        body = json.loads(kwargs['Body'])",
            "        return {'Body': io.BytesIO(json.dumps({'endpoint': body['endpoint'], body['endpoint']: reply}).encode())}",
            "boto3.client = lambda *args, **kwargs: Runtime()  # no AWS account is needed",
            f"client = sagemaker.{made}({name!r}, model={model!r})",
            *setup,
            "reply = ...  # the answer of the endpoint",
            f"got = client.{call}({'protein' if args else '**kwargs'})",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            want = getattr(forge_client, call)(*args, **kwargs)
            with harness.rejects(RuntimeError, AssertionError, TypeError, strict=False) as r:
                got = getattr(client, call)(*args, **kwargs)
        if trouble:
            harness.check(not r.ok or isinstance(got, api.ESMProteinError),
                          f"a SageMaker {call} returns a result after the endpoint failed or answered for another call",
                          check="sagemaker reports a bad answer", expected="an error", got=repr(got)[:300] if r.ok else None,
                          why="A result that belongs to another call is a wrong prediction with no error.")
            return
        harness.check(r.ok, f"a SageMaker {call} raises for a valid answer of the endpoint", check="sagemaker call succeeds",
                      expected="a result", got=repr(r.error), why=WHY)
        if not r.ok:
            return
        harness.check(same(got, want), f"a SageMaker {call} and a Forge {call} return different results for the same reply",
                      check="sagemaker matches forge", expected=plain(want), got=plain(got),
                      why="Both clients are documented as the same client with another transport, so the same reply "
                          "must give the same protein.")
        sent = runtime.calls[0]
        body = json.loads(sent["Body"])
        forge_body = server.calls[0][1]
        harness.check(sent["EndpointName"] == name and body["endpoint"] == call and body["api_ver"] == "v1",
                      "a SageMaker call names another endpoint than the caller's", check="sagemaker names the endpoint",
                      expected=[name, call], got=[sent["EndpointName"], body.get("endpoint")],
                      why="The request reaches another model than the one the caller chose.")
        mine = {k: v for k, v in body[call].items() if k != "potential_sequence_of_concern"}
        theirs = {k: v for k, v in forge_body.items() if k != "potential_sequence_of_concern"}
        harness.check(mine == theirs and body["model"] == body[call]["model"],
                      "a SageMaker call sends another request than the Forge call",
                      check="sagemaker sends the request", expected=theirs, got=mine,
                      why="A field that is lost on the way is replaced by the default of the server, and the result differs.")
    finally:
        close(forge_client)


def factories(p):
    """The functions of ``esm.sdk`` that build a client: the model family, the address, the token and the timeout reach the client."""
    import esm.sdk as sdk

    kind = p.pick(["client", "esmc_client", "esmfold2_client", "parallel_executor"])
    harness.feature("factory", kind)
    if kind == "parallel_executor":
        attempts, progress = p.int(1, 12), p.bool()
        harness.code(f"executor = sdk.parallel_executor(max_attempts={attempts}, show_progress={progress})", imports=["import esm.sdk as sdk"])
        executor = sdk.parallel_executor(max_attempts=attempts, show_progress=progress)
        harness.check(isinstance(executor, ForgeParallelExecutor) and executor.max_attempts == attempts and executor.show_progress == progress,
                      "parallel_executor builds an executor with other settings than it was given", check="factory executor settings",
                      expected=dict(max_attempts=attempts, show_progress=progress),
                      got=dict(max_attempts=getattr(executor, "max_attempts", None), show_progress=getattr(executor, "show_progress", None)), why=WHY)
        return
    family = {"client": "esm3", "esmc_client": "esmc", "esmfold2_client": "esmfold2"}[kind]
    model = p.pick([f"{family}-open", f"{family}.1-fast", f"{family}-300m-2024-12", "esm3-sm-open-v1", "esmc-600m-2024-12", "esmfold2", "other-model", ""])
    token = p.pick(["token", "key-123", ""])
    timeout = p.pick([125, None, 7])
    address = p.pick([URL, "http://second.invalid"])
    harness.code(f"made = sdk.{kind}(model={model!r}, url={address!r}, token={token!r}, request_timeout={timeout})", imports=["import esm.sdk as sdk"])
    with harness.rejects(ValueError, RuntimeError, strict=True) as r:
        made = getattr(sdk, kind)(model=model, url=address, token=token, request_timeout=timeout)
    if model.startswith(family) and not token:
        harness.check(not r.ok and isinstance(r.error, RuntimeError), f"esm.sdk.{kind} builds a client without a token", check="factory needs a token", expected="RuntimeError",
                      got="a client" if r.ok else repr(r.error), why="A client without a token fails at the first request with an error of the server instead.")
        return
    harness.check(r.ok == model.startswith(family), f"esm.sdk.{kind} does not refuse exactly a model of another family", check="factory model family",
                  expected=model.startswith(family), got=r.ok, why="A client for another model family sends requests that the server answers with another kind of result.")
    if not r.ok:
        return
    want_type = {"client": ESM3ForgeInferenceClient, "esmc_client": ESMCForgeInferenceClient, "esmfold2_client": SequenceStructureForgeInferenceClient}[kind]
    got = dict(type=type(made).__name__, model=made.model, url=made.url, token=made.token, request_timeout=made.request_timeout)
    want = dict(type=want_type.__name__, model=model, url=address, token=token, request_timeout=timeout)
    harness.check(got == want, f"esm.sdk.{kind} builds a client with another model, address, token or timeout than it was given", check="factory client settings",
                  expected=want, got=got, why="The request then goes to another server, with another key, or waits for another time than the caller chose.")


FUNCTIONS = [values, esm3, sampling, esmc, folding, errors, batch, parallel, handles, refusals, proteins, task_handles, sagemaker, factories]


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    fn = p.pick(FUNCTIONS)
    harness.feature("function", fn.__name__)
    fn(p)


if __name__ == "__main__":
    harness.run(test_one_input, about=__doc__, seeds=lambda: esmgen.seeds(len(FUNCTIONS), per_function=6),
                time_limit=30)
