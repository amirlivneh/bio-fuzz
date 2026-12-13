#!/usr/bin/env python3
"""Fuzz MONAI's caching datasets with random sequences of calls, load failures and damaged caches.

Two stateful targets, picked by the input:

* ``SmartCacheDataset``: a random sequence of ``start()``, ``update_cache()``, ``shutdown()`` and
  epoch reads, over fuzzed ``cache_num``, ``replace_rate``, worker counts and, optionally, one item
  whose loading raises (a corrupt file). Checks after every call: the items served in an epoch are
  distinct items of the dataset (no item twice, none invented), and ``update_cache()`` and
  ``shutdown()`` return (they may raise the load error, but must not wait forever).
* ``PersistentDataset``: items are cached to disk, then one cache file is damaged the way a killed
  job or a full disk leaves it (truncated, empty, garbage, partly overwritten). Check: a new
  dataset on the same cache directory still returns the right items, as MONAI's cache promises to
  be robust to partially written files.
"""

from biofuzz import harness

with harness.instrumented_imports("monai"):
    import numpy as np
    import torch

    from monai.data import PersistentDataset, SmartCacheDataset
    from monai.transforms import Lambda

import os  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

WAIT_SECONDS = 5.0  # a call that has not returned by then is reported as hanging


class LoadError(ValueError):
    """Stands for a corrupt file or a failing transform while an item is loaded."""


_default_hook = threading.excepthook


def _quiet_hook(args):  # the injected error kills MONAI's background thread; don't spam the log
    if not issubclass(args.exc_type, LoadError):
        _default_hook(args)


threading.excepthook = _quiet_hook


def _call_returns(ds, name):
    """Run ds.<name>() and wait for it. Returns (returned, exception)."""
    box = {}

    def run():
        try:
            getattr(ds, name)()
        except BaseException as e:  # noqa: BLE001
            box["exc"] = e
        box["done"] = True

    t = threading.Thread(target=run, daemon=True)
    t.start()
    deadline = time.monotonic() + WAIT_SECONDS
    stuck_since = None
    while time.monotonic() < deadline:
        t.join(0.01)
        if not t.is_alive():
            return True, box.get("exc")
        # Fast path: the replacement thread is gone and the round is not done, so nothing can
        # ever set it done; the call will wait forever. Confirm for a moment, then report.
        mgr = ds._replace_mgr
        if mgr is not None and not mgr.is_alive() and not ds._replace_done:
            stuck_since = stuck_since or time.monotonic()
            if time.monotonic() - stuck_since > 0.3:
                break
        else:
            stuck_since = None
    # Release the waiting call so the thread ends (the dataset is discarded after this input).
    for _ in range(500):
        with ds._update_lock:
            ds._replace_done = True
            ds._round = 0
        t.join(0.01)
        if not t.is_alive():
            break
    return False, None


def smart_cache(p):
    n = p.int(2, 8)
    cache_num = p.int(1, n)
    replace_rate = p.pick([0.1, 0.2, 0.34, 0.5, 1.0, p.float(0.01, 1.0)])
    workers = p.int(1, 2)
    fail_at = p.pick([None, p.int(0, n - 1)])
    ops = [p.pick(["start", "update_cache", "shutdown", "read"]) for _ in range(p.int(1, 8))]
    data = list(range(n))
    failing = {"on": False}

    def load(x):
        if failing["on"] and x == fail_at:
            raise LoadError(f"cannot load item {x}")
        return x

    kw = dict(cache_num=cache_num, replace_rate=replace_rate, num_replace_workers=workers, shuffle=False,
              progress=False)
    call = "SmartCacheDataset(data=list(range(%d)), transform=Lambda(load), %s)" % (
        n, ", ".join(f"{k}={v!r}" for k, v in kw.items()))
    harness.note("dataset", call)
    harness.note("failing item", "none" if fail_at is None else f"item {fail_at} raises when loaded after construction")
    harness.note("calls", " -> ".join(ops) + " -> shutdown")
    lines = []
    for op in ops:
        lines.append("print([ds[i] for i in range(len(ds))])" if op == "read" else f"ds.{op}()")
    harness.code(
        "def load(x):",
        "    if x == %r and ready:" % fail_at if fail_at is not None else "    if False:",
        "        raise ValueError(f'cannot load item {x}')  # e.g. a corrupt image file",
        "    return x",
        "ready = False",
        f"ds = {call}",
        "ready = True",
        *lines,
        "ds.shutdown()",
        imports=["from monai.data import SmartCacheDataset", "from monai.transforms import Lambda"],
    )
    ds = SmartCacheDataset(data=data, transform=Lambda(load), **kw)
    failing["on"] = True
    try:
        for i, op in enumerate(ops + ["shutdown"]):
            if op in ("update_cache", "shutdown"):
                returned, exc = _call_returns(ds, op)
                harness.check(returned, f"SmartCacheDataset.{op}() never returns after loading an item failed",
                              check=f"{op} returns", priority=harness.MID,
                              got=f"still waiting after {WAIT_SECONDS:.0f} s (call {i + 1} of the sequence)",
                              why="A corrupt file or failing transform should raise an error. Instead training "
                                  "hangs forever with no message, and a scheduled job burns its whole time limit.")
                if isinstance(exc, LoadError):
                    return  # the load error was raised to the caller, as it should be; state is undefined now
                if exc is not None:
                    raise exc
                if op == "shutdown" and i == len(ops):
                    return
            elif op == "start":
                ds.start()
            items = [ds[j] for j in range(len(ds))]
            harness.check(len(set(items)) == len(items) and set(items) <= set(data),
                          "SmartCacheDataset serves the same item twice in one epoch (and skips others)",
                          check="cache items distinct", expected=f"{len(ds)} distinct items of {data}", got=items,
                          priority=harness.MID,
                          why="The epoch silently trains on duplicated samples and never sees others, biasing the "
                              "model without any error.")
    finally:
        if ds._replace_mgr is not None and ds._replace_mgr.is_alive():
            _call_returns(ds, "shutdown")


def _damage(p, path):
    full = path.read_bytes()
    # (Bytes overwritten inside the tensor data are not detectable without a checksum, which MONAI does not
    # promise, so that kind of damage is not used.)
    how = p.pick(["truncated", "empty", "garbage", "appended"])
    if how == "truncated":
        cut = p.int(1, max(1, len(full) - 1))
        path.write_bytes(full[:cut])
        return f"truncated to {cut} of {len(full)} bytes"
    if how == "empty":
        path.write_bytes(b"")
        return "empty (0 bytes)"
    if how == "garbage":
        k = p.int(1, 256)
        path.write_bytes(bytes(p.int(0, 255) for _ in range(k)))
        return f"replaced by {k} random bytes"
    path.write_bytes(full + bytes(p.int(0, 255) for _ in range(p.int(1, 64))))
    return "random bytes appended"


def persistent(p):
    n = p.int(1, 4)
    size = p.pick([1, 16, 1000, 100_000])
    victim = p.int(0, n - 1)

    def make(x):
        return {"img": torch.full((size,), float(x["i"])), "i": x["i"]}

    with tempfile.TemporaryDirectory() as root:
        cache = Path(root) / "cache"
        data = [{"i": i} for i in range(n)]
        ds = PersistentDataset(data, transform=Lambda(make), cache_dir=cache)
        for i in range(n):
            ds[i]
        files = sorted(cache.glob("*.pt"))
        harness.check(len(files) == n, "PersistentDataset did not write one cache file per item", check="cache files",
                      expected=n, got=len(files))
        name = ds.hash_func(data[victim]).decode("utf-8") + ds.transform_hash + ".pt"
        what = _damage(p, cache / name)
        harness.note("dataset", f"PersistentDataset over {n} items, each a tensor of {size} values")
        harness.note("damage", f"cache file of item {victim} {what}")
        harness.code(
            "import tempfile, torch",
            "from pathlib import Path",
            "cache = Path(tempfile.mkdtemp())",
            f"make = Lambda(lambda x: {{'img': torch.full(({size},), float(x['i'])), 'i': x['i']}})",
            f"data = [{{'i': i}} for i in range({n})]",
            "ds = PersistentDataset(data, transform=make, cache_dir=cache)",
            "[ds[i] for i in range(len(ds))]  # writes the cache",
            f"f = cache / (ds.hash_func(data[{victim}]).decode() + ds.transform_hash + '.pt')",
            f"# damage the file: {what} (what a job killed while writing it can leave behind)",
            "f.write_bytes(f.read_bytes()[: len(f.read_bytes()) // 2])",
            "ds2 = PersistentDataset(data, transform=make, cache_dir=cache)  # e.g. the restarted job",
            f"print(ds2[{victim}])",
            imports=["from monai.data import PersistentDataset", "from monai.transforms import Lambda"],
        )
        ds2 = PersistentDataset(data, transform=Lambda(make), cache_dir=cache)
        for i in range(n):
            try:
                item = ds2[i]
            except Exception as e:  # noqa: BLE001 - every way of failing here is the same bug, one issue
                harness.check(False, "PersistentDataset raises on a damaged cache file instead of recomputing the item",
                              check="damaged cache file recomputed", priority=harness.MID,
                              got=f"{type(e).__name__}: {str(e)[:300]}",
                              why="A job killed while writing the cache (or a cross-filesystem move cut short) leaves "
                                  "a truncated file. MONAI writes through a temporary file to be robust to that, but "
                                  "if the file is damaged anyway, every later run fails on this item until someone "
                                  "finds and deletes the file by hand.")
            ok = isinstance(item, dict) and item.get("i") == i and torch.equal(
                torch.as_tensor(item["img"]), torch.full((size,), float(i)))
            harness.check(ok, f"PersistentDataset returns wrong data for item {i} after its cache file was damaged",
                          check="damaged cache gives right item", expected=f"item {i}", got=repr(item)[:300],
                          why="A damaged cache file must be recomputed, not served.")
        # the damaged file is repaired, so a third run reads it from the cache
        ds3 = PersistentDataset(data, transform=Lambda(make), cache_dir=cache)
        harness.check(ds3[victim]["i"] == victim, "PersistentDataset does not repair a damaged cache file",
                      check="damaged cache repaired")


def test_one_input(data: bytes) -> None:
    p = harness.Params(data)
    if p.pick(["smart", "persistent"]) == "smart":
        smart_cache(p)
    else:
        persistent(p)


if __name__ == "__main__":
    harness.run(test_one_input)
