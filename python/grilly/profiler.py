"""``torch.profiler``'s two everyday names, for the Vulkan device: where a step's time goes.

    from grilly import profiler

    with profiler.profile() as prof, profiler.record_modules(model):
        model.generate(ids, max_new_tokens=64)
    print(prof.table())

``profile`` turns on the device's profiler (the shim's ``gc_profile_*``, docs/profile.md): one event per recorded
command (a dispatch, copy, fill), submit, download and upload, each with the host's time in the call and, for a
recorded command, the card's own time for it from two Vulkan timestamps written into the batch around it. A submit
carries the host's time handing the batch over and its wait for it. ``prof.gpu`` says whether the queue gave
timestamps; where it does not, ``gpu_ns`` is None and the split is by the host's waits alone.

``record_function(name)`` labels what is recorded inside it (the innermost name wins) and times its host side: the
calls, and the wall time from entry to exit, including its children. ``record_modules(model)`` does this for every
submodule's ``forward``, by class name (or by the names in ``names``), and puts the forwards back after.

The profile is a measurement, not a mode: the same commands are recorded and run, with two timestamps more each.
"""
from __future__ import annotations

import collections
import contextlib
import time
from dataclasses import dataclass, field

from . import _C

__all__ = ["Event", "profile", "record_function", "record_modules"]

KINDS = ("dispatch", "copy", "fill", "submit", "download", "upload")
_active: "profile | None" = None


@dataclass
class Event:
    kind: str
    label: str
    batch: int
    t_ns: int
    host_ns: int
    wait_ns: int
    gpu_ns: "int | None"
    bytes: int
    groups: tuple
    name: str


@dataclass
class _Region:
    calls: int = 0
    host_ns: int = 0


@dataclass
class profile:
    """A context manager: the device's profiler on inside it; ``events`` and ``regions`` after."""
    per_batch: int = 4096
    gpu: bool = False
    untimed: int = 0
    events: list = field(default_factory=list)
    regions: dict = field(default_factory=lambda: collections.defaultdict(_Region))
    _labels: list = field(default_factory=lambda: [""])
    _stack: list = field(default_factory=list)

    def __enter__(self) -> "profile":
        global _active
        if _active is not None:
            raise RuntimeError("a profile is already running")
        self.gpu = bool(_C.profile_start(int(self.per_batch)))
        _active = self
        _C.profile_label(0)
        return self

    def __exit__(self, *exc) -> None:
        global _active
        _active = None
        rows, self.untimed = _C.profile_stop()
        self.events = [Event(KINDS[r[0]], self._labels[r[1]], *r[2:]) for r in rows]

    def _push(self, name: str) -> None:
        if name not in self._labels:
            self._labels.append(name)
        self._stack.append((name, time.perf_counter_ns()))
        _C.profile_label(self._labels.index(name))

    def _pop(self) -> None:
        name, t0 = self._stack.pop()
        r = self.regions[name]
        r.calls += 1
        r.host_ns += time.perf_counter_ns() - t0
        _C.profile_label(self._labels.index(self._stack[-1][0]) if self._stack else 0)

    def by_label(self) -> dict:
        """{label: {"calls", "host_ms" (the region's wall time), "dispatches", "record_ms" (the shim's host time
        recording its commands), "gpu_ms" (the card's time for them)}}; "" is what no region held."""
        out = {}
        for lab in self._labels:
            evs = [e for e in self.events if e.label == lab and e.kind in ("dispatch", "copy", "fill", "upload")]
            reg = self.regions.get(lab)
            out[lab] = {"calls": reg.calls if reg else 0, "host_ms": (reg.host_ns if reg else 0) / 1e6,
                        "dispatches": sum(e.kind == "dispatch" for e in evs),
                        "record_ms": sum(e.host_ns for e in evs) / 1e6,
                        "gpu_ms": sum(e.gpu_ns or 0 for e in evs) / 1e6}
        return out

    def by_shader(self) -> dict:
        """{shader: {"dispatches", "gpu_ms", "record_ms"}}, most card time first."""
        acc = collections.defaultdict(lambda: {"dispatches": 0, "gpu_ms": 0.0, "record_ms": 0.0})
        for e in self.events:
            if e.kind == "dispatch":
                a = acc[e.name]
                a["dispatches"] += 1
                a["gpu_ms"] += (e.gpu_ns or 0) / 1e6
                a["record_ms"] += e.host_ns / 1e6
        return dict(sorted(acc.items(), key=lambda kv: -kv[1]["gpu_ms"]))

    def transfers(self) -> dict:
        """The submits (count, hand-over and wait) and the downloads and uploads (count, host time, bytes)."""
        out = {}
        for k in ("submit", "download", "upload"):
            evs = [e for e in self.events if e.kind == k]
            out[k] = {"n": len(evs), "host_ms": sum(e.host_ns for e in evs) / 1e6,
                      "wait_ms": sum(e.wait_ns for e in evs) / 1e6, "bytes": sum(e.bytes for e in evs)}
        return out

    def table(self) -> str:
        rows = [f"{'label':32s} {'calls':>6s} {'host ms':>9s} {'disp':>6s} {'rec ms':>8s} {'gpu ms':>8s}"]
        for lab, v in sorted(self.by_label().items(), key=lambda kv: -kv[1]["gpu_ms"]):
            rows.append(f"{lab or '(none)':32s} {v['calls']:6d} {v['host_ms']:9.2f} {v['dispatches']:6d} "
                        f"{v['record_ms']:8.2f} {v['gpu_ms']:8.2f}")
        for k, v in self.transfers().items():
            rows.append(f"{k:32s} {v['n']:6d} {v['host_ms']:9.2f} wait {v['wait_ms']:.2f} ms, {v['bytes']} bytes")
        return "\n".join(rows)


@contextlib.contextmanager
def record_function(name: str):
    """Label what is recorded inside (torch.profiler's name); a no-op when no profile runs."""
    prof = _active
    if prof is None:
        yield
        return
    prof._push(str(name))
    try:
        yield
    finally:
        prof._pop()


@contextlib.contextmanager
def record_modules(model, names: "dict | None" = None):
    """Every submodule's forward inside ``record_function(<its class name>)`` (or ``names[type]``), for the block."""
    patched = []
    for mod in model.modules():
        label = (names or {}).get(type(mod), None if names else type(mod).__name__)
        if not label or "forward" in vars(mod):
            continue
        fwd = mod.forward

        def wrapped(*a, _fwd=fwd, _label=label, **k):
            with record_function(_label):
                return _fwd(*a, **k)
        mod.forward = wrapped
        patched.append(mod)
    try:
        yield
    finally:
        for mod in patched:
            del mod.forward
