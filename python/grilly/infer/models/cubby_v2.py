"""base-v2's MinGRU (CubbyLLM's order 0108, arm 3; order 0144): the recurrence of :class:`cubby.MinGRU` with a
causal depthwise conv on the value path and an output gate, as CubbyLLM's ``backbone/highway.py``
(``HighwayMixer(gated=False)``) computes it.

- One projection, ``highway`` (d -> n d, with bias): the gate g, the value v, the retention r and, with
  ``out_gate`` "silu", s, in that order (the export's ``mixer.highway.{weight,bias}``).
- ``conv`` taps (``mixer.conv.weight``, (d, conv), the current token's tap last): ``v'_t = sum_j w_j * v_{t-k+1+j}``,
  zeros before the first token.
- ``h_t = a_t * h_{t-1} + sigmoid(g_t) * tanh(v'_t)``, ``a_t = 0.001 + 0.998 * sigmoid(r_t)``.
- The output ``h * silu(s)`` (or ``h``).

Over a prompt the conv is ``conv`` shifted multiply-adds (no new kernel) and the recurrence is the log-domain scan.
At one token everything after the projection (the conv over the state's ``past``, the recurrence and the gate) is one
fused kernel (``_C.fused``, the graph ``grilly.compile`` builds), whose node list is built once per layer. Decode on
this path is bound by per-op cost, not bytes, so the step is the projection, four reads and that kernel, where op by
op it was about 33. ``past`` is a list of the last ``conv - 1`` raw values, (batch, hidden) each, oldest first: a
step drops the oldest and appends its own, so the shift copies nothing, and the new h replaces the old in the
state. The layer keeps both norms and today's residuals (highway off), so only the mixer changes.
"""

from __future__ import annotations

import numpy as np

from ... import Tensor, _C, cat, from_numpy, zeros
from ... import nn
from ...nn import functional as F
from ..._ops import _w
from .cubby import _A_FLOOR, _A_SPAN, CubbyConfig, CubbyState, _scan

__all__ = ["MinGRUConv"]


class _Taps(nn.Module):
    """The conv's weight, (d, taps), under the name the export gives it (``mixer.conv.weight``). It starts as the
    identity (the current token's tap 1, the others 0), so random weights behave as without it."""

    def __init__(self, d: int, k: int) -> None:
        super().__init__()
        w = np.zeros((d, k), dtype=np.float32)
        w[:, -1] = 1.0
        self.weight = nn.Parameter(from_numpy(w))

    def tap(self, j: int) -> Tensor:
        d = self.weight.shape[0]
        return self.weight.narrow(1, j, 1).reshape(d)


def _step_graph(k: int, gated: bool) -> tuple:
    """The step after the projection as one fusion graph: ``(nodes, outputs, params)`` for ``_C.fused``. Inputs, in
    order: h, g, v, r, [s], then with a conv the current tap and each (past value, its tap), oldest first. Outputs:
    the new h, and with the gate ``h * s * sigmoid(s)``. The same ops in the same order as the step written op by op,
    so the result differs from it only by the fused kernel's rounding."""
    nodes: list = []
    params: list = []

    def add(node) -> int:
        nodes.append(node)
        return len(nodes) - 1

    inputs = iter(range(64))
    inp = lambda: add(("input", next(inputs)))                          # noqa: E731
    bi = lambda op, x, y: add(("binary", op, x, y))                     # noqa: E731

    def un(op, x, a=None):
        if a is not None:
            params.append(float(a))
            a = add(("param", len(params) - 1))
        return add(("unary", op, x, a, None))

    h, g, v, r = inp(), inp(), inp(), inp()
    s = inp() if gated else None
    vc = v
    if k:
        vc = bi("mul", v, inp())
        for _ in range(k - 1):
            past, tap = inp(), inp()
            vc = bi("add", vc, bi("mul", past, tap))
    a = un("add_scalar", un("mul_scalar", un("sigmoid", r), _A_SPAN), _A_FLOOR)
    hn = bi("add", bi("mul", h, a), bi("mul", un("sigmoid", g), un("tanh", vc)))
    outs = [hn] + ([bi("mul", hn, bi("mul", s, un("sigmoid", s)))] if gated else [])
    return nodes, outs, params


class MinGRUConv(nn.Module):
    """``cubby.MinGRU`` with the conv and the output gate; the same ``forward(x, state)`` and ``step(x, state)``."""

    def __init__(self, config: CubbyConfig, slot: int) -> None:
        super().__init__()
        self.slot = slot  # which vector in CubbyState.recurrent (and in CubbyState.past)
        d = self.d = config.hidden_size
        self.k, self.gated = int(config.conv), config.out_gate == "silu"
        self.highway = nn.Linear(d, (3 + self.gated) * d)
        if self.k:
            self.conv = _Taps(d, self.k)
        self._graph = _step_graph(self.k, self.gated)
        self._cols = None  # (the weight's id and version, its columns): read once, not at every token

    def _parts(self, x: Tensor):
        p, d = self.highway(x), self.d
        g, v, r = (p.narrow(-1, i * d, d) for i in range(3))
        return g, v, r, (p.narrow(-1, 3 * d, d) if self.gated else None)

    def _columns(self) -> list:
        w = self.conv.weight
        key = (id(w), w._t.version)
        if self._cols is None or self._cols[0] != key:
            self._cols = (key, [self.conv.tap(j) for j in range(self.k)])
        return self._cols[1]

    def _out(self, h: Tensor, s) -> Tensor:
        return h if s is None else h * F.silu(s)

    def _conv(self, v: Tensor) -> Tensor:
        """(b, t, d): the causal conv over dim 1."""
        b, t, d = v.shape
        out = v * self.conv.tap(self.k - 1)
        for j in range(self.k - 1):
            shift = self.k - 1 - j
            if shift < t:
                out = out + cat([zeros((b, shift, d)), v.narrow(1, 0, t - shift)], 1) * self.conv.tap(j)
        return out

    def forward(self, x: Tensor, state: CubbyState | None) -> Tensor:
        """A whole sequence from ``h_0 = 0``. With ``state``, the last h and the last ``conv - 1`` values go into it."""
        g, v, r, s = self._parts(x)
        vc = self._conv(v) if self.k else v
        h = _scan(g.sigmoid() * vc.tanh(), r.sigmoid() * _A_SPAN + _A_FLOOR)
        if state is not None:
            b, t, d = h.shape
            state.recurrent[self.slot].copy_(h.narrow(1, t - 1, 1).reshape(b, d))
            for j, buf in enumerate(state.past[self.slot] if self.k > 1 else []):
                at = t - (self.k - 1) + j                                 # oldest first; zeros before the first
                buf.copy_(v.narrow(1, at, 1).reshape(b, d)) if at >= 0 else buf.zero_()
        return self._out(h, s)

    def step(self, x: Tensor, state: CubbyState) -> Tensor:
        """One token: the projection, then one fused kernel for the conv, the recurrence and the gate."""
        b, _, d = x.shape
        g, v, r, s = self._parts(x.reshape(b, d))
        ins = [state.recurrent[self.slot], g, v, r] + ([s] if self.gated else [])
        past = state.past[self.slot] if self.k > 1 else []
        if self.k:
            cols = self._columns()
            ins += [cols[-1], *(t for j in range(self.k - 1) for t in (past[j], cols[j]))]
        nodes, outs, params = self._graph
        got = _C.fused(nodes, outs, [t._t for t in ins], params, [b, d])
        state.recurrent[self.slot] = _w(got[0])
        if self.k > 1:
            state.past[self.slot] = [*past[1:], v]
        return _w(got[-1]).reshape(b, 1, d)
