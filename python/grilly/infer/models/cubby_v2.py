"""base-v2's MinGRU (CubbyLLM's order 0108, arm 3; order 0144): the recurrence of :class:`cubby.MinGRU` with a
causal depthwise conv on the value path and an output gate, as CubbyLLM's ``backbone/highway.py``
(``HighwayMixer(gated=False)``) computes it.

- One projection, ``highway`` (d -> n d, with bias): the gate g, the value v, the retention r and, with
  ``out_gate`` "silu", s, in that order (the export's ``mixer.highway.{weight,bias}``).
- ``conv`` taps (``mixer.conv.weight``, (d, conv), the current token's tap last): ``v'_t = sum_j w_j * v_{t-k+1+j}``,
  zeros before the first token.
- ``h_t = a_t * h_{t-1} + sigmoid(g_t) * tanh(v'_t)``, ``a_t = 0.001 + 0.998 * sigmoid(r_t)``.
- The output ``h * silu(s)`` (or ``h``).

Over a prompt the conv is ``conv`` shifted multiply-adds (no new kernel) and the recurrence is the log-domain scan; at
one token the conv reads the state's ``past`` (the last ``conv - 1`` raw values, oldest first) and the recurrence is
itself. The layer keeps both norms and today's residuals (highway off), so only the mixer changes.
"""

from __future__ import annotations

import numpy as np

from ... import Tensor, cat, from_numpy, zeros
from ... import nn
from ...nn import functional as F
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

    def _parts(self, x: Tensor):
        p, d = self.highway(x), self.d
        g, v, r = (p.narrow(-1, i * d, d) for i in range(3))
        return g, v, r, (p.narrow(-1, 3 * d, d) if self.gated else None)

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
            if self.k > 1:
                n = min(t, self.k - 1)
                last = v.narrow(1, t - n, n)
                buf = last if n == self.k - 1 else cat([zeros((b, self.k - 1 - n, d)), last], 1)
                state.past[self.slot].copy_(buf)
        return self._out(h, s)

    def step(self, x: Tensor, state: CubbyState) -> Tensor:
        """One token: the conv over the state's past values, then the recurrence in the state's buffer."""
        b, _, d = x.shape
        g, v, r, s = self._parts(x.reshape(b, d))
        vc = v
        if self.k:
            vc = v * self.conv.tap(self.k - 1)
            if self.k > 1:
                past = state.past[self.slot]                              # (b, k-1, d), oldest first
                for j in range(self.k - 1):
                    vc = vc + past.narrow(1, j, 1).reshape(b, d) * self.conv.tap(j)
                kept = v.unsqueeze(1) if self.k == 2 else cat([past.narrow(1, 1, self.k - 2), v.unsqueeze(1)], 1)
                past.copy_(kept)
        h = state.recurrent[self.slot]
        h.copy_(h * (r.sigmoid() * _A_SPAN + _A_FLOOR) + g.sigmoid() * vc.tanh())
        return self._out(h, s).reshape(b, 1, d)
