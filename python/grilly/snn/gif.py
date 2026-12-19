"""The generalized integrate-and-fire neuron: multi-bit spikes and an adaptive
threshold, a whole run in one dispatch.

    from grilly.snn import GIFNode, functional as SF

    gif = GIFNode(L=16, tau=10.0, hold=8)     # each piece held 8 steps
    counts = gif(currents)                    # (pieces, n) -> (pieces, n) spike counts
    SF.reset_net(gif)

Per step, for an input ``x``::

    v     = v * decay + x                       decay = exp(-dt / tau)
    v     = clamp(v, -2 L theta, 2 L theta)
    s     = clamp(floor(v / (theta + 1e-6)), 0, L)
    v     = v - s * theta                       soft reset
    theta = theta + alpha * s - alpha * (theta - v_threshold)     (alpha > 0)

Where the LIF neuron fires one binary spike a step against a fixed threshold,
this one fires up to ``L`` and its threshold rises with its own firing and
relaxes back. It is the neuron of the aura/cubemind line (grilly v1 had it as
``gif-prosody`` with prosody gains on top; those are not here).

**Held pieces.** A spiking front end presents a frame or a word for several
steps and keeps its spike count. ``hold`` does that inside the kernel, so the
``(pieces x hold, ...)`` array of repeated inputs never exists, and ``"m"``
returns one count a piece (``hold=1``: the spikes of every step).

**One dispatch a run, not a step.** The neurons do not talk to each other, so
one thread carries its neuron through every step (``grilly-snn``'s
``gif::run``; a long run is split into launches well under a second each).

**Two paths, one answer.** The kernel and the composed expression below
(``_steps``, written in grilly's torch API, so it runs on torch too) are the
same float32 arithmetic in the same order, and the tests assert them
bit-exact; the composed path is the reference, not a fallback.

**Forward only.** There is no gradient through a multi-bit spike here: an
input that requires one is refused.
"""

from __future__ import annotations

import math

import grilly as _g
from .. import Tensor, _require_tensor
from .. import _C
from ..nn import Module

__all__ = ["GIFNode"]


def _steps(xp, x, v, theta, levels, decay, threshold, alpha, hold):
    """The recurrence over time-first ``x`` in namespace ``xp`` (grilly or
    torch) -> (counts, v, theta). The order is the kernel's."""
    out = []
    for q in range(x.shape[0]):
        cur, count = x[q], xp.zeros_like(v)
        for _ in range(hold):
            v = v * decay + cur
            lim = theta * float(levels) * 2.0
            v = xp.minimum(xp.maximum(v, -lim), lim)
            s = xp.floor(v / (theta + 1e-6))
            s = xp.minimum(xp.maximum(s, xp.zeros_like(s)), xp.full_like(s, float(levels)))
            v = v - s * theta
            if alpha > 0:
                theta = theta + s * alpha - (theta - threshold) * alpha
            count = count + s
        out.append(count)
    return xp.stack(out), v, theta


class GIFNode(Module):
    def __init__(self, L: int = 16, tau: float = 10.0, dt: float = 1.0, v_threshold: float = 1.0,
                 alpha: float = 0.01, hold: int = 1, step_mode: str = "m") -> None:
        super().__init__()
        if step_mode not in ("s", "m"):
            raise ValueError(f"step_mode must be 's' or 'm', got {step_mode!r}")
        if int(hold) < 1:
            raise ValueError(f"hold must be at least 1, got {hold}")
        self.L, self.tau, self.dt = int(L), float(tau), float(dt)
        self.v_threshold, self.alpha, self.hold = float(v_threshold), float(alpha), int(hold)
        self.decay = math.exp(-self.dt / self.tau)
        self.step_mode = step_mode
        self.v = None
        self.theta = None

    def reset(self) -> None:
        self.v = None
        self.theta = None

    def _fused(self) -> bool:
        """The kernel runs the step; a subclass returning False takes the composed path."""
        return True

    def _run(self, x: Tensor) -> Tensor:
        if _g.is_grad_enabled() and x.requires_grad:
            raise RuntimeError("GIFNode is forward only: its input requires a gradient")
        shape = tuple(x.shape[1:])
        if self.v is None:
            self.v = _g.zeros(*shape)
            self.theta = _g.full(shape, self.v_threshold)
        if self._fused():
            out, v, th = _C.snn_gif_run(_g.contiguous(x)._t, self.v._t, self.theta._t, self.L, self.decay,
                                        self.v_threshold, self.alpha, self.hold)
            out, self.v, self.theta = Tensor._wrap(out), Tensor._wrap(v), Tensor._wrap(th)
            return out
        out, self.v, self.theta = _steps(_g, x, self.v, self.theta, self.L, self.decay, self.v_threshold,
                                         self.alpha, self.hold)
        return out

    def forward(self, x) -> Tensor:
        x = _require_tensor("x", x)
        if self.step_mode == "s":
            return self._run(x.unsqueeze(0))[0]
        if x.dim() < 2:
            raise ValueError(f"step_mode 'm' takes a time-first input of at least 2 dimensions, got {x.dim()}")
        return self._run(x)

    def extra_repr(self) -> str:
        return (f"L={self.L}, tau={self.tau}, dt={self.dt}, v_threshold={self.v_threshold}, "
                f"alpha={self.alpha}, hold={self.hold}, step_mode={self.step_mode!r}")
