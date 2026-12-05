"""``generate(graph_steps=True)`` on CubbyForCausalLM: the one-token step captured once and replayed (docs/decode.md).

Tolerance: **bit-exact**, against the same model's eager step. A replay issues the commands its capture recorded
over the same buffers (docs/capture.md), and the device position gives every value the host gave before: the ring
slot ``pos % window`` (exact: integral float32 operands, ``test_float_mod.py``), the rotary row (an index_select of
the row ``narrow`` took), and the context mean's divisor (the same IEEE division by the same integer). So the logits
are ``==`` the eager ones, not near them, and greedy and seeded sampled tokens are identical.

- Off by default: ``graph_steps`` is False and the eager loop is the one that runs.
- Long enough for the ring to wrap (window 8, 40 tokens), at batch 1 and 4, greedy and sampled.
- Steps are really replayed: the wrapper ``generate`` builds counts its replays.
- Refused, loudly: a model with memory layers (their aging is decided on the host), a padded batch.
"""

from __future__ import annotations

import numpy as np
import pytest

import grilly
from grilly.infer import generation
from grilly.infer.models import CubbyForCausalLM

from test_cubby import config


def model_of(memory=False, seed=7):
    rng = np.random.default_rng(seed)
    model = CubbyForCausalLM(config(memory=memory))
    with grilly.no_grad():
        for name, param in model.named_parameters():
            shape = tuple(param.shape)
            w = rng.standard_normal(shape) / np.sqrt(shape[-1] if len(shape) > 1 else 1)
            if name.endswith("norm.weight"):
                w = 1.0 + 0.1 * rng.standard_normal(shape)
            param.copy_(grilly.from_numpy(w.astype(np.float32)))
    return model


@pytest.fixture(scope="module")
def model():
    return model_of()


@pytest.fixture
def replays(monkeypatch):
    """The wrappers generate builds, to read their counters."""
    made = []
    real = generation.graphed

    def spy(fn, **kw):
        run = real(fn, **kw)
        made.append(run)
        return run
    monkeypatch.setattr(generation, "graphed", spy)
    return made


def test_off_by_default(model, replays):
    assert generation.GenerationConfig().graph_steps is False
    model.generate(grilly.tensor([[5, 9, 14]]), max_new_tokens=6)
    assert replays == []


def test_the_logits_are_bit_identical_step_by_step(model):
    prompt = grilly.tensor([[5, 9, 14, 2]])
    with grilly.no_grad():
        eager, graph = model.make_cache(1, 64), model.make_cache(1, 64, graph=True)
        a = model(prompt, past_key_values=eager, logits_to_keep=1).logits
        b = model(prompt, past_key_values=graph, logits_to_keep=1).logits
        step = grilly.graphed(lambda ids: model(ids, past_key_values=graph, logits_to_keep=1).logits)
        for i in range(24):
            assert a.numpy().tobytes() == b.numpy().tobytes(), f"step {i}"
            tok = grilly.tensor([[int(np.argmax(a.numpy()[0, -1]))]])
            a = model(tok, past_key_values=eager, logits_to_keep=1).logits
            before = step.replays
            b = step(tok)
            graph.position += step.replays - before          # a replay runs no host code: the mirror
        assert step.replays >= 20


@pytest.mark.parametrize("batch,sample", [(1, False), (4, False), (1, True), (4, True)])
def test_generate_gives_the_same_tokens(model, replays, batch, sample):
    prompt = grilly.tensor([[5, 9, 14, 2]] * batch)
    kw = dict(max_new_tokens=40, do_sample=sample, temperature=1.5, top_k=None)
    grilly.manual_seed(11)
    eager = model.generate(prompt, **kw).tolist()
    grilly.manual_seed(11)
    graph = model.generate(prompt, graph_steps=True, **kw).tolist()
    assert graph == eager
    assert replays and replays[-1].replays >= 30


def test_memory_layers_and_padding_are_refused():
    with pytest.raises(Exception, match="memory"):
        model_of(memory=True).make_cache(1, 32, graph=True)
    plain = model_of()
    with pytest.raises(NotImplementedError, match="padding"):    # Cubby refuses padding before graph steps
        plain.generate(grilly.tensor([[5, 9]]), max_new_tokens=3, graph_steps=True, compact_finished=True)



def test_a_finished_decode_lets_its_recording_go(model, replays):
    """A recording holds every buffer its step named, and the wrapper holds the cache: both go when generate returns,
    without the cycle collector. A self-referencing wrapper once kept them until it ran, gigabytes over a few hundred
    decodes on the card."""
    import gc
    import weakref
    gc.disable()
    try:
        model.generate(grilly.tensor([[5, 9, 14, 2]] * 2), max_new_tokens=12, graph_steps=True)
        assert replays[-1].replays > 0
        gone = weakref.ref(replays.pop())
        assert gone() is None
    finally:
        gc.enable()
