"""base-v2 (CubbyLLM's order 0144) in the Cubby model: what a test without CubbyLLM can pin.

CubbyLLM's ``tests/model/test_export_grilly_v2.py`` holds the logits to CubbyLLM's own torch model through its export.
Here:
- the parameter names and shapes are the export's;
- each attention layer has its window (the anchors' longer);
- decode equals the forward over a prompt, the rings wrapping, the anchor's too;
- the state stays one size at any length;
- a config at its defaults builds the 450M's modules;
- what is not ported says so.
"""

from __future__ import annotations

import numpy as np
import pytest

import grilly
from grilly.infer.models import CubbyConfig, CubbyForCausalLM

V2 = dict(vocab_size=40, hidden_size=16, num_hidden_layers=7, num_attention_heads=4, num_key_value_heads=2,
          window=4, anchor_every=3, anchor_window=8, conv=4, out_gate="silu", ffn_mult=3, ffn_hidden_mingru=43,
          ctx_dim=6, n_slots=3, gen_basis=3, gen_rank=2)


@pytest.fixture(scope="module")
def v2():
    grilly.manual_seed(0)
    return CubbyForCausalLM(CubbyConfig(**V2))


def test_the_names_and_shapes_are_the_exports(v2):
    shapes = {k: tuple(p.shape) for k, p in v2.named_parameters()}
    assert shapes["model.layers.0.mixer.qkv.weight"] == ((4 + 2 * 2) * 4, 16)          # queries, then keys, values
    assert shapes["model.layers.1.mixer.highway.weight"] == (4 * 16, 16)              # g, v, retention, s
    assert shapes["model.layers.1.mixer.highway.bias"] == (4 * 16,)
    assert shapes["model.layers.1.mixer.conv.weight"] == (16, 4)
    assert shapes["model.layers.1.ffn.gate_proj.weight"] == (43, 16)                 # trimmed on a MinGRU layer
    assert shapes["model.layers.0.ffn.gate_proj.weight"] == (48, 16)                 # ffn_mult on attention
    assert not any(".mixer.gate." in k or ".mixer.decay." in k for k in shapes)


def test_each_attention_layer_has_its_window(v2):
    c = v2.config
    assert c.attention_layers == (0, 3, 6) and [c.window_of(i) for i in c.attention_layers] == [4, 4, 8]
    state = v2.make_cache(1, 0)
    assert [tuple(k.shape) for k in state.keys] == [(1, 2, 4, 4), (1, 2, 4, 4), (1, 2, 8, 4)]
    assert sorted(state.lives) == [4, 8] and [[tuple(t.shape) for t in p] for p in state.past] == [[(1, 16)] * 3] * 4


def _ids(x):
    return grilly.from_numpy(np.asarray(x, dtype=np.int64))


def test_decode_is_the_forward_and_the_state_keeps_its_size(v2):
    x = np.random.default_rng(1).integers(0, 40, (1, 20))
    with grilly.no_grad():
        want = v2(_ids(x)).logits.numpy()[0]
        cache = v2.make_cache(1, 0)
        size = cache.nbytes
        got = [v2(_ids(x[:, s:s + 1]), past_key_values=cache).logits.numpy()[0, -1] for s in range(20)]
        assert cache.nbytes == size and cache.position == 20
        cache = v2.make_cache(1, 0)
        half = v2(_ids(x[:, :9]), past_key_values=cache).logits.numpy()[0]
        rest = [v2(_ids(x[:, s:s + 1]), past_key_values=cache).logits.numpy()[0, -1] for s in range(9, 20)]
    tol = 1e-4 * max(1.0, float(np.abs(want).max()))
    assert np.abs(np.stack(got) - want).max() <= tol                    # 20 > 8: both rings wrap
    assert np.abs(half - want[:9]).max() <= tol
    assert np.abs(np.stack(rest) - want[9:]).max() <= tol              # a prompt leaves the steps' state


def test_selected_rows_continue_as_they_would_have(v2):
    x = np.random.default_rng(2).integers(0, 40, (2, 14))
    with grilly.no_grad():
        both = v2.make_cache(2, 0)
        v2(_ids(x[:, :5]), past_key_values=both)
        both.select_rows(grilly.tensor([1]))
        got = [v2(_ids(x[1:, s:s + 1]), past_key_values=both).logits.numpy()[0, -1] for s in range(5, 14)]
        want = v2(_ids(x[1:])).logits.numpy()[0, 5:]
    assert np.abs(np.stack(got) - want).max() <= 1e-4 * max(1.0, float(np.abs(want).max()))


def test_a_steps_kernel_is_built_once(v2):
    """The step after the projection is one fused kernel whose graph is fixed: later tokens reuse it."""
    with grilly.no_grad():
        cache = v2.make_cache(1, 0)
        for t in (1, 2, 3):
            v2(_ids([[t]]), past_key_values=cache)
        n = grilly._C.generated_kernel_count()
        for t in (4, 5, 6):
            v2(_ids([[t]]), past_key_values=cache)
    assert grilly._C.generated_kernel_count() == n


def test_a_config_at_its_defaults_is_the_450ms_model():
    m = CubbyForCausalLM(CubbyConfig(vocab_size=40, hidden_size=16, num_hidden_layers=5, num_attention_heads=2))
    names = {k for k, _ in m.named_parameters()}
    assert "model.layers.1.mixer.gate.weight" in names and "model.layers.1.mixer.decay.bias" in names
    assert not any("highway" in k or "conv" in k for k in names)
    assert tuple(dict(m.named_parameters())["model.layers.0.mixer.qkv.weight"].shape) == (48, 16)
    assert sorted(m.make_cache(1, 0).lives) == [512] and m.make_cache(1, 0).past == []


@pytest.mark.parametrize("bad", [dict(highway="mixer"), dict(num_key_value_heads=3), dict(out_gate="relu")])
def test_what_is_not_ported_says_so(bad):
    with pytest.raises(ValueError):
        CubbyConfig(**dict(V2, **bad))
