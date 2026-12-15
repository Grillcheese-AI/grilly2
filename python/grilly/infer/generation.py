"""A decode loop with Hugging Face's ``generate()`` signature (CLAUDE.md
§11, step 4)::

    ids = model.generate(input_ids, max_new_tokens=50, do_sample=True,
                         temperature=0.7, top_k=20, top_p=0.8)

``GenerationMixin.generate`` takes ``inputs`` (or ``input_ids=``), a
``generation_config`` and HF's generation keyword arguments, with HF's
defaults. The supported ones are ``max_length``, ``max_new_tokens``,
``do_sample``, ``temperature``, ``top_k``, ``top_p``, ``repetition_penalty``,
``eos_token_id`` and ``pad_token_id``. It also takes ``attention_mask``,
``streamer``, ``logits_processor`` and ``prefix_allowed_tokens_fn``.
Anything else raises, naming it.

**Steering each token** (transformers' names and order): ``logits_processor``
is a callable ``(input_ids, scores) -> scores``, or a list of them, run on
each step's next-token logits after the repetition penalty and before
temperature, top-k, top-p and the draw; ``prefix_allowed_tokens_fn(batch_id,
input_ids) -> list[int]`` lets each row draw only the ids it returns, and runs
before the caller's processors. Both stay on the device
(:mod:`grilly.infer.logits_process`). With both ``None`` the loop is the one
without them: the same kernels, the same tokens.

**Batches of unequal length** go in left-padded, as transformers wants for a
decoder-only model: ``attention_mask`` 0 on each row's leading padding, 1 on
its tokens. Right padding is refused, since each row continues from its
last position. A padded batch runs on the model's
:class:`~grilly.infer.cache.PaddedKVCache` and **drops rows as they
finish**: once a quarter of the running rows have reached EOS, the cache,
the per-row state and any module holding per-row data (``select_rows``) are
cut down to the rows still going, so a batch stops paying for streams that
are done. The returned sequences are unchanged by it: every row is still
there, padded after its EOS. ``compact_finished=True`` (grilly's own field)
runs an equal-length batch the same way. Under sampling, dropping rows
changes which random numbers each row draws, so it samples differently
from the same seed without it; greedy decoding is unaffected.

**A vocabulary shortlist** (grilly's own): a model with ``hidden()`` - its
forward without the head - can carry a
:class:`~grilly.infer.shortlist.ShortlistHead` built over its head's weight
as ``model.shortlist``. Greedy decoding of one row with no repetition
penalty and no processors then picks each token with it, scoring only the
rows its route keeps, where the full head scores every row; the token is
the full head's whenever that row is in the route's union. Anything else -
sampling, a penalty, a processor, a batch, padding - runs the full head as
before, and so does ``use_shortlist=False``. Rebuild the shortlist after
changing the head's weight: it keeps the rows' sign bits from when it was
built.

**One prompt, many samples** (grilly's own): a batch whose rows are all
the same prompt - the batch transformers' ``num_return_sequences`` builds -
runs the prompt once, on one row, and copies its state to every row, when
the model's cache has ``select_rows`` and no submodule holds data of its
own per row (a LoRA population's noise makes every row a different model).
Every row then starts from the one-row prompt's logits, which differ from
the batch's by float32's rounding only, and the prompt costs one row's
time instead of the batch's. ``share_prefill=False`` runs every row's
prompt.

The prompt runs once, then one token per step against a GPU KV cache.
Sampling happens on the device (``grilly.infer.sampling``). Each step reads
back only the sampled token ids, for stopping at EOS and for the streamer.
Randomness comes from grilly's global generator, which ``manual_seed``
seeds, as torch's does for transformers.

It returns the sequences, prompt first, as int64 ``(batch, length)``.
Finished rows are padded with ``pad_token_id``, which defaults to the EOS
id, as in transformers.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

from .. import Tensor, _not_yet, _require_tensor, cat, int64, no_grad, tensor
from . import logits_process, sampling

__all__ = ["CausalLMOutput", "GenerationConfig", "GenerationMixin"]


@dataclass
class CausalLMOutput:
    """What a causal language model's forward returns: ``logits`` and the
    cache it continued."""

    logits: Tensor
    past_key_values: object = None


@dataclass
class GenerationConfig:
    """The ``transformers.GenerationConfig`` fields grilly's loop uses, with
    their defaults."""

    max_length: int = 20
    max_new_tokens: int | None = None
    do_sample: bool = False
    temperature: float = 1.0
    top_k: int | None = 50
    top_p: float | None = 1.0
    repetition_penalty: float = 1.0
    eos_token_id: int | list | None = None
    pad_token_id: int | None = None
    num_beams: int = 1
    use_cache: bool = True
    #: grilly's own: drop finished rows from an equal-length batch too (a
    #: left-padded batch always drops them). Not a transformers field.
    compact_finished: bool = False
    #: grilly's own: let ``model.shortlist`` pick greedy tokens when it can
    #: (see the module docstring); False runs the full head. Not a
    #: transformers field.
    use_shortlist: bool = True
    #: grilly's own: a batch of one prompt runs it once (see the module
    #: docstring); False runs every row's. Not a transformers field.
    share_prefill: bool = True


_FIELDS = {f.name for f in fields(GenerationConfig)}


class GenerationMixin:
    """``generate`` for a causal LM whose forward is
    ``forward(input_ids, past_key_values=None, logits_to_keep=0)`` and which
    has ``make_cache(batch_size, max_length)``. A model with
    ``supports_padding = True`` also takes ``make_cache(..., keep=mask)``,
    returning a cache with ``select_rows``, and runs left-padded batches. A
    model with ``hidden(input_ids, past_key_values=None, logits_to_keep=0)``
    - the state its head reads, (batch, T, hidden) - can decode with a
    ``shortlist``."""

    supports_padding = False

    generation_config: GenerationConfig | None = None

    #: A :class:`~grilly.infer.shortlist.ShortlistHead` over the head's
    #: weight, for greedy decoding to pick tokens with (the module
    #: docstring says when); None runs the full head.
    shortlist = None

    def generate(self, inputs=None, generation_config: GenerationConfig | None = None, logits_processor=None,
                 prefix_allowed_tokens_fn=None, streamer=None, **kwargs) -> Tensor:
        if inputs is None:
            inputs = kwargs.pop("input_ids", None)
        if inputs is None:
            raise ValueError("generate() needs `inputs` (or `input_ids`): the prompt's token ids")
        ids = _require_tensor("inputs", inputs)
        if ids.dtype is not int64 or ids.dim() != 2:
            raise ValueError(f"`inputs` must be int64 (batch, length), got {ids.dtype} {tuple(ids.shape)}")
        mask = kwargs.pop("attention_mask", None)
        keep = None if mask is None else _left_padding(_require_tensor("attention_mask", mask), tuple(ids.shape))
        config = replace(generation_config or self.generation_config or GenerationConfig())
        unused = [k for k in kwargs if k not in _FIELDS]
        if unused:
            raise ValueError(f"The following `model_kwargs` are not used by the model: {unused}")
        for k, v in kwargs.items():
            setattr(config, k, v)
        if config.num_beams != 1:
            raise _not_yet("generate() with num_beams > 1 (beam search)")
        if not config.use_cache:
            raise _not_yet("generate(use_cache=False)")
        padded = keep is not None or bool(config.compact_finished)
        if padded and not self.supports_padding:
            raise _not_yet(f"generate() with padding in attention_mask (batches of unequal length) "
                           f"or compact_finished for {type(self).__name__}")

        batch, prompt = ids.shape
        total = prompt + config.max_new_tokens if config.max_new_tokens is not None else config.max_length
        steps = total - prompt
        eos = config.eos_token_id
        eos = set() if eos is None else {eos} if isinstance(eos, int) else set(eos)
        pad = config.pad_token_id
        if pad is None and eos:
            pad = min(eos)
        rows = [list(r) for r in ids.tolist()]
        processors = logits_process.as_list(logits_processor, prefix_allowed_tokens_fn)
        prefix = next((p for p in processors if isinstance(p, logits_process.PrefixConstrainedLogitsProcessor)), None)
        if streamer is not None:
            streamer.put(ids)
        if steps <= 0:
            if streamer is not None:
                streamer.end()
            return ids
        head = self._shortlist_for(config, batch, padded, processors)
        if head is not None:
            with no_grad():
                self._generate_with_shortlist(head, ids, rows[0], total, steps, eos, streamer)
            if streamer is not None:
                streamer.end()
            return tensor(rows)

        with no_grad():
            share = not padded and self._shares_prompt(config, rows)
            if padded:
                cache = self.make_cache(batch, total, keep=keep if keep is not None else [[1] * prompt] * batch)
            else:
                cache = self.make_cache(1 if share else batch, total)
                if share and not callable(getattr(cache, "select_rows", None)):
                    share, cache = False, self.make_cache(batch, total)
            history = ids if config.repetition_penalty not in (None, 1.0) or processors else None
            unfinished = [True] * batch
            active = list(range(batch))  # the batch row each running row is
            undo: list = []
            try:
                if share:  # the prompt on one row, its state and logits copied to every row
                    out = self(tensor(rows[:1]), past_key_values=cache, logits_to_keep=1)
                    every = tensor([0] * batch)
                    cache.select_rows(every)
                    out = CausalLMOutput(out.logits.index_select(0, every), cache)
                else:
                    out = self(ids, past_key_values=cache, logits_to_keep=1)
                for step in range(steps):
                    n = len(active)
                    logits = out.logits.reshape(n, -1)
                    if processors:  # the penalty, the processors, then the one kernel for the rest
                        if prefix is not None:
                            prefix.batch_ids = active
                        logits = processors(history, sampling.processed_logits(
                            logits, history, repetition_penalty=config.repetition_penalty))
                        nxt = sampling.next_token(logits, None, do_sample=config.do_sample,
                                                  temperature=config.temperature, top_k=config.top_k,
                                                  top_p=config.top_p, repetition_penalty=1.0)
                    else:
                        nxt = sampling.next_token(logits, history, do_sample=config.do_sample,
                                                  temperature=config.temperature, top_k=config.top_k,
                                                  top_p=config.top_p, repetition_penalty=config.repetition_penalty)
                    drawn = nxt.tolist()
                    toks = [pad] * batch
                    for i, r in enumerate(active):
                        if unfinished[r]:
                            toks[r] = drawn[i]
                            if drawn[i] in eos:
                                unfinished[r] = False
                    for r in range(batch):
                        rows[r].append(toks[r])
                    if streamer is not None:
                        streamer.put(tensor(toks))
                    if not any(unfinished) or step == steps - 1:
                        break
                    going = [i for i, r in enumerate(active) if unfinished[r]]
                    if padded and 4 * len(going) <= 3 * n:  # a quarter or more of the rows are done
                        index = tensor(going)
                        self._select_rows(cache, index, undo)
                        if history is not None:
                            history = history.index_select(0, index)
                        active = [active[i] for i in going]
                        step_ids = tensor([[drawn[i]] for i in going])
                    elif len(going) == n or pad is None:
                        step_ids = nxt.reshape(n, 1)
                    else:
                        step_ids = tensor([[toks[r]] for r in active])
                    if history is not None:
                        history = cat([history, step_ids], 1)
                    out = self(step_ids, past_key_values=cache, logits_to_keep=1)
            finally:
                for restore in reversed(undo):  # modules get their whole batch back
                    restore()
        if streamer is not None:
            streamer.end()
        return tensor(rows)

    def _shares_prompt(self, config: GenerationConfig, rows: list) -> bool:
        """Whether this batch may run its prompt once: ``share_prefill``,
        two rows or more, every row the same prompt, and no submodule
        holding data of its own per row (``holds_rows``; a module with
        ``select_rows`` that does not say is taken to hold some). The
        cache's ``select_rows`` is checked once it exists."""
        if not config.share_prefill or len(rows) < 2 or any(r != rows[0] for r in rows[1:]):
            return False
        return not any(getattr(m, "holds_rows", True) for m in self.modules()
                       if m is not self and callable(getattr(m, "select_rows", None)))

    def _shortlist_for(self, config: GenerationConfig, batch: int, padded: bool, processors):
        """``self.shortlist`` when this decode may use it: greedy, one row,
        no padding, no repetition penalty and no processors. Otherwise
        None, and the full head runs."""
        head = self.shortlist
        if head is None or not config.use_shortlist:
            return None
        if (config.do_sample or batch != 1 or padded or processors
                or config.repetition_penalty not in (None, 1.0)):
            return None
        if not callable(getattr(self, "hidden", None)):
            raise TypeError(f"{type(self).__name__} has a shortlist but no hidden() to give it the state")
        return head

    def _generate_with_shortlist(self, head, ids: Tensor, row: list, total: int, steps: int, eos: set,
                                 streamer) -> None:
        """Greedy decoding of one row with ``head`` picking each token from
        the state the full head would read; the tokens go onto ``row``.
        The route's successors are those of the token just fed in."""
        cache = self.make_cache(1, total)
        x = self.hidden(ids, past_key_values=cache, logits_to_keep=1)
        for step in range(steps):
            tok = head.argmax(x, prev=row[-1])
            row.append(tok)
            if streamer is not None:
                streamer.put(tensor([tok]))
            if tok in eos or step == steps - 1:
                break
            x = self.hidden(tensor([[tok]]), past_key_values=cache, logits_to_keep=1)

    def _select_rows(self, cache, index, undo: list) -> None:
        """Keep only batch rows ``index`` (int64) of everything that holds a
        row per stream: the cache, and every submodule with
        ``select_rows`` (a LoRA population's per-row noise). A module's
        ``select_rows`` returns its undo, collected in ``undo`` so
        ``generate`` hands the modules back as it found them. A model with
        more per-row state extends this."""
        cache.select_rows(index)
        for module in self.modules():
            select = getattr(module, "select_rows", None) if module is not self else None
            if select is not None:
                undo.append(select(index))


def _left_padding(mask: Tensor, shape: tuple):
    """The rows of a 0/1 ``attention_mask``, or None when it is all ones.

    Padding must be on the left — zeros, then ones, and at least one one —
    because generation continues each row from its last position, and with
    right padding that position is a pad."""
    if tuple(mask.shape) != shape:
        raise ValueError(f"attention_mask is {tuple(mask.shape)} and the inputs are {shape}")
    rows = mask.tolist()
    if all(v == 1 for row in rows for v in row):
        return None
    for i, row in enumerate(rows):
        if any(v not in (0, 1) for v in row):
            raise ValueError("attention_mask must hold only 0s and 1s")
        first = row.index(1) if 1 in row else len(row)
        if first == len(row) or any(v != 1 for v in row[first:]):
            raise ValueError(
                f"attention_mask row {i} is not left-padded (zeros, then ones, at least one one): "
                "generate() continues each row from its last position, so padding goes on the left")
    return [[int(v) for v in row] for row in rows]
