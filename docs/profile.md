# Profiling a step: `grilly.profiler`

Where the time of a step goes, split between the host and the card, for any model.

```python
from grilly import profiler

with profiler.profile() as prof, profiler.record_modules(model):
    model.generate(ids, max_new_tokens=64)
print(prof.table())
```

`profile` and `record_function` are torch.profiler's names. `record_modules` is the
one addition: it wraps every submodule's `forward` in `record_function(<class name>)`
for the length of a `with` block, then puts the forwards back. A model whose decode
step calls another method than `forward` (a recurrent layer's `step`) is labelled the
same way by wrapping that method in `record_function` yourself.

## What is recorded

Off is the default, and costs one branch in each shim call. On, the shim keeps one
event per:

| event | host time | card time | other |
|---|---|---|---|
| dispatch | the shim's time recording it (descriptor set, bind, push) | yes | shader name, workgroups |
| copy, fill, staged upload | the shim's time recording it | yes | bytes |
| submit | handing the batch to the queue | — | the host's wait for the batch |
| download, upload (unbatched) | the whole transfer | — | bytes |

Every event carries the label of the innermost `record_function` open when it happened,
the batch it was recorded in, and the host clock from the start of the profile.
`prof.regions` has each label's calls and wall time from entry to exit (children
included): this is the Python side of the work, which the shim cannot see.

**The card's time** comes from two Vulkan timestamps written into the batch around each
recorded command: the first at `TOP_OF_PIPE`, which is written when the queue reaches the
command (after the full barrier grilly records before every command, so after everything
earlier has finished), the second at `BOTTOM_OF_PIPE`, once the command has finished.
Their difference is the command's own time on the card. What it does not include is the
barrier between two commands, so a batch's wait minus the sum of its commands' card times
is that gap (under 1% for weight-bound work on the RX 6750 XT).

The first timestamp was at `BOTTOM_OF_PIPE` at first, and that was wrong: that card's
driver held the write until the command after it had run, so a gemv reading 8 MB was
timed at 1.8 us against a 31 us wait. `test_the_card_times_add_up_to_the_batch_wait`
pins the fix: the timed sum of a batch of linears is half or more of its wait (98-99%
measured; the bug timed 6-18%). This was read on one card and driver only: the RX 6750 XT
under AMD's Windows Vulkan driver. `TOP_OF_PIPE` then `BOTTOM_OF_PIPE` is the pairing
the Vulkan spec describes for any queue, but another driver could place either write
differently. On a new card, run that test first and compare a batch's timed sum with
its wait.

Timestamps need a compute queue whose `timestampValidBits` is not zero. `profile.gpu`
says whether the queue gave them; where it does not, `gpu_ns` is `None` and the split is
by the host's waits alone. Up to `per_batch` commands a batch are timed (4,096 by
default; a batch holds at most 1,024 launches); `profile.untimed` counts any past it.

The profile adds two timestamps per command and nothing else: the same commands are
recorded and run, and the numbers they produce are the same bit for bit
(`tests/python/test_profiler.py`). It does add host time (an event a call, and the
labels' bookkeeping), so a step under the profiler is longer than without it: time the
step without it, and read the profile for the split.

## Reading a decode step

A step is the work between two read-backs of the drawn ids. Per step, `prof.events`
gives:

- the dispatches, by label and by shader: how many, the host's recording time, the
  card's time;
- the submits: how many batches the step was cut into (a batch is submitted when it
  reaches 1,024 launches, or when something is read back), each with its wait;
- the downloads: the read-back itself, apart from the wait before it.

The shim's API (`gc_shim.h`): `gc_profile_start`, `gc_profile_label`,
`gc_profile_stop`, `gc_profile_events`; in Rust, `Device::profile_start`,
`profile_label`, `profile_stop`; in Python, `grilly._C.profile_start`,
`profile_label`, `profile_stop`, which `grilly.profiler` wraps.
