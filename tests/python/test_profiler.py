"""grilly.profiler: what a profile records, and that it changes nothing it measures.

- Off is the default: a profile records nothing until it is entered, and the numbers an op gives are the same bit
  for bit with the profiler on as off (it adds two timestamps around a command, never a command).
- On: one dispatch event per kernel launch, in order, carrying the shader's name, its workgroups and the label of the
  innermost record_function around it; the submit that closes the batch carries its wait; a read-back is a download
  with its bytes. Where the queue gives timestamps, every dispatch has the card's time (> 0) and none is untimed.
- record_modules labels a module's work by its class name and puts its forward back after.
"""

import numpy as np
import pytest

import grilly
from grilly import _C, profiler


def test_numbers_are_the_same_with_the_profiler_on():
    rng = np.random.default_rng(0)
    x = grilly.tensor(rng.standard_normal((64, 128)).astype(np.float32))
    w = grilly.tensor(rng.standard_normal((128, 96)).astype(np.float32))
    off = np.asarray((grilly.relu(x @ w)).tolist(), np.float32)
    with profiler.profile():
        on = np.asarray((grilly.relu(x @ w)).tolist(), np.float32)
    assert off.tobytes() == on.tobytes()


def test_a_profile_records_dispatches_labels_submits_and_downloads():
    rng = np.random.default_rng(1)
    x = grilly.tensor(rng.standard_normal((32, 64)).astype(np.float32))
    w = grilly.tensor(rng.standard_normal((64, 64)).astype(np.float32))
    with profiler.profile() as prof:
        with profiler.record_function("outer"):
            y = x @ w
            with profiler.record_function("inner"):
                z = grilly.relu(y)
        float(z.sum())
    kinds = [e.kind for e in prof.events]
    disp = [e for e in prof.events if e.kind == "dispatch"]
    assert disp and all(e.name for e in disp) and all(min(e.groups) >= 1 for e in disp)
    assert {e.label for e in disp} >= {"outer", "inner"}
    relu = [e for e in disp if e.label == "inner"]
    assert relu and all("relu" in e.name for e in relu)
    assert "submit" in kinds and kinds.index("submit") > kinds.index("dispatch")
    sub = [e for e in prof.events if e.kind == "submit"]
    assert all(e.wait_ns >= 0 and e.gpu_ns is None for e in sub)
    down = [e for e in prof.events if e.kind == "download"]
    assert down and down[-1].bytes == 4                   # the sum, one float32
    if prof.gpu:
        assert prof.untimed == 0 and all(e.gpu_ns is not None and e.gpu_ns > 0 for e in disp)
    regions = prof.regions
    assert regions["outer"].calls == 1 and regions["inner"].calls == 1
    assert regions["outer"].host_ns >= regions["inner"].host_ns


def test_events_stay_until_the_next_profile_and_nothing_is_recorded_outside_one():
    x = grilly.ones(8, 8)
    with profiler.profile() as first:
        float((x + x).sum())
    n = len(first.events)
    float((x * x).sum())                                  # outside: not recorded
    assert len(first.events) == n and n > 0
    with profiler.profile() as second:
        pass
    assert second.events == [] or all(e.kind in ("submit", "download") for e in second.events)


def test_a_profile_cannot_nest():
    with profiler.profile():
        with pytest.raises(RuntimeError):
            with profiler.profile():
                pass


def test_record_modules_labels_by_class_and_restores_forward():
    lin = grilly.nn.Linear(16, 8)
    model = grilly.nn.Sequential(lin, grilly.nn.ReLU())
    x = grilly.ones(4, 16)
    with profiler.profile() as prof, profiler.record_modules(model):
        float(model(x).sum())
    labels = {e.label for e in prof.events if e.kind == "dispatch"}
    assert "Linear" in labels and "ReLU" in labels
    assert "forward" not in vars(lin)


def test_the_shim_reports_whether_the_queue_has_timestamps():
    gpu = _C.profile_start(16)
    _C.profile_stop()
    assert gpu in (True, False)


def test_the_card_times_add_up_to_the_batch_wait():
    """The timestamps bracket the work: a batch of weight-bound linears (both kernels, gemv at one row and the tiled
    one at three) is timed at half or more of the host's wait for it (98-99% measured on the RX 6750 XT). With the
    opening timestamp at BOTTOM_OF_PIPE that card's driver held it until the command had run: 6-18% of the wait was
    timed (a gemv reading 8 MB at 1.8 us). The bar sits between the two, well clear of both: other work on a shared
    card stretches the wait (one run in three of the full suite fell under 90%), never the timed share."""
    rng = np.random.default_rng(2)
    w = grilly.tensor((rng.standard_normal((2048, 1024)) * .02).astype(np.float32))
    F = grilly.nn.functional
    for rows in (1, 3):
        x = grilly.tensor(rng.standard_normal((rows, 1024)).astype(np.float32))
        float(F.linear(x, w).sum())
        with profiler.profile() as prof:
            for _ in range(64):
                y = F.linear(x, w)
            float(y.sum())
        if not prof.gpu:
            pytest.skip("this queue gives no timestamps")
        timed = sum(e.gpu_ns for e in prof.events if e.gpu_ns is not None)
        wait = sum(e.wait_ns for e in prof.events if e.kind == "submit")
        assert 0.5 * wait <= timed <= wait * 1.05, (rows, timed, wait)
