# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The scheduler's prefill hold (VLLM_PREFILL_DECODE_TARGET_TPS) in isolation."""

from types import SimpleNamespace

import pytest

from vllm.v1.core.sched import scheduler as sched_mod
from vllm.v1.core.sched.scheduler import Scheduler


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(sched_mod.time, "monotonic", c)
    return c


def _req(rid, tokens, prefill=False):
    return SimpleNamespace(request_id=rid, num_output_tokens=tokens, is_prefill_chunk=prefill)


def _sched(tps=40.0, max_steps=32, duty_file=""):
    s = Scheduler.__new__(Scheduler)
    s.prefill_duty_tps = tps
    s.prefill_duty_max_steps = max_steps
    s._duty_file = duty_file
    s._duty_defaults = (tps, max_steps)
    s._duty_file_read = 0.0
    s._duty_since = None
    s._duty_steps = 0
    s._duty_base = {}
    s.running = []
    return s


def test_off_by_default_and_before_first_prefill(clock):
    assert not _sched(tps=0.0)._prefill_duty_hold()
    s = _sched()
    s.running = [_req("a", 10)]
    assert not s._prefill_duty_hold()  # no prefill chunk scheduled yet


def test_holds_until_decodes_reach_target(clock):
    s = _sched(tps=40.0)
    a, b = _req("a", 10), _req("b", 50)
    long = _req("long", 0, prefill=True)
    s.running = [a, b, long]
    # A step that schedules a prefill chunk opens the window.
    s._note_prefill_duty({"long": 8192, "a": 1, "b": 1}, {})
    clock.t += 1.0  # the prefill step took a second; decodes got one token
    a.num_output_tokens += 1
    b.num_output_tokens += 1
    assert s._prefill_duty_hold()  # 1 token in 1 s < 40 tok/s
    for _ in range(39):
        s._note_prefill_duty({"a": 1, "b": 1}, {})  # decode-only steps
        clock.t += 0.001
        a.num_output_tokens += 1
        b.num_output_tokens += 1
    assert not s._prefill_duty_hold()  # 40 tokens in ~1.04 s


def test_slowest_request_decides(clock):
    s = _sched(tps=40.0)
    a, b = _req("a", 0), _req("b", 0)
    s.running = [a, b, _req("long", 0, prefill=True)]
    s._note_prefill_duty({"long": 4096, "a": 1, "b": 1}, {})
    clock.t += 1.0
    a.num_output_tokens = 100
    b.num_output_tokens = 10
    assert s._prefill_duty_hold()
    b.num_output_tokens = 40
    assert not s._prefill_duty_hold()


def test_bounded_by_max_steps(clock):
    s = _sched(tps=1000.0, max_steps=3)
    a = _req("a", 0)
    s.running = [a, _req("long", 0, prefill=True)]
    s._note_prefill_duty({"long": 8192, "a": 1}, {})
    clock.t += 1.0
    for _ in range(3):
        assert s._prefill_duty_hold()
        s._note_prefill_duty({"a": 1}, {})
    assert not s._prefill_duty_hold()


def test_spec_decode_steps_are_not_prefills(clock):
    s = _sched()
    a = _req("a", 0)
    s.running = [a, _req("long", 0, prefill=True)]
    s._note_prefill_duty({"long": 8192, "a": 1}, {})
    since = s._duty_since
    clock.t += 1.0
    # 1 + 4 drafts for "a" is a decode step, not a prefill chunk.
    s._note_prefill_duty({"a": 5}, {"a": [1, 2, 3, 4]})
    assert s._duty_since == since and s._duty_steps == 1


def test_new_decoder_measured_from_first_sight(clock):
    s = _sched(tps=40.0)
    s.running = [_req("long", 0, prefill=True)]
    s._note_prefill_duty({"long": 8192}, {})
    s.running.append(_req("late", 0))
    assert not s._prefill_duty_hold()  # just started decoding: no history yet
    assert "late" in s._duty_base


def test_file_overrides_and_falls_back(clock, tmp_path):
    f = tmp_path / "duty"
    s = _sched(tps=40.0, max_steps=32, duty_file=str(f))
    f.write_text("30 8")
    s._read_prefill_duty_file()
    assert (s.prefill_duty_tps, s.prefill_duty_max_steps) == (30.0, 8)
    f.unlink()
    clock.t += 2.0
    s._read_prefill_duty_file()
    assert (s.prefill_duty_tps, s.prefill_duty_max_steps) == (40.0, 32)
