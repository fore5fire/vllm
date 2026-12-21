# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The decode-rate prefill hold (VLLM_PREFILL_DECODE_TARGET_TPS): its
VLLM_PREFILL_DECODE_MAX_STEPS bound and the exemption for short tails."""

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.outputs import ModelRunnerOutput

pytestmark = pytest.mark.cpu_test

MAX_STEPS = 8
EXEMPT = 256


def _scheduler():
    scheduler = create_scheduler(max_num_batched_tokens=1024, max_num_seqs=32)
    # A target no decode reaches: every window holds until MAX_STEPS.
    scheduler.prefill_duty_tps = 1e9
    scheduler.prefill_duty_max_steps = MAX_STEPS
    scheduler.prefill_hold_exempt_tokens = EXEMPT
    scheduler.skip_unfit_waiting = True
    scheduler._duty_file = None
    return scheduler


def _add(scheduler, req_id: str, num_tokens: int) -> None:
    (request,) = create_requests(
        1, num_tokens=num_tokens, max_tokens=10_000, ignore_eos=True, req_ids=[req_id]
    )
    scheduler.add_request(request)


def _step(scheduler) -> dict[str, int]:
    output = scheduler.schedule()
    req_ids = list(output.num_scheduled_tokens)
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[
                [] if scheduler.requests[r].is_prefill_chunk else [0] for r in req_ids
            ],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    return dict(output.num_scheduled_tokens)


def _start_window(scheduler) -> None:
    """A decoding request, then a prefill step that opens a hold window."""
    _add(scheduler, "dec", 16)
    _step(scheduler)
    _step(scheduler)
    _add(scheduler, "open", 2000)
    while scheduler.requests["open"].is_prefill_chunk or (
        scheduler.requests["open"].num_computed_tokens
        < scheduler.requests["open"].num_prompt_tokens
    ):
        _step(scheduler)


def test_exempt_tails_do_not_extend_the_bound():
    scheduler = _scheduler()
    _start_window(scheduler)
    _add(scheduler, "cold", 4000)
    first_cold_step = None
    for step in range(4 * MAX_STEPS):
        if step % 3 == 0:
            # A cached turn's tail arrives every few steps.
            _add(scheduler, f"tail{step}", 64)
        scheduled = _step(scheduler)
        if "cold" in scheduled:
            first_cold_step = step
            break
    assert first_cold_step is not None
    # The window opened by the last non-exempt prefill ends after MAX_STEPS
    # held steps; the step after its first one-step-late check releases.
    assert first_cold_step <= MAX_STEPS + 1


def test_exempt_tokens_are_capped_per_window():
    scheduler = _scheduler()
    _start_window(scheduler)
    for i in range(5):
        _add(scheduler, f"tail{i}", 100)
    exempt = 0
    for _ in range(MAX_STEPS - 2):
        scheduled = _step(scheduler)
        # Prefill tokens only: a tail that finished prefilling decodes one a step.
        exempt += sum(n for r, n in scheduled.items() if r.startswith("tail") and n > 1)
    # Two 100-token tails fit the 256-token allowance; the rest wait.
    assert exempt == 200
    waiting = [r for r in ("tail2", "tail3", "tail4") if r in scheduler.requests]
    assert all(scheduler.requests[r].num_computed_tokens == 0 for r in waiting)
    # Once the window runs out, the held tails go.
    for _ in range(4):
        _step(scheduler)
    assert all(scheduler.requests[r].num_computed_tokens > 0 for r in waiting)


def test_decode_rate_lands_near_the_target(monkeypatch):
    """Decodes accepting a varying number of drafts per step get about the
    target rate during a long prefill: the slowest about at it, the typical
    one not far above it."""
    import random
    import statistics

    from vllm.v1.core.sched import scheduler as scheduler_module
    from vllm.v1.outputs import DraftTokenIds

    clock = [1000.0]
    monkeypatch.setattr(scheduler_module.time, "monotonic", lambda: clock[0])
    rng = random.Random(0)
    target = 25.0
    # Small steps so a prompt within the test model's 2,048-token context
    # takes ~60 chunks: 8 decodes of 4 tokens each leave 32 for the chunk.
    scheduler = create_scheduler(
        max_num_batched_tokens=64, max_num_seqs=32, num_speculative_tokens=3
    )
    scheduler.prefill_duty_tps = target
    scheduler.prefill_duty_max_steps = 256
    scheduler.prefill_hold_exempt_tokens = 16
    scheduler._duty_file = None
    decoders = [f"dec{i}" for i in range(8)]
    for req_id in decoders:
        _add(scheduler, req_id, 16)

    def step() -> dict[str, int]:
        output = scheduler.schedule()
        req_ids = list(output.num_scheduled_tokens)
        sampled = []
        for r in req_ids:
            if scheduler.requests[r].is_prefill_chunk:
                sampled.append([])
            elif r in output.scheduled_spec_decode_tokens:
                # 1-4 tokens per verify step, 2.5 on average.
                sampled.append([0] * (1 + rng.randint(0, 3)))
            else:
                sampled.append([0])
        prefill = any(
            n > 1 + len(output.scheduled_spec_decode_tokens.get(r, ()))
            for r, n in output.num_scheduled_tokens.items()
        )
        # A chunk-carrying step takes as long as several decode steps.
        clock[0] += 0.15 if prefill else 0.02
        scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=req_ids,
                sampled_token_ids=sampled,
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            ),
        )
        decoding = [
            r for r in req_ids if not scheduler.requests[r].is_prefill_chunk
        ]
        scheduler.update_draft_token_ids(
            DraftTokenIds(decoding, [[0, 0, 0] for _ in decoding])
        )
        return dict(output.num_scheduled_tokens)

    for _ in range(20):
        step()
    _add(scheduler, "cold", 1900)
    start = clock[0]
    tokens0 = {r: scheduler.requests[r].num_output_tokens for r in decoders}
    while scheduler.requests["cold"].num_output_tokens == 0:
        step()
    elapsed = clock[0] - start
    rates = [
        (scheduler.requests[r].num_output_tokens - tokens0[r]) / elapsed
        for r in decoders
    ]
    # The balance carried in from before the prefill (at most
    # PREFILL_DUTY_BALANCE_SECONDS) is spent during it: a few percent of a
    # prefill this short. The per-window rule gave every request 42-45 here.
    assert min(rates) >= 0.9 * target, rates
    assert statistics.median(rates) <= 1.15 * target, rates
