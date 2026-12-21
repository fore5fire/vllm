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
