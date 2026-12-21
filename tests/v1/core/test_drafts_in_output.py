# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_DRAFTS_IN_OUTPUT: drafts for a structured-output verify step come from
step outputs only when they are the ones the worker holds."""

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput

pytestmark = pytest.mark.cpu_test


def _output(req_ids, drafts=None):
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[[0] for _ in req_ids],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
        draft_token_ids=drafts,
    )


@pytest.fixture
def scheduler(monkeypatch):
    monkeypatch.setenv("VLLM_DRAFTS_IN_OUTPUT", "1")
    return create_scheduler(async_scheduling=True, num_speculative_tokens=3)


def test_drafts_from_the_last_processed_output(scheduler):
    (request,) = create_requests(1, num_tokens=8, max_tokens=100, req_ids=["r"])
    scheduler.add_request(request)
    prefill = scheduler.schedule()
    drafts = DraftTokenIds(["r"], [[5, 6, 7]])
    scheduler.update_from_output(prefill, _output(["r"], drafts))
    assert request.output_draft_token_ids == [5, 6, 7]

    verify = scheduler.schedule()
    assert "r" in verify.scheduled_spec_decode_tokens
    drafts = scheduler.draft_token_ids_from_outputs(verify)
    assert drafts is not None
    assert drafts.req_ids == ["r"] and drafts.draft_token_ids == [[5, 6, 7]]
    # Trimming and padding work on a copy.
    scheduler.update_draft_token_ids_in_output(drafts, verify)
    assert request.output_draft_token_ids == [5, 6, 7]

    # Another step of the request in flight: its output would replace the
    # worker's drafts first, so they are not known yet.
    request.num_output_placeholder_steps += 1
    assert scheduler.draft_token_ids_from_outputs(verify) is None
    request.num_output_placeholder_steps -= 1

    # An output without drafts clears them.
    scheduler.update_from_output(verify, _output(["r"]))
    assert request.output_draft_token_ids is None


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_DRAFTS_IN_OUTPUT", raising=False)
    scheduler = create_scheduler(async_scheduling=True, num_speculative_tokens=3)
    (request,) = create_requests(1, num_tokens=8, max_tokens=100, req_ids=["r"])
    scheduler.add_request(request)
    prefill = scheduler.schedule()
    drafts = DraftTokenIds(["r"], [[5, 6, 7]])
    scheduler.update_from_output(prefill, _output(["r"], drafts))
    assert request.output_draft_token_ids is None
    verify = scheduler.schedule()
    assert scheduler.draft_token_ids_from_outputs(verify) is None
