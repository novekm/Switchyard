# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Switchyard picks only among the models NeMo Guardrails allows (a stub stands in for the CLI)."""

import json
import stat

import pytest

from switchyard.guardrails_pool import NoAllowedModel, eligible_from_decisions, pick_allowed
from switchyard.per_call import PerCallRoute

TARGETS = {
    "nemotron": "bedrock::nvidia.nemotron-super-3-120b",
    "llama": "bedrock::meta.llama3-70b-instruct-v1:0",
}
REQUEST = {"messages": [{"role": "user", "content": [{"type": "text", "text": "task"}]}]}


def stub(tmp_path, allow, code=2, garbage=False):
    """A stand-in for `nemoguardrails hooks-decide` that allows the named targets."""
    answers = [
        {
            "id": f"call-{name}",
            "subject": TARGETS[name],
            "decision": "allow" if name in allow else "deny",
        }
        for name in TARGETS
    ]
    body = "not json" if garbage else json.dumps({"decision": "deny", "decisions": answers})
    script = tmp_path / "fake-guardrails"
    script.write_text(f"#!/bin/sh\ncat <<'EOF'\n{body}\nEOF\nexit {code}\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


def test_only_allow_counts():
    decisions = {
        "decisions": [
            {"id": "call-nemotron", "decision": "allow"},
            {"id": "call-llama", "decision": "deny"},
        ]
    }
    assert eligible_from_decisions(TARGETS, decisions) == ("nemotron",)
    for bad in (
        {},
        {"decisions": "x"},
        {"decisions": [{"id": "call-llama", "decision": "ALLOW"}]},
        None,
    ):
        assert eligible_from_decisions(TARGETS, bad) == ()


async def test_only_the_allowed_model_is_ever_picked(tmp_path):
    route = PerCallRoute("pool", tuple(TARGETS))
    command = stub(tmp_path, allow={"nemotron"})
    for _ in range(20):
        decision = await pick_allowed(
            route,
            REQUEST,
            TARGETS,
            agent_name="release-reviewer",
            agent_digest="sha256:x",
            run_id="r1",
            command=command,
        )
        assert decision.target == "nemotron"


async def test_both_allowed_may_be_picked(tmp_path):
    route = PerCallRoute("pool", tuple(TARGETS))
    command = stub(tmp_path, allow={"nemotron", "llama"}, code=0)
    seen = {
        (
            await pick_allowed(
                route,
                REQUEST,
                TARGETS,
                agent_name="a",
                agent_digest="d",
                run_id="r",
                command=command,
            )
        ).target
        for _ in range(60)
    }
    assert seen == {"nemotron", "llama"}


@pytest.mark.parametrize("kind", ["none_allowed", "garbage", "missing_command", "bad_exit"])
async def test_no_decision_or_no_allow_is_an_error_not_a_fallback(tmp_path, kind):
    route = PerCallRoute("pool", tuple(TARGETS))
    command = {
        "none_allowed": stub(tmp_path, allow=set()),
        "garbage": stub(tmp_path, allow=set(), garbage=True),
        "missing_command": str(tmp_path / "absent"),
        "bad_exit": stub(tmp_path, allow=set(TARGETS), code=1),
    }[kind]
    with pytest.raises(NoAllowedModel):
        await pick_allowed(
            route, REQUEST, TARGETS, agent_name="a", agent_digest="d", run_id="r", command=command
        )


async def test_candidates_must_match_the_declared_pool(tmp_path):
    route = PerCallRoute("pool", ("nemotron",))
    with pytest.raises(ValueError, match="declared targets"):
        await pick_allowed(
            route,
            REQUEST,
            TARGETS,
            agent_name="a",
            agent_digest="d",
            run_id="r",
            command=stub(tmp_path, allow={"nemotron"}),
        )
