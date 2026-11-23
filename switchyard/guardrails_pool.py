# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Give Switchyard only the models a NeMo Guardrails policy allows.

The per-call route (`switchyard.per_call.PerCallRoute`) picks among the targets it is told are
eligible. This module builds that eligible set from NeMo Guardrails' own decision on each
candidate model, asked with `nemoguardrails hooks-decide`. A model with no `allow` decision is not
eligible: a denial, an error, a missing answer or an unreadable answer all leave it out, and an
empty eligible set is an error, never a fallback to the full pool.

Nothing here calls a model or holds a credential. The host sends the request to the chosen target.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from collections.abc import Mapping
from typing import Any

from switchyard.per_call import CallDecision, PerCallRoute


class NoAllowedModel(RuntimeError):
    """No candidate model is allowed by the policy."""


def eligible_from_decisions(
    targets: Mapping[str, str], decisions: Mapping[str, Any]
) -> tuple[str, ...]:
    """Targets whose Guardrails decision is exactly ``allow``, in declared order.

    ``targets`` maps a Switchyard target name to the subject Guardrails decides on
    (for example ``bedrock::nvidia.nemotron-super-3-120b``). ``decisions`` is the JSON that
    ``hooks-decide`` printed: ``{"decisions": [{"id", "subject", "decision", ...}]}``.
    """
    answers = decisions.get("decisions") if isinstance(decisions, Mapping) else None
    allowed_ids: set[str] = set()
    if isinstance(answers, list):
        for answer in answers:
            if (
                isinstance(answer, Mapping)
                and answer.get("decision") == "allow"
                and isinstance(answer.get("id"), str)
            ):
                allowed_ids.add(answer["id"])
    return tuple(name for name in targets if f"call-{name}" in allowed_ids)


def action_file_content(targets: Mapping[str, str], run_id: str) -> list[dict[str, Any]]:
    """The `call_model` actions to ask Guardrails about, one per candidate target."""
    return [
        {
            "id": f"call-{name}",
            "kind": "call_model",
            "agent": "$",
            "depth": 0,
            "model": subject,
            "run": run_id,
        }
        for name, subject in targets.items()
    ]


async def ask_hooks_decide(
    targets: Mapping[str, str],
    *,
    agent_name: str,
    agent_digest: str,
    run_id: str,
    command: str = "nemoguardrails",
    timeout_seconds: float = 30.0,
) -> dict[str, Any]:
    """Run ``<command> hooks-decide`` for every candidate and return its JSON answer.

    Exit code 2 means at least one decision is deny: the JSON is still read. Any other failure,
    a timeout or output that is not JSON raises, and the caller treats that as no decision.
    """
    with tempfile.TemporaryDirectory() as folder:
        action = os.path.join(folder, "model-calls.json")
        with open(action, "w", encoding="utf-8") as handle:
            json.dump(action_file_content(targets, run_id), handle)
        process = await asyncio.create_subprocess_exec(
            command,
            "hooks-decide",
            "--agent-name",
            agent_name,
            "--agent-digest",
            agent_digest,
            "--action",
            action,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, _err = await asyncio.wait_for(process.communicate(), timeout_seconds)
        except TimeoutError:
            process.kill()
            raise
    if process.returncode not in (0, 2):
        raise RuntimeError(f"hooks-decide failed with exit code {process.returncode}")
    decided = json.loads(out)
    if not isinstance(decided, dict):
        raise RuntimeError("hooks-decide did not print a JSON object")
    return decided


async def pick_allowed(
    route: PerCallRoute,
    request: dict[str, Any],
    targets: Mapping[str, str],
    *,
    agent_name: str,
    agent_digest: str,
    run_id: str,
    command: str = "nemoguardrails",
) -> CallDecision:
    """Ask Guardrails about every candidate, then let Switchyard choose among the allowed ones."""
    if set(targets) != set(route.targets):
        raise ValueError("the candidate targets must be exactly the route's declared targets")
    try:
        decisions = await ask_hooks_decide(
            targets,
            agent_name=agent_name,
            agent_digest=agent_digest,
            run_id=run_id,
            command=command,
        )
    except Exception as error:  # no decision means no model is allowed
        raise NoAllowedModel(f"NeMo Guardrails gave no decision: {error}") from error
    eligible = eligible_from_decisions(targets, decisions)
    if not eligible:
        raise NoAllowedModel("NeMo Guardrails allows none of the candidate models")
    return await route.decide(request, eligible)
