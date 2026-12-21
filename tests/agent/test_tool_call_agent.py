"""ToolCallAgent: messages leave by tool call during the run, which ends with a summary.

The end-to-end specs drive a real pydantic-ai run graph with a scripted model, because
what is under test — a send happening at tool-call time, a ``ModelRetry`` from the tool
reaching the model, and the run's output being the summary — belongs to that graph.
"""

import uuid
from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock

import pytest
from akgentic.core import ActorAddress
from akgentic.llm import ModelConfig, ReactAgent, ReactAgentConfig, RuntimeConfig
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    RetryPromptPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from akgentic.agent.agent import BaseAgent
from akgentic.agent.config import AgentConfig, AgentState
from akgentic.agent.messages import AgentMessage
from akgentic.agent.tool_call_agent import (
    RUN_SUMMARY_MAX_CHARS,
    THREAD_SUMMARY_MAX_CHARS,
    RunSummary,
    RunSummaryEvent,
    ToolCallAgent,
    send_message,
)


def _named(name: str) -> MagicMock:
    address = MagicMock(spec=ActorAddress)
    address.name = name
    return address


def _make_agent() -> ToolCallAgent:
    """A ToolCallAgent without the actor system, in a team of @Manager, @Expert, @Human.

    It cannot hire: the command registry is empty.
    """
    agent: ToolCallAgent = object.__new__(ToolCallAgent)
    agent.state = AgentState(backstory="You are a test agent.")  # type: ignore[attr-defined]

    registry = MagicMock()
    registry.has.return_value = False
    agent._command_registry = registry  # type: ignore[attr-defined]
    agent.discover_catalog = MagicMock(return_value=[])  # type: ignore[method-assign]
    agent.team_id = uuid.uuid4()

    agent._context_updater = MagicMock()  # type: ignore[attr-defined]
    agent._context_updater.compose_update.return_value = None  # type: ignore[attr-defined]

    config = MagicMock(spec=AgentConfig)
    config.name = "@Manager"
    agent.config = config  # type: ignore[attr-defined]

    team = [_named("@Manager"), _named("@Expert"), _named("@Human")]
    agent.get_team = MagicMock(return_value=team)  # type: ignore[method-assign]
    agent.get_team_member = MagicMock(  # type: ignore[method-assign]
        side_effect=lambda name: next((m for m in team if m.name == name), None)
    )
    agent.send = MagicMock()  # type: ignore[method-assign]
    agent.notify_event = MagicMock()  # type: ignore[method-assign]
    return agent


def _react_agent() -> ReactAgent:
    """A ReactAgent carrying the send_message tool, as ``ToolCallAgent.on_start`` mounts it."""
    config = ReactAgentConfig(
        model_cfg=ModelConfig(provider="google-gla", model="gemini-2.0-flash"),
        runtime_cfg=RuntimeConfig(retries=3),
    )
    react_agent = ReactAgent(config=config, deps_type=BaseAgent)
    react_agent.tool(send_message)
    return react_agent


def _send(recipient: str, call_id: str) -> ModelResponse:
    args = {"recipient": recipient, "message": "what is x?", "message_type": "request"}
    return ModelResponse(
        parts=[ToolCallPart(tool_name="send_message", args=args, tool_call_id=call_id)]
    )


def _finish(info: AgentInfo, run: str, thread: str) -> ModelResponse:
    args = {"run_summary": run, "thread_summary": thread}
    return ModelResponse(
        parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=args, tool_call_id="out-1")]
    )


def _tool_feedback(messages: list[ModelMessage]) -> list[str]:
    """Every send_message return and retry the model has read, in history order."""
    texts: list[str] = []
    for message in messages:
        for part in message.parts:
            if isinstance(part, RetryPromptPart) and part.tool_name == "send_message":
                texts.append(part.model_response())
            elif isinstance(part, ToolReturnPart) and part.tool_name == "send_message":
                texts.append(part.model_response_str())
    return texts


class _Script:
    """Scripted model: a wrong recipient, its correction, then the summary."""

    def __init__(self, agent: ToolCallAgent) -> None:
        self.agent = agent
        self.sends_seen_when_finishing: int | None = None
        self.feedback: list[str] = []
        self.tool_names: list[str] = []
        self.tool_parameters: dict[str, Any] = {}

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        self.tool_names = [tool.name for tool in info.function_tools]
        tool = next(t for t in info.function_tools if t.name == "send_message")
        self.tool_parameters = tool.parameters_json_schema
        self.feedback = _tool_feedback(messages)
        if not self.feedback:
            return _send("Expert", "call-1")
        if len(self.feedback) == 1:
            return _send("@Expert", "call-2")
        self.sends_seen_when_finishing = self.agent.send.call_count  # type: ignore[attr-defined]
        return _finish(info, "Asked @Expert what x is.", "Goal: find x. Waiting on @Expert.")


class _StubbornScript:
    """Scripted model: names an unreachable recipient until a send comes back as a result."""

    def __init__(self) -> None:
        self.retries = 0
        self.returned: list[str] = []

    def __call__(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        parts = messages[-1].parts
        # A retry is a RetryPromptPart, or a ToolReturnPart carrying ``retry``, by version.
        self.retries += sum(
            isinstance(part, RetryPromptPart)
            or (isinstance(part, ToolReturnPart) and part.retry is not None)
            for part in parts
        )
        self.returned = [
            part.model_response_str()
            for part in parts
            if isinstance(part, ToolReturnPart) and part.retry is None
        ]
        if self.returned or self.retries > 10:
            return _finish(info, "Could not reach Expert.", "Goal: find x. Nobody reached.")
        return _send("Expert", f"call-{self.retries}")


ScriptedModel = Callable[[list[ModelMessage], AgentInfo], ModelResponse]


def _run(agent: ToolCallAgent, script: ScriptedModel, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr("akgentic.agent.tool_call_agent.sleep", lambda _: None)
    react_agent = _react_agent()
    agent._react_agent = react_agent  # type: ignore[attr-defined]
    try:
        with react_agent.pydantic_agent.override(model=FunctionModel(script)):
            agent.receiveMsg_AgentMessage(AgentMessage(content="find x"), _named("@Human"))
    finally:
        react_agent.close()


class TestInARealRun:
    def test_a_message_leaves_when_the_tool_is_called_not_when_the_run_ends(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _make_agent()
        script = _Script(agent)

        _run(agent, script, monkeypatch)

        assert script.sends_seen_when_finishing == 1
        member, sent = agent.send.call_args[0]  # type: ignore[attr-defined]
        assert member.name == "@Expert"
        assert isinstance(sent, AgentMessage)
        assert sent.content == "what is x?"
        assert sent.type == "request"

    def test_an_unreachable_recipient_is_sent_back_by_the_tool_and_nothing_leaves(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _make_agent()
        script = _Script(agent)

        _run(agent, script, monkeypatch)

        assert "'Expert' has no '@'" in script.feedback[0]
        assert "Delivered to @Expert." in script.feedback[1]
        assert agent.send.call_count == 1  # type: ignore[attr-defined]

    def test_with_the_retries_spent_the_correction_is_returned_and_the_run_still_ends(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _make_agent()
        script = _StubbornScript()

        _run(agent, script, monkeypatch)

        assert script.retries == 3  # RuntimeConfig(retries=3): every retry was honoured
        (returned,) = script.returned
        assert returned.startswith("Nothing was sent.")
        assert "'Expert' has no '@'" in returned
        agent.send.assert_not_called()  # type: ignore[attr-defined]
        (event,) = agent.notify_event.call_args[0]  # type: ignore[attr-defined]
        assert event.run_summary == "Could not reach Expert."

    def test_the_run_ends_with_its_summary_published_as_an_event(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _make_agent()

        _run(agent, _Script(agent), monkeypatch)

        (event,) = agent.notify_event.call_args[0]  # type: ignore[attr-defined]
        assert event == RunSummaryEvent(
            run_summary="Asked @Expert what x is.",
            thread_summary="Goal: find x. Waiting on @Expert.",
        )

    def test_the_tool_offers_the_model_recipient_message_and_type_only(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _make_agent()
        script = _Script(agent)

        _run(agent, script, monkeypatch)

        assert "send_message" in script.tool_names
        assert set(script.tool_parameters["properties"]) == {
            "recipient",
            "message",
            "message_type",
        }


class TestTheSummary:
    def test_each_field_is_cut_to_its_bound_with_an_ellipsis(self) -> None:
        summary = RunSummary(
            run_summary="r" * (RUN_SUMMARY_MAX_CHARS + 50),
            thread_summary="t" * (THREAD_SUMMARY_MAX_CHARS + 50),
        )

        assert len(summary.run_summary) == RUN_SUMMARY_MAX_CHARS
        assert summary.run_summary.endswith("…")
        assert len(summary.thread_summary) == THREAD_SUMMARY_MAX_CHARS
        assert summary.thread_summary.endswith("…")

    def test_a_summary_within_bounds_is_kept_whole(self) -> None:
        summary = RunSummary(run_summary="done", thread_summary="all done")

        assert (summary.run_summary, summary.thread_summary) == ("done", "all done")

    def test_an_empty_summary_an_interrupted_run_returns_publishes_nothing(self) -> None:
        agent = _make_agent()

        agent._publish_summary(RunSummary())

        agent.notify_event.assert_not_called()  # type: ignore[attr-defined]

    def test_the_bounds_are_stated_to_the_model(self) -> None:
        schema = RunSummary.model_json_schema()["properties"]

        assert f"At most {RUN_SUMMARY_MAX_CHARS} characters" in schema["run_summary"]["description"]
        assert (
            f"At most {THREAD_SUMMARY_MAX_CHARS} characters"
            in schema["thread_summary"]["description"]
        )


class TestDeliver:
    def test_a_member_receives_the_message_and_the_model_is_told_whom(self) -> None:
        agent = _make_agent()

        result = agent.deliver("@Human", "x is 4", "response")

        assert result == "Delivered to @Human."
        member, sent = agent.send.call_args[0]  # type: ignore[attr-defined]
        assert member.name == "@Human"
        assert sent.type == "response"

    def test_a_listed_member_that_no_longer_resolves_is_reported_and_nothing_leaves(
        self,
    ) -> None:
        agent = _make_agent()
        agent.get_team_member = MagicMock(return_value=None)  # type: ignore[method-assign]

        result = agent.deliver("@Expert", "x is 4", "response")

        assert result == "Not delivered: nobody answers to @Expert."
        agent.send.assert_not_called()  # type: ignore[attr-defined]


class TestOnStart:
    def test_on_start_mounts_send_message_on_the_react_agent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent: ToolCallAgent = object.__new__(ToolCallAgent)
        react_agent = MagicMock()

        def base_on_start(self: BaseAgent) -> None:
            self._react_agent = react_agent

        monkeypatch.setattr(BaseAgent, "on_start", base_on_start)

        agent.on_start()

        react_agent.tool.assert_called_once_with(send_message)
