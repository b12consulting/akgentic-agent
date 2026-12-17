"""A member's backstory ends with its own description.

``BaseAgent.on_start`` builds ``AgentState.backstory`` from the rendered prompt.
A member whose ``config.description`` is non-empty after stripping gets that
description appended as ``"\\n\\nYour assignment in this team: <description>"``,
so it reads its brief on every run. An undescribed member, or one whose
description is whitespace only, keeps the rendered prompt byte for byte. A
restored member keeps the backstory it was saved with.

Every test drives the real ``on_start`` through an actor system and reads the
backstory from the ``StateChangedMessage`` the agent publishes, so no private
attribute is reached. Every comparison is on the whole string.
"""

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import pytest
from akgentic.core import ActorAddress, ActorSystem, BaseConfig, EventSubscriber, Orchestrator
from akgentic.core.messages import Message, StateChangedMessage
from akgentic.llm import ModelConfig, PromptTemplate

from akgentic.agent.agent import BaseAgent
from akgentic.agent.config import AgentConfig, AgentState

_ROLE = "Engineer"

# render() differs from template, so appending to the raw template is caught.
_PROMPT = PromptTemplate(
    template="You are {title}, who {duty}.",
    params={"title": "the braking engineer", "duty": "sizes the brakes"},
)
_RENDERED = "You are the braking engineer, who sizes the brakes."


class _BackstoryCapture(EventSubscriber):
    """Collects, in order, the backstory of every state the member publishes."""

    def __init__(self) -> None:
        self.backstories: list[str] = []

    def on_message(self, message: Message) -> None:
        if not isinstance(message, StateChangedMessage):
            return
        if message.sender is None or message.sender.role != _ROLE:
            return
        if isinstance(message.state, AgentState):
            self.backstories.append(message.state.backstory)


@dataclass
class _Team:
    system: ActorSystem
    orchestrator: Orchestrator
    capture: _BackstoryCapture = field(default_factory=_BackstoryCapture)

    def start_member(self, description: str) -> ActorAddress:
        """Start one member through the real ``on_start``; wait for its first state."""
        config = AgentConfig(
            name="@Engineer",
            role=_ROLE,
            description=description,
            prompt=_PROMPT,
            model_cfg=ModelConfig(provider="openai", model="gpt-5-mini"),
        )
        address = self.orchestrator.createActor(BaseAgent, config=config)
        _wait_for(lambda: bool(self.capture.backstories), "the member's first state")
        return address


def _wait_for(predicate: Callable[[], bool], what: str, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


@pytest.fixture
def team() -> Iterator[_Team]:
    system = ActorSystem()
    try:
        orch_addr = system.createActor(
            Orchestrator, config=BaseConfig(name="@Orchestrator", role="Orchestrator")
        )
        orchestrator = system.proxy_ask(orch_addr, Orchestrator)
        built = _Team(system=system, orchestrator=orchestrator)
        orchestrator.subscribe(built.capture)
        yield built
    finally:
        try:
            system.shutdown(timeout=5)
        except Exception:
            pass


def test_rendered_prompt_differs_from_template() -> None:
    """Precondition of the rendered-not-raw case: the two strings differ."""
    assert _PROMPT.render() == _RENDERED
    assert _PROMPT.template != _RENDERED


def test_described_member_backstory_ends_with_its_description(team: _Team) -> None:
    team.start_member("Braking system x Urban commute")

    assert team.capture.backstories[0] == (
        "You are the braking engineer, who sizes the brakes."
        "\n\nYour assignment in this team: Braking system x Urban commute"
    )


@pytest.mark.parametrize("description", ["", "   \n"], ids=["empty", "whitespace-only"])
def test_undescribed_member_backstory_is_the_rendered_prompt(team: _Team, description: str) -> None:
    team.start_member(description)

    assert team.capture.backstories[0] == _RENDERED


def test_trailing_newline_of_the_description_is_stripped(team: _Team) -> None:
    """A YAML ``>`` block yields a trailing newline; it does not reach the backstory."""
    team.start_member("Braking system x Urban commute\n")

    assert team.capture.backstories[0] == (
        "You are the braking engineer, who sizes the brakes."
        "\n\nYour assignment in this team: Braking system x Urban commute"
    )


def test_restore_keeps_the_saved_backstory(team: _Team) -> None:
    address = team.start_member("Braking system x Urban commute")
    saved = AgentState(backstory="A backstory saved before the description existed.")
    # The started member carries the description line, so a restore that kept it
    # (or rebuilt it from config) could not produce the saved text below.
    assert team.capture.backstories[0] == (
        "You are the braking engineer, who sizes the brakes."
        "\n\nYour assignment in this team: Braking system x Urban commute"
    )

    team.system.proxy_ask(address, BaseAgent).init_state(saved)

    _wait_for(
        lambda: team.capture.backstories[-1] == saved.backstory,
        "the restored state",
    )
    assert team.capture.backstories[-1] == "A backstory saved before the description existed."
