"""ToolCallAgent: a BaseAgent that delegates by tool call and ends its run with a summary.

Proof of concept. ``BaseAgent`` collects every outgoing message in one final
``StructuredOutput`` and ``_route_output()`` sends them all after the run has
ended. This agent moves the send into the run:

- ``send_message`` is an LLM tool. Each call delivers one ``AgentMessage`` at
  once, through the same addressing ``_route_output()`` uses
  (``resolve_recipient``). A recipient nobody answers to is sent back to the
  model as a ``ModelRetry`` from inside the tool, the per-call form of
  ``RecipientCheckCapability``.
- The run ends with a ``RunSummary`` instead: what this run did, and where the
  whole conversation stands. It reaches no team member. The agent publishes it
  on the event stream as a ``RunSummaryEvent``, for the frontend to display.

Reused unchanged from BaseAgent: ``act()`` (its usage-limit guard and its
absorbed cancel), the slash-command interception, the mailbox capability and
the team addressing. The framework's ``RecipientCheckCapability`` stays mounted
and stands down by itself: it reads ``StructuredOutput`` only.

One semantic change to know about: a message is delivered when the tool is
called, not when the run ends. A run cancelled after a ``send_message`` call has
still delivered that message.
"""

import logging
import random
from time import sleep

from pydantic import BaseModel, Field, field_validator
from pydantic_ai import ModelRetry, RunContext

from akgentic.agent.agent import BaseAgent
from akgentic.agent.messages import AgentMessage
from akgentic.agent.output_models import MessageType
from akgentic.agent.recipients import can_retry
from akgentic.agent.utils import resolve_recipient
from akgentic.core import ActorAddress
from akgentic.core.utils.serializer import SerializableBaseModel

logger = logging.getLogger(__name__)


RUN_SUMMARY_MAX_CHARS = 600
"""Upper bound of ``RunSummary.run_summary``: a few sentences about one run."""

THREAD_SUMMARY_MAX_CHARS = 1200
"""Upper bound of ``RunSummary.thread_summary``: a short paragraph about the whole thread."""


def _clip(text: str, limit: int) -> str:
    """Cut ``text`` to ``limit`` characters, marking the cut with an ellipsis."""
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


class RunSummary(BaseModel):
    """End your turn with exactly one call to this tool. It reaches NO team member.

    Every message must already have been sent with the send_message tool: this
    summary is only displayed to the user, as a recap of your work.
    """

    run_summary: str = Field(
        default="",
        description=(
            f"What you did in this run: what you received, what you decided, and whom you "
            f"sent what. At most {RUN_SUMMARY_MAX_CHARS} characters."
        ),
    )
    thread_summary: str = Field(
        default="",
        description=(
            f"Where the whole conversation stands now, across every run so far: the goal, "
            f"what is done, what is pending and on whom. At most "
            f"{THREAD_SUMMARY_MAX_CHARS} characters."
        ),
    )

    # The bounds are enforced by cutting, not by validation: a ValidationError on
    # the output tool would spend an output retry, and could fail a turn whose
    # messages were all delivered already, for a text that is only displayed.
    @field_validator("run_summary")
    @classmethod
    def _bound_run_summary(cls, value: str) -> str:
        return _clip(value, RUN_SUMMARY_MAX_CHARS)

    @field_validator("thread_summary")
    @classmethod
    def _bound_thread_summary(cls, value: str) -> str:
        return _clip(value, THREAD_SUMMARY_MAX_CHARS)


class RunSummaryEvent(SerializableBaseModel):
    """A run's summary, published on the event stream for the frontend.

    Rides the standard ``EventMessage`` envelope. The envelope names the run: its
    ``sender`` is the agent and its ``parent_id`` the message the run handled,
    which is exactly the frontend's run key.

    Attributes:
        run_summary: What the run did.
        thread_summary: Where the whole conversation stands after it.
    """

    run_summary: str
    thread_summary: str


def send_message(
    ctx: RunContext["ToolCallAgent"],
    recipient: str,
    message: str,
    message_type: MessageType,
) -> str:
    """Send one message to a team member now: the ONLY way to reach anyone, the human included.

    Call it once per message; several calls in one step are sent in parallel.

    Args:
        ctx: The run context; its deps is the sending agent.
        recipient: The exact '@Name' of a team member, copied from the team roster
            (e.g. '@Developer'). A value without '@' is read as a role and HIRES A NEW
            AGENT for it, if the team allows hiring it: use it only to add a member.
        message: The message content to send.
        message_type: 'request' = the recipient performs a task and replies to you;
            'response' = answers a previous request; 'instruction' = the recipient
            performs a task, acknowledging only if asked; 'notification' =
            information, no reply expected; 'acknowledgment' = confirms receipt of
            an instruction, no reply expected.

    Returns:
        Whom the message was delivered to.

    Raises:
        ModelRetry: When nobody answers to ``recipient`` and the run can still retry.
            Nothing was sent. With the retries spent, the same correction is returned
            instead: a ``ModelRetry`` then would end the run in
            ``UnexpectedModelBehavior``, losing its summary after earlier sends left.
    """
    try:
        return ctx.deps.deliver(recipient, message, message_type)
    except ModelRetry as retry:
        if can_retry(ctx):
            raise
        return retry.message


class ToolCallAgent(BaseAgent):
    """A BaseAgent whose model sends messages by tool call and ends with a RunSummary.

    - ``on_start``: everything ``BaseAgent`` builds, plus the ``send_message`` tool.
    - ``receiveMsg_AgentMessage``: one ``act()`` turn reasoning against
      ``RunSummary``, then the summary is published. Nothing is routed afterwards:
      every message left during the run.
    - ``deliver``: the tool's body, one immediate send.
    """

    def on_start(self) -> None:
        """Build the BaseAgent, then register ``send_message`` on its ReactAgent."""
        super().on_start()
        self._react_agent.tool(send_message)

    def deliver(self, recipient: str, message: str, message_type: MessageType) -> str:
        """Send one message now, on behalf of the ``send_message`` tool.

        The directory is asked first, so a recipient nobody answers to goes back to
        the model while the run can still correct it. A recipient that passes is
        resolved exactly as ``_route_output()`` resolves one.

        Raises:
            ModelRetry: When the directory does not reach ``recipient``.
        """
        directory = self.team_directory()
        if not directory.reaches(recipient):
            raise ModelRetry(directory.correction([recipient]))
        member = resolve_recipient(self, recipient)
        if member is None:
            return f"Not delivered: nobody answers to {recipient}."
        self.send(member, AgentMessage(content=message, type=message_type, recipient=member))
        return f"Delivered to {member.name}."

    def receiveMsg_AgentMessage(self, message: AgentMessage, sender: ActorAddress) -> None:  # noqa: N802
        """Run one turn against ``RunSummary`` and publish the summary.

        The slash-command interception is BaseAgent's. An interrupted turn comes
        back from ``act()`` as an empty ``RunSummary``, which publishes nothing.
        """
        logger.info(
            f"[{self.config.name}-{self.team_id}] Received '{message.type}' AgentMessage "
            f"from {sender} ({len(message.content)} chars)"
        )

        sleep(random.uniform(0.25, 0.5))  # Simulate processing delay, as BaseAgent does

        if message.content.startswith("/") and self._dispatch_command(message, sender):
            return

        summary = self.act(message, RunSummary)
        self._publish_summary(summary)

    def _publish_summary(self, summary: RunSummary) -> None:
        """Emit ``summary`` as a ``RunSummaryEvent``; an empty one is not emitted."""
        if not (summary.run_summary or summary.thread_summary):
            return
        self.notify_event(
            RunSummaryEvent(
                run_summary=summary.run_summary,
                thread_summary=summary.thread_summary,
            )
        )
