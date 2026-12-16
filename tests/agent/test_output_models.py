"""Tests for the output-model typed message protocol (Stories 2-1, 5-5).

Covers REPLY_PROTOCOLS wording/order, Request.message_type, the plain-string
(un-enumerated) recipient schema, and the prompt-carried reply protocol.
"""

from unittest.mock import MagicMock

from akgentic.core import ActorAddress
from pydantic import ValidationError, create_model

from akgentic.agent.messages import AgentMessage
from akgentic.agent.output_models import (
    REPLY_PROTOCOLS,
    Request,
    StructuredOutput,
)


def _sender_named(name: str) -> ActorAddress:
    """A stand-in ActorAddress carrying a display name."""
    sender = MagicMock(spec=ActorAddress)
    sender.name = name
    return sender


# Phrasings that assign work rather than describe a message. Both directions are
# listed: telling every agent to delegate is the same defect as telling every agent
# to carry the task itself, with the sign flipped.
_DIVISION_OF_LABOUR_MARKERS: frozenset[str] = frozenset(
    {
        "delegate",
        "carry out the task",
        "do it yourself",
        "hand off",
        "assign",
        "yourself",
    }
)


class TestReplyProtocols:
    """Tests for REPLY_PROTOCOLS dict."""

    def test_all_five_types_present(self) -> None:
        """Should contain entries for all 5 message types."""
        expected = {"request", "response", "notification", "instruction", "acknowledgment"}
        assert set(REPLY_PROTOCOLS.keys()) == expected

    def test_order_matches_intent_sequence(self) -> None:
        """AC-5: entries ordered request, response, instruction, notification, acknowledgment."""
        assert list(REPLY_PROTOCOLS.keys()) == [
            "request",
            "response",
            "instruction",
            "notification",
            "acknowledgment",
        ]

    def test_no_entry_states_division_of_labour(self) -> None:
        """These lines carry message mechanics; who does the work is per-role policy.

        A protocol line is prepended to every inbound message, for every agent, in
        every team — the most salient position in the prompt. Policy stated there is
        stated to everyone at once, which no team actually wants. The `request` entry
        once read "Carry out the task, then respond to {sender}. You may also delegate
        to others", and that line is what made coordinators do their specialists' work;
        wording it the other way round made specialists fan out to each other instead.
        Division of labour belongs in the agents' own prompts, where it can differ.
        """
        for msg_type, protocol in REPLY_PROTOCOLS.items():
            lowered = protocol.lower()
            for marker in _DIVISION_OF_LABOUR_MARKERS:
                assert marker not in lowered, (
                    f"REPLY_PROTOCOLS[{msg_type!r}] states team policy ({marker!r}); "
                    "it may describe only what arrived and whether a reply is expected"
                )

    def test_reply_directed_entries_state_the_expected_reply(self) -> None:
        """AC-5: request and instruction each say what reply the sender expects.

        Was ``test_carry_out_then_form``, which pinned the phrasing "Carry out the
        task, then …". That phrasing was deliberately retired: it assigned the work
        to the receiver from the most salient position in the prompt, which is team
        policy rather than message mechanics, and it is what made coordinators do
        their specialists' work. The convention worth guarding is that both
        reply-directed intents name the sender and state whether a reply is owed —
        not the particular verb they use to say it.
        """
        assert "{sender}" in REPLY_PROTOCOLS["request"]
        assert "{sender}" in REPLY_PROTOCOLS["instruction"]
        # request always owes a reply; instruction owes one only on request.
        assert "reply is expected" in REPLY_PROTOCOLS["request"].lower()
        assert "acknowledge" in REPLY_PROTOCOLS["instruction"].lower()

    def test_sender_placeholder_in_reply_directed_values(self) -> None:
        """request and instruction reference the sender via {sender}; others do not."""
        assert "{sender}" in REPLY_PROTOCOLS["request"]
        assert "{sender}" in REPLY_PROTOCOLS["instruction"]
        for msg_type in ("response", "notification", "acknowledgment"):
            assert "{sender}" not in REPLY_PROTOCOLS[msg_type]

    def test_format_sender_placeholder(self) -> None:
        """Should format {sender} placeholder correctly."""
        formatted = REPLY_PROTOCOLS["request"].format(sender="@Alice")
        assert "@Alice" in formatted
        assert "{sender}" not in formatted

    def test_no_reply_types_indicate_no_action(self) -> None:
        """AC-5: notification/acknowledgment no longer say 'Return an empty list.'."""
        assert "No reply is expected" in REPLY_PROTOCOLS["notification"]
        assert "No further action needed" in REPLY_PROTOCOLS["acknowledgment"]
        for msg_type in ("notification", "acknowledgment"):
            assert "Return an empty list" not in REPLY_PROTOCOLS[msg_type]


class TestPromptCarriedReplyProtocol:
    """AC-3: the reply protocol is carried in the prompt, not the output schema."""

    def test_request_prompt_prefix(self) -> None:
        """A request from @Manager composes the exact AC-3 prompt prefix.

        The composition now lives on ``AgentMessage.rendering()`` — the
        table keeps its home here, and the message reads it. Driving the real
        renderer rather than re-composing the prefix locally is what stops this
        spec from being a tautology that agrees with itself.
        """
        sender = "@Manager"
        protocol = REPLY_PROTOCOLS["request"].format(sender=sender)

        message = AgentMessage(content="Estimate feature X", type="request")
        message.sender = _sender_named(sender)
        rendered = message.rendering()

        # The subject is the AC-3 framing and the {sender} substitution, not the
        # protocol's wording — asserting the composed literal here would just
        # duplicate TestReplyProtocolsTable's verbatim pin and break with it.
        assert rendered.startswith("You received a request from @Manager. ")
        assert rendered.endswith("\n\nEstimate feature X")
        assert protocol in rendered
        assert "{sender}" not in rendered
        assert "@Manager" in protocol


class TestRequestMessageType:
    """Tests for Request.message_type field."""

    def test_message_type_is_required(self) -> None:
        """Should raise ValidationError when message_type is missing."""
        try:
            Request(message="hello", recipient="@Bob")  # type: ignore[call-arg]
            assert False, "Should have raised ValidationError"
        except ValidationError:
            pass

    def test_accepts_all_five_types(self) -> None:
        """Should accept all 5 valid message types."""
        for msg_type in ("request", "response", "notification", "instruction", "acknowledgment"):
            req = Request(message="hello", recipient="@Bob", message_type=msg_type)  # type: ignore[arg-type]
            assert req.message_type == msg_type

    def test_rejects_invalid_type(self) -> None:
        """Should reject invalid message_type values."""
        try:
            Request(message="hello", recipient="@Bob", message_type="invalid")  # type: ignore[arg-type]
            assert False, "Should have raised ValidationError"
        except ValidationError:
            pass

    def test_request_serialization_includes_message_type(self) -> None:
        """Should include message_type in serialized output."""
        req = Request(message="do this", recipient="@Dev", message_type="instruction")
        data = req.model_dump()
        assert data["message_type"] == "instruction"

    def test_message_type_description_order(self) -> None:
        """AC-6: field description lists intents in REPLY_PROTOCOLS order."""
        description = Request.model_fields["message_type"].description
        assert description is not None
        positions = [
            description.index(f"'{intent}'")
            for intent in ("request", "response", "instruction", "notification", "acknowledgment")
        ]
        assert positions == sorted(positions)


class TestRecipientSchema:
    """AC-2: recipient is a plain string with no enum constraint."""

    def test_recipient_has_no_enum(self) -> None:
        """The generated JSON schema for recipient must be a plain string."""
        schema = Request.model_json_schema()
        recipient = schema["properties"]["recipient"]
        assert recipient["type"] == "string"
        assert "enum" not in recipient


class TestStructuredOutputModel:
    """Tests for StructuredOutput Pydantic model."""

    def test_default_empty_messages(self) -> None:
        """Should default to empty messages list."""
        output = StructuredOutput()
        assert output.messages == []

    def test_messages_with_typed_requests(self) -> None:
        """Should accept Request objects with message_type."""
        req = Request(message="do this", recipient="@Dev", message_type="instruction")
        output = StructuredOutput(messages=[req])
        assert len(output.messages) == 1
        assert output.messages[0].message_type == "instruction"

    def test_the_worded_retry_base_adds_nothing_to_the_schema_the_model_reads(self) -> None:
        """``WordedRetryOutput`` is behaviour only: the schema is the one a plain model has."""
        plain = create_model(
            "StructuredOutput",
            __doc__=StructuredOutput.__doc__,
            messages=(list[Request], StructuredOutput.model_fields["messages"]),
        )

        assert StructuredOutput.model_json_schema() == plain.model_json_schema()
