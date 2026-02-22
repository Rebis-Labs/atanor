"""Tests for the conversation memory module."""

import pytest


def test_buffer_add_and_retrieve():
    """Adding turns should make them retrievable as dict list."""
    from src.memory.conversation import ConversationBuffer

    buf = ConversationBuffer(max_turns=5)
    buf.add_user_turn("Prima domanda")
    buf.add_assistant_turn("Prima risposta")

    turns = buf.to_dict_list()
    assert len(turns) == 2
    assert turns[0] == {"role": "user", "content": "Prima domanda"}
    assert turns[1] == {"role": "assistant", "content": "Prima risposta"}


def test_buffer_max_turns_respected():
    """Buffer should not exceed max_turns * 2 messages."""
    from src.memory.conversation import ConversationBuffer

    buf = ConversationBuffer(max_turns=2)
    for i in range(5):
        buf.add_user_turn(f"Q{i}")
        buf.add_assistant_turn(f"A{i}")

    # Should keep only the last 2 * 2 = 4 messages
    assert len(buf.to_dict_list()) <= 4


def test_buffer_clear():
    """clear() should empty the buffer."""
    from src.memory.conversation import ConversationBuffer

    buf = ConversationBuffer()
    buf.add_user_turn("Hello")
    buf.add_assistant_turn("Hi")
    buf.clear()
    assert buf.to_dict_list() == []
    assert buf.turn_count == 0


def test_session_registry():
    """get_or_create_session should return the same object for same session_id."""
    from src.memory.conversation import get_or_create_session

    session_id = "test-session-123"
    buf1 = get_or_create_session(session_id)
    buf2 = get_or_create_session(session_id)
    assert buf1 is buf2


def test_new_session_has_empty_buffer():
    """A new session should start with no messages."""
    from src.memory.conversation import ConversationBuffer

    buf = ConversationBuffer()
    assert buf.to_dict_list() == []
    assert buf.turn_count == 0


def test_conversation_turn_role_types():
    """Turns must have role 'user' or 'assistant'."""
    from src.memory.conversation import ConversationBuffer

    buf = ConversationBuffer()
    buf.add_user_turn("user message")
    buf.add_assistant_turn("assistant message")

    turns = buf.all_turns
    assert turns[0].role == "user"
    assert turns[1].role == "assistant"
