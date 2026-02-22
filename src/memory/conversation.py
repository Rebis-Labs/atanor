"""In-memory conversation buffer for multi-turn sessions."""

import uuid
from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, ConfigDict

import config
from src.generation.generator import Citation
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class ConversationTurn(BaseModel):
    """A single turn in a conversation session."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    role: str  # 'user' | 'assistant'
    content: str
    timestamp: str = ""
    citations: list[Citation] = []
    refused: bool = False


# ---------------------------------------------------------------------------
# Buffer
# ---------------------------------------------------------------------------


class ConversationBuffer:
    """
    Ephemeral (in-memory) conversation buffer for a single session.

    Stores the last CONVERSATION_BUFFER_SIZE turns. When the buffer is full,
    the oldest turn is dropped to maintain the window size.
    """

    def __init__(
        self,
        session_id: Optional[str] = None,
        max_turns: int = config.CONVERSATION_BUFFER_SIZE,
    ) -> None:
        self.session_id = session_id or str(uuid.uuid4())
        self.max_turns = max_turns
        self._turns: list[ConversationTurn] = []

    def add_user_turn(self, content: str) -> None:
        """Append a user message."""
        self._turns.append(
            ConversationTurn(
                role="user",
                content=content,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
        )
        self._trim()

    def add_assistant_turn(
        self,
        content: str,
        citations: Optional[list[Citation]] = None,
        refused: bool = False,
    ) -> None:
        """Append an assistant message."""
        self._turns.append(
            ConversationTurn(
                role="assistant",
                content=content,
                timestamp=datetime.now(timezone.utc).isoformat(),
                citations=citations or [],
                refused=refused,
            )
        )
        self._trim()

    def _trim(self) -> None:
        """Keep at most max_turns * 2 messages (each turn = user + assistant pair)."""
        max_messages = self.max_turns * 2
        if len(self._turns) > max_messages:
            self._turns = self._turns[-max_messages:]

    def to_dict_list(self) -> list[dict]:
        """
        Export turns as a list of {role, content} dicts for LangChain message building.
        """
        return [{"role": t.role, "content": t.content} for t in self._turns]

    def clear(self) -> None:
        """Reset the buffer."""
        self._turns = []
        logger.info("conversation_cleared", session_id=self.session_id)

    @property
    def turn_count(self) -> int:
        """Number of complete user+assistant turn pairs stored."""
        return len(self._turns) // 2

    @property
    def all_turns(self) -> list[ConversationTurn]:
        return list(self._turns)


# ---------------------------------------------------------------------------
# Session registry (per-process, keyed by session_id)
# ---------------------------------------------------------------------------

_sessions: dict[str, ConversationBuffer] = {}


def get_or_create_session(session_id: Optional[str] = None) -> ConversationBuffer:
    """Return an existing ConversationBuffer or create a new one."""
    if session_id and session_id in _sessions:
        return _sessions[session_id]
    buf = ConversationBuffer(session_id=session_id)
    _sessions[buf.session_id] = buf
    logger.info("session_created", session_id=buf.session_id)
    return buf


def clear_session(session_id: str) -> None:
    """Remove a session from the registry."""
    if session_id in _sessions:
        _sessions.pop(session_id)
        logger.info("session_removed", session_id=session_id)
