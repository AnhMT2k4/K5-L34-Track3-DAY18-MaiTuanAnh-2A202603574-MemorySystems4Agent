from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-session memory only, no persistent User.md, no compaction."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting."""
        if self.langchain_agent is not None and not self.force_offline:
            # Live mode path (optional bonus)
            pass
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        """Return cumulative agent token count for one thread."""
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        """Return cumulative prompt context tokens processed for one thread."""
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic offline baseline using only current thread history."""
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        reply_text = self._generate_in_session_reply(session.messages[:-1], message)

        session.messages.append({"role": "assistant", "content": reply_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(reply_text)
        session.prompt_tokens_processed += prompt_tokens

        return {
            "response": reply_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _generate_in_session_reply(self, history: list[dict[str, str]], message: str) -> str:
        low = message.casefold()
        is_question = "?" in message or any(
            kw in low for kw in ("tên gì", "ở đâu", "nghề gì", "style", "đồ uống", "món ăn", "nuôi", "nhắc lại")
        )
        if not is_question:
            return "Đã ghi nhận trong phiên hiện tại."

        facts: dict[str, str] = {}
        for msg in history:
            if msg.get("role") == "user":
                facts.update(extract_profile_updates(msg.get("content", "")))

        if not facts:
            return "Mình chưa có thông tin đó trong phiên hội thoại hiện tại."

        parts: list[str] = []
        if "tên" in low and "name" in facts:
            parts.append(f"Tên bạn là {facts['name']}")
        if ("ở đâu" in low or "nơi ở" in low) and "location" in facts:
            parts.append(f"nơi ở là {facts['location']}")
        if "nghề" in low and "profession" in facts:
            parts.append(f"nghề nghiệp là {facts['profession']}")
        if "style" in low and "response_style" in facts:
            parts.append(f"style trả lời là {facts['response_style']}")
        if "đồ uống" in low and "favorite_drink" in facts:
            parts.append(f"đồ uống yêu thích là {facts['favorite_drink']}")
        if "món ăn" in low and "favorite_food" in facts:
            parts.append(f"món ăn yêu thích là {facts['favorite_food']}")
        if "nuôi" in low and "pet" in facts:
            parts.append(f"thú cưng là {facts['pet']}")

        if not parts:
            return "Mình chưa có thông tin đó trong phiên hội thoại hiện tại."
        return "Trong phiên này mình nhớ: " + ", ".join(parts) + "."

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError("Live mode is optional bonus; offline mode is active.")
