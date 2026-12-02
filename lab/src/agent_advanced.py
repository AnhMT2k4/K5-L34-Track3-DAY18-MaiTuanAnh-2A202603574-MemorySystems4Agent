from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: within-session recent memory + persistent User.md + compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and optional live mode."""
        if self.langchain_agent is not None and not self.force_offline:
            pass
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic advanced path using User.md + compact memory."""
        updates = extract_profile_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        self.compact_memory.append(thread_id, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        reply_text = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, "assistant", reply_text)

        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(reply_text)
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        )

        return {
            "response": reply_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate context carried into one turn: User.md + summary + recent messages."""
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        summary = str(ctx.get("summary", ""))
        messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]
        recent_tokens = sum(estimate_tokens(m.get("content", "")) for m in messages)
        return estimate_tokens(profile_text) + estimate_tokens(summary) + recent_tokens

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Return a deterministic answer using persisted User.md facts."""
        facts = self.profile_store.read_facts(user_id)
        norm_msg = normalize_text(message).casefold()

        is_question = "?" in message or any(
            kw in norm_msg
            for kw in (
                "tên gì",
                "ở đâu",
                "nơi ở",
                "nghề",
                "style",
                "kiểu trả lời",
                "đồ uống",
                "món ăn",
                "nuôi",
                "tóm tắt",
                "là ai",
                "quan tâm",
                "nhắc lại",
                "có sống ở",
            )
        )
        if not is_question:
            return "Đã ghi nhận thông tin."

        parts: list[str] = []
        wants_summary = "tóm tắt" in norm_msg or "là ai" in norm_msg

        if ("tên" in norm_msg or wants_summary) and "name" in facts:
            parts.append(f"Tên: {facts['name']}")
        if (
            any(k in norm_msg for k in ("ở đâu", "nơi ở", "đang ở", "còn ở", "sống ở", "nơi mình", "đang sống"))
            and "location" in facts
        ):
            parts.append(f"Nơi ở hiện tại: {facts['location']}")
        if (
            any(k in norm_msg for k in ("nghề", "làm gì", "công việc")) or wants_summary
        ) and "profession" in facts:
            parts.append(f"Nghề nghiệp hiện tại: {facts['profession']}")
        if (
            any(k in norm_msg for k in ("style", "kiểu trả lời", "trả lời"))
            and "response_style" in facts
        ):
            parts.append(f"Style trả lời: {facts['response_style']}")
        if (
            any(k in norm_msg for k in ("quan tâm", "kỹ thuật")) or wants_summary
        ) and "interests" in facts:
            parts.append(f"Mối quan tâm kỹ thuật: {facts['interests']}")
        if "đồ uống" in norm_msg and "favorite_drink" in facts:
            parts.append(f"Đồ uống yêu thích: {facts['favorite_drink']}")
        if "món ăn" in norm_msg and "favorite_food" in facts:
            parts.append(f"Món ăn yêu thích: {facts['favorite_food']}")
        if any(k in norm_msg for k in ("nuôi", "thú cưng", "con gì")) and "pet" in facts:
            parts.append(f"Thú cưng: {facts['pet']}")

        if not parts:
            if facts:
                return "Thông tin hiện có: " + "; ".join(f"{k}: {v}" for k, v in facts.items()) + "."
            return "Mình chưa có thông tin đó trong hồ sơ."

        return "; ".join(parts) + "."

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError("Live mode is optional bonus; offline mode is active.")
