from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    SYSTEM_PROMPT,
    compose_recall_answer,
    estimate_tokens,
    extract_profile_updates,
    merge_profile_facts,
)
from model_provider import build_chat_model

BASELINE_ACK = "Đã ghi nhận trong phiên này."


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: chỉ có within-session memory.

    - Lịch sử được giữ theo `thread_id`; thread mới bắt đầu trống dù cùng `user_id`.
    - Không có `User.md`, không compact: mỗi lượt xử lý lại toàn bộ lịch sử của thread.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        # Fact rút ra từ chính thread đang dùng (RAM, mất khi sang thread mới).
        self._thread_facts: dict[str, dict[str, str]] = {}

        # (Tuỳ chọn, bonus) live mode không được triển khai trong bài này.
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả `{"response": str, "prompt_tokens": int, "mode": str}`.

        `user_id` cố ý không được dùng để nối lịch sử giữa các thread.
        """

        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Prompt của lượt này = system + toàn bộ lịch sử thread (gồm message hiện tại đúng một lần).
        prompt_tokens = estimate_tokens(SYSTEM_PROMPT) + sum(
            estimate_tokens(m["content"]) for m in session.messages
        )

        facts = merge_profile_facts(self._thread_facts.get(thread_id, {}), extract_profile_updates(message))
        self._thread_facts[thread_id] = facts
        response = compose_recall_answer(message, facts) or BASELINE_ACK

        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — không triển khai trong bài nộp này."""

        raise NotImplementedError
