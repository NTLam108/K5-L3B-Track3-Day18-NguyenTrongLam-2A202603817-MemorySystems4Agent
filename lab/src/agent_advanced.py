from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    SYSTEM_PROMPT,
    CompactMemoryManager,
    UserProfileStore,
    compose_recall_answer,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: ba lớp memory.

    1. within-session memory: recent messages của thread (trong `CompactMemoryManager`)
    2. persistent `User.md`: `UserProfileStore`, đọc lại được sau khi tạo instance mới
    3. compact memory: lịch sử cũ của thread dài được nén thành summary
    """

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
        # thread_id -> các khoá nội bộ (user, thread) để hai user trùng tên thread không lẫn lịch sử.
        self._thread_keys: dict[str, list[str]] = {}

        # (Tuỳ chọn, bonus) live mode không được triển khai trong bài này.
        self.langchain_agent = None

    # --- interface --------------------------------------------------------

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả `{"response": str, "prompt_tokens": int, "mode": str, "profile_updates": dict}`."""

        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(key) for key in self._thread_keys.get(thread_id, []))

    def context_for(self, user_id: str) -> AgentContext:
        return AgentContext(user_id=user_id, memory_path=str(self.profile_store.path_for(user_id)))

    # --- offline path -----------------------------------------------------

    def _key(self, user_id: str, thread_id: str) -> str:
        key = f"{user_id}\x1f{thread_id}"
        keys = self._thread_keys.setdefault(thread_id, [])
        if key not in keys:
            keys.append(key)
        return key

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = self._key(user_id, thread_id)

        # 1-2. Trích fact ổn định (đủ độ tin cậy) và ghi vào User.md.
        updates = extract_profile_updates(message, self.config.confidence_threshold)
        changed = self.profile_store.upsert_facts(user_id, updates) if updates else {}

        # 3. Đưa message người dùng vào short-term/compact memory.
        self.compact_memory.append(key, "user", message)

        # 4. Đo context thực sự mang vào lượt này.
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        # 5. Sinh response từ hồ sơ bền vững.
        response = self._offline_response(user_id, thread_id, message)
        if not response:
            response = (
                "Đã cập nhật hồ sơ: " + ", ".join(PROFILE_FIELDS.get(k, k).lower() for k in changed) + "."
                if changed
                else "Đã ghi nhận."
            )

        # 6. Lưu câu trả lời và cộng counter.
        self.compact_memory.append(key, "assistant", response)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        )
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline", "profile_updates": changed}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """System + User.md + summary + recent messages (đã gồm message hiện tại đúng một lần)."""

        context = self.compact_memory.context(self._key(user_id, thread_id))
        return (
            estimate_tokens(SYSTEM_PROMPT)
            + estimate_tokens(self.profile_store.read_text(user_id))
            + estimate_tokens(str(context["summary"]))
            + sum(estimate_tokens(m["content"]) for m in context["messages"])  # type: ignore[union-attr]
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Trả lời câu hỏi recall bằng fact hiện hành trong User.md (chỉ giá trị mới nhất)."""

        return compose_recall_answer(message, self.profile_store.facts(user_id)) or ""

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — không triển khai trong bài nộp này."""

        raise NotImplementedError
