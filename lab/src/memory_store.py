from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# System prompt chung của hai agent; được tính vào "Prompt tokens processed" ở mọi lượt.
SYSTEM_PROMPT = "Bạn là trợ lý tiếng Việt. Trả lời ngắn gọn, chỉ dùng thông tin người dùng đã cung cấp."

# Độ tin cậy gán cho fact trích được (bonus B1: confidence threshold).
HIGH_CONFIDENCE = 0.9
LOW_CONFIDENCE = 0.5
DEFAULT_MIN_CONFIDENCE = 0.7

# Field dạng "danh sách" được gộp thay vì ghi đè.
LIST_FIELDS = {"interests", "response_style"}
LIST_SEPARATOR = "; "
MAX_LIST_ITEMS = 8


# ---------------------------------------------------------------------------
# Estimator dùng chung
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Ước lượng token xác định: ~4 ký tự / token, 0 cho chuỗi rỗng.

    Dùng chung cho cả hai agent và benchmark để hai bên cùng một cách đếm.
    """

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


# ---------------------------------------------------------------------------
# Persistent profile: một User.md cho mỗi user
# ---------------------------------------------------------------------------

_SAFE_ID = re.compile(r"[^A-Za-z0-9_-]+")
_FACT_LINE = re.compile(r"^- ([a-z_]+): (.*)$", re.M)
_PROFILE_HEADER = "# User Profile\n\n## Facts\n"


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`: `<root_dir>/<safe-user-id>/User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        raw = unicodedata.normalize("NFC", user_id.strip())
        slug = _SAFE_ID.sub("_", raw).strip("_")[:64]
        if slug != raw or not slug:
            # ID có ký tự lạ: thêm hash để hai ID khác nhau (vd `a.b` và `a/b`) không dùng chung
            # file. Dấu `.` không bao giờ có trong slug an toàn nên không trùng với ID hợp lệ khác.
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
            slug = f"{slug or 'user'}.{digest}"
        root = Path(self.root_dir).resolve()
        path = (root / slug / "User.md").resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"unsafe user id: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_bytes().decode("utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Ghi bytes để giữ nguyên xuống dòng (không đổi \n -> \r\n trên Windows).
        path.write_bytes(content.encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # --- helper có cấu trúc ------------------------------------------------

    def facts(self, user_id: str) -> dict[str, str]:
        """Đọc các dòng `- key: value` trong User.md thành dict."""

        return {key: value.strip() for key, value in _FACT_LINE.findall(self.read_text(user_id))}

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> dict[str, str]:
        """Gộp `updates` vào hồ sơ; correction thay đúng dòng cũ bằng `edit_text`.

        Trả về các field thực sự thay đổi.
        """

        current = self.facts(user_id)
        merged = merge_profile_facts(current, updates)
        changed = {k: v for k, v in merged.items() if current.get(k) != v}
        if not changed:
            return {}
        content = self.read_text(user_id)
        if not content:
            self.write_text(user_id, _PROFILE_HEADER)
        for key, value in changed.items():
            new_line = f"- {key}: {value}"
            if key in current and self.edit_text(user_id, f"- {key}: {current[key]}", new_line):
                continue
            text = self.read_text(user_id)
            if "## Facts" not in text:
                text = text.rstrip("\n") + ("\n\n" if text.strip() else "") + "## Facts\n"
            if not text.endswith("\n"):
                text += "\n"
            self.write_text(user_id, text + new_line + "\n")
        return changed


# ---------------------------------------------------------------------------
# Trích fact từ câu người dùng
# ---------------------------------------------------------------------------

_HYPOTHETICAL = re.compile(r"^(?:nếu|giả sử|lỡ như|giả như)\b")
_HEDGE = re.compile(
    r"\b(?:hình như|có lẽ|chắc là|có thể sẽ|không chắc|đang cân nhắc|dự định|tính chuyển|sắp chuyển|maybe)\b"
)
_RECALL_IMPERATIVE = re.compile(
    r"^(?:bạn\s+)?(?:hãy\s+)?(?:thử\s+)?(?:nhắc lại|nhớ lại|tóm tắt|kể lại|cho mình biết)\b(?!\s+lần cuối)"
    r"|(?:nhắc lại|nhớ lại|tóm tắt|kể lại) giúp"
)
_QUESTION_END = re.compile(r"(?:\bgì|\bđâu|\bnào|\bkhông|\bchưa|\bsao|\bbao nhiêu|\bmấy)$")
_CLAUSE_SPLIT = re.compile(r"[,;:]|\s(?:chứ|nhưng|dù|mặc dù)\s")
_NEGATION = re.compile(r"\b(?:không|chẳng|chưa|đừng|chả)\b")
_PAST = re.compile(r"\b(?:lúc đầu|trước đó|trước đây|ngày trước|hồi trước|từng)\b")

_LOCATION_NOISE = re.compile(r"họp|công tác|du lịch|đi chơi|ghé|thăm|đùa|\bquê\b|sinh ra|nghỉ lễ|chuyến")
_LOCATION_POSITIVE = re.compile(r"(?:\bở|\btại|\bsang|\bvề|\bđến|\bra|nơi ở(?: hiện tại| mới)?(?: là)?)\s*$")
_LOCATION_FALLBACK = re.compile(
    r"(?:sống ở|sống tại|đang sống ở|chuyển (?:về|đến|ra) sống(?: ở)?)\s+"
    r"((?:[A-ZÀ-Ỹ][^\s,.;!?]*\s?){1,3})"
)

_ROLE_NOUNS = (
    "engineer|developer|dev|manager|scientist|analyst|designer|architect|researcher|"
    "consultant|intern|tester|founder|lead|administrator|specialist"
)
_ROLE_STOPWORDS = "sang|cho|hay|va|anh|em|ra|xin|tin|an|the|ban|minh|toi|la|lam|con"
_ROLE_EN = re.compile(
    rf"\b((?:(?!(?:{_ROLE_STOPWORDS})\b)[A-Za-z][A-Za-z0-9+#./-]*\s+){{0,2}}(?:{_ROLE_NOUNS}))\b",
    re.I,
)
_ROLE_VI = re.compile(
    r"\b(kỹ sư(?:\s+[^\s,.;!?]+){0,2}|lập trình viên|giáo viên|giảng viên|bác sĩ|y tá|sinh viên|"
    r"kế toán|luật sư|nhà thiết kế|nhà nghiên cứu|kiến trúc sư|nhân viên(?:\s+[^\s,.;!?]+){0,2})"
)
# Nghề phải đứng ngay sau động từ/nhãn nghề: "làm X", "là X", "nghề X", "chuyển sang X".
_ROLE_POSITIVE = re.compile(r"(?:\blàm|\blà|\bnghề|\bnghiệp|\bsang|\bthành|vị trí|\brole|\bjob)$")
_ROLE_DEICTIC = re.compile(r"(?:đây|đó|này|kia) là$")
_ROLE_NOISE = re.compile(r"đùa|giả sử|mơ ước|ước gì|ví dụ")

_NAME = re.compile(
    r"(?:^|[,:;]\s*|\b(?:mình|tôi|em|tớ)\s+)tên\s+(?:(?:của\s+)?(?:mình|tôi|em|tớ)\s+)?(?:là\s+)?(.+)",
    re.I,
)
_DRINK = re.compile(
    r"(?:đồ uống|thức uống)\s+(?:yêu thích|ưa thích|ruột)(?:\s+của\s+(?:mình|tôi|em))?\s*(?:là|:)\s*(.+)"
    r"|(?:thích|hay|vẫn|thường|chỉ)\s+uống\s+(.+)",
    re.I,
)
_FOOD = re.compile(
    r"món(?:\s+ăn)?\s+(?:yêu thích|ưa thích|ruột|khoái)(?:\s+của\s+(?:mình|tôi|em))?\s*(?:là|:)\s*(.+)"
    r"|thích\s+ăn\s+(.+)",
    re.I,
)
_PET = re.compile(r"\bnuôi\s+(?:một\s+)?(?:bé\s+|con\s+|chú\s+|em\s+)?(.+)", re.I)
_INTEREST = re.compile(r"(?<!yêu )(?<!ưa )(?<!giải )\bthích\s+(.+)|quan tâm(?:\s+nhiều)?(?:\s+(?:đến|tới))?\s+(.+)|đam mê\s+(.+)")
_TECH_HINT = re.compile(r"[A-Z]|\b(?:agent|memory|benchmark|machine learning|deep learning|data|cloud|devops|backend|frontend)\b")
_VALUE_STOP = re.compile(r"[,.;!?:]|\s(?:và|nhưng|như|vì|để|mỗi|chứ|khi|nếu)\s")

_STYLE_TRIGGER = re.compile(r"trả lời|giải thích|style|trình bày|phong cách")
_STYLE_GROUPS = {"length": 0, "format": 1, "examples": 2, "tradeoff": 3, "structure": 4}


def _cut_value(text: str) -> str:
    match = _VALUE_STOP.search(text)
    value = text[: match.start()] if match else text
    return value.strip(" \"'“”")


def is_question(sentence: str) -> bool:
    """Câu hỏi/yêu cầu nhắc lại không phải là fact và không được ghi vào hồ sơ."""

    low = normalize_text(sentence).casefold()
    if not low:
        return False
    if low.endswith("?") or "là gì" in low or _RECALL_IMPERATIVE.search(low):
        return True
    return bool(_QUESTION_END.search(low.rstrip(".!… ")))


def _clauses(sentence: str) -> list[str]:
    return [c.strip() for c in _CLAUSE_SPLIT.split(sentence) if c and c.strip()]


def _extract_name(sentence: str) -> str | None:
    match = _NAME.search(sentence)
    if not match:
        return None
    tokens: list[str] = []
    for token in match.group(1).split():
        clean = token.strip(",.;:!?\"'“”()")
        if not clean or not clean[0].isupper():
            break
        tokens.append(clean)
        if clean != token or len(tokens) >= 4:
            break
    return " ".join(tokens) or None


def _extract_location(sentence: str) -> str | None:
    if _HYPOTHETICAL.search(sentence.casefold()):
        return None
    best = None
    for clause in _clauses(normalize_text(sentence)):
        low = clause.casefold()
        if _LOCATION_NOISE.search(low) or _PAST.search(low):
            continue
        candidates = find_known_locations(clause)
        if not candidates:
            candidates = [(m.group(1).strip(), m.start(1)) for m in _LOCATION_FALLBACK.finditer(clause)]
        for name, pos in candidates:
            prefix = clause[:pos].casefold().rstrip()
            words = prefix.split()
            if _NEGATION.search(" ".join(words[-4:])):
                continue
            if words and words[-1] == "từ":
                continue  # "từ Huế sang Đà Nẵng": Huế là nơi cũ
            if not _LOCATION_POSITIVE.search(prefix):
                continue
            best = name
    return best


def _extract_profession(sentence: str) -> str | None:
    if _HYPOTHETICAL.search(sentence.casefold()):
        return None
    best = None
    for clause in _clauses(normalize_text(sentence)):
        low = clause.casefold()
        if _ROLE_NOISE.search(low):
            continue
        matches = [(m.group(1), m.start(1)) for m in _ROLE_EN.finditer(clause)]
        matches += [(m.group(1), m.start(1)) for m in _ROLE_VI.finditer(clause)]
        for role, pos in sorted(matches, key=lambda item: item[1]):
            prefix = low[:pos]
            if _NEGATION.search(" ".join(prefix.split()[-4:])):
                continue
            tail = prefix.rstrip()
            if not _ROLE_POSITIVE.search(tail) or _ROLE_DEICTIC.search(tail):
                continue
            role = re.split(r"\s(?:ở|tại|cho|và|với)\s", role.strip())[0]
            best = role.strip()
    return best


def _style_features(sentence_low: str) -> list[str]:
    if not _STYLE_TRIGGER.search(sentence_low):
        return []
    features: list[str] = []
    if re.search(r"ngắn|\bgọn|súc tích", sentence_low) or re.search(
        r"(?:không|đừng)\s+(?:\S+\s+){0,3}(?:lan man|dài dòng)", sentence_low
    ):
        features.append("ngắn gọn")
    elif re.search(r"chi tiết|đầy đủ", sentence_low):
        features.append("chi tiết")
    bullets = re.search(r"(\d+)\s*bullet", sentence_low)
    if bullets:
        features.append(f"{bullets.group(1)} bullet")
    elif "bullet" in sentence_low or "gạch đầu dòng" in sentence_low:
        features.append("bullet")
    if "ví dụ" in sentence_low:
        features.append("có ví dụ thực tế")
    if "trade-off" in sentence_low or "đánh đổi" in sentence_low:
        features.append("so sánh trade-off")
    if "có cấu trúc" in sentence_low:
        features.append("có cấu trúc")
    return features


def _interest_items(sentence: str) -> list[str]:
    match = _INTEREST.search(sentence)
    if not match:
        return []
    tail = next(g for g in match.groups() if g)
    tail = re.split(r"\s(?:vì|để|nhưng|khi|hơn)\s|[.;!?]", tail)[0]
    items = []
    for item in re.split(r",|\svà\s", tail):
        item = item.strip(" .")
        if not item or len(item.split()) > 4 or not _TECH_HINT.search(item):
            continue
        items.append(item)
    return items


def extract_profile_facts(message: str) -> dict[str, tuple[str, float]]:
    """Trích fact kèm độ tin cậy: `{field: (value, confidence)}`.

    - Bỏ câu hỏi / yêu cầu nhắc lại.
    - Correction: câu sau ghi đè câu trước; mệnh đề phủ định ("không còn ở X") bị bỏ.
    - Nhiễu: nơi đi họp/công tác, câu đùa, câu giả định ("Nếu ...") không thành fact.
    - Câu rào đón ("hình như", "có lẽ") có độ tin cậy thấp.
    """

    facts: dict[str, tuple[str, float]] = {}
    for sentence in split_sentences(message):
        if is_question(sentence):
            continue
        low = sentence.casefold()
        confidence = LOW_CONFIDENCE if _HEDGE.search(low) else HIGH_CONFIDENCE

        def put(key: str, value: str | None) -> None:
            value = (value or "").replace("\n", " ").strip()
            if value:
                facts[key] = (value, confidence)

        put("name", _extract_name(sentence))
        put("location", _extract_location(sentence))
        put("profession", _extract_profession(sentence))
        style = _style_features(low)
        if style:
            old = facts.get("response_style", ("", 0))[0]
            put("response_style", merge_list_field("response_style", old, LIST_SEPARATOR.join(style)))
        interests = _interest_items(sentence)
        if interests:
            old = facts.get("interests", ("", 0))[0]
            put("interests", merge_list_field("interests", old, LIST_SEPARATOR.join(interests)))
        drink = _DRINK.search(sentence)
        if drink:
            put("favorite_drink", _cut_value(next(g for g in drink.groups() if g)))
        food = _FOOD.search(sentence)
        if food:
            put("favorite_food", _cut_value(next(g for g in food.groups() if g)))
        pet = _PET.search(sentence)
        if pet:
            put("pet", _cut_value(pet.group(1)))
    return facts


def extract_profile_updates(message: str, min_confidence: float = DEFAULT_MIN_CONFIDENCE) -> dict[str, str]:
    """Convert raw user text into stable profile facts (`dict[str, str]`).

    Chỉ trả các fact có độ tin cậy >= `min_confidence`.
    """

    return {
        key: value
        for key, (value, confidence) in extract_profile_facts(message).items()
        if confidence >= min_confidence
    }


# ---------------------------------------------------------------------------
# Gộp fact (correction ghi đè, field danh sách được gộp)
# ---------------------------------------------------------------------------


def _style_group(feature: str) -> str:
    if feature in {"ngắn gọn", "chi tiết"}:
        return "length"
    if feature.endswith("bullet"):
        return "format"
    if feature.startswith("có ví dụ"):
        return "examples"
    if "trade-off" in feature:
        return "tradeoff"
    return "structure" if feature == "có cấu trúc" else feature


def merge_list_field(key: str, old: str, new: str) -> str:
    old_items = [x.strip() for x in (old or "").split(";") if x.strip()]
    new_items = [x.strip() for x in (new or "").split(";") if x.strip()]
    if key == "response_style":
        groups: dict[str, str] = {}
        for item in old_items + new_items:
            group = _style_group(item)
            # "3 bullet" cụ thể hơn "bullet" chung chung: không hạ cấp.
            if group == "format" and item == "bullet" and groups.get(group, "").endswith(" bullet"):
                continue
            groups[group] = item
        ordered = sorted(groups.items(), key=lambda kv: _STYLE_GROUPS.get(kv[0], 99))
        return LIST_SEPARATOR.join(value for _, value in ordered)
    merged: list[str] = []
    for item in old_items + new_items:
        if item.casefold() not in {m.casefold() for m in merged}:
            merged.append(item)
    return LIST_SEPARATOR.join(merged[-MAX_LIST_ITEMS:])


def merge_profile_facts(current: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    merged = dict(current)
    for key, value in updates.items():
        if key in LIST_FIELDS:
            merged[key] = merge_list_field(key, merged.get(key, ""), value)
        else:
            merged[key] = value
    return merged


# ---------------------------------------------------------------------------
# Trả lời recall từ một tập fact (dùng chung cho hai agent offline)
# ---------------------------------------------------------------------------

_FIELD_QUERIES = {
    "name": r"\btên\b|là ai",
    "location": r"ở đâu|nơi ở|\bsống\b|đang ở|còn ở|ở .*không",
    "profession": r"nghề|làm gì|công việc",
    "response_style": r"style|kiểu trả lời|cách trả lời|phong cách|trả lời .*thích|thích .*trả lời",
    "interests": r"quan tâm|sở thích|thích gì",
    "favorite_drink": r"đồ uống|uống gì|thức uống",
    "favorite_food": r"món ăn|ăn gì",
    "pet": r"\bnuôi\b|thú cưng|con gì",
}


def requested_fields(message: str) -> list[str]:
    """Field mà câu hỏi đang hỏi tới (rỗng nếu không phải câu hỏi về hồ sơ)."""

    sentences = [s for s in split_sentences(message) if is_question(s)]
    if not sentences:
        return []
    low = " ".join(sentences).casefold()
    fields = [key for key, pattern in _FIELD_QUERIES.items() if re.search(pattern, low)]
    if "là ai" in low:
        fields += [f for f in ("profession", "interests") if f not in fields]
    if not fields and re.search(r"về mình|biết gì", low):
        fields = list(PROFILE_FIELDS)
    return fields


def compose_recall_answer(message: str, facts: dict[str, str]) -> str | None:
    fields = requested_fields(message)
    if not fields:
        return None
    lines = []
    for key in fields:
        label = PROFILE_FIELDS.get(key, key)
        value = facts.get(key)
        if key in LIST_FIELDS and value:
            value = value.replace(";", ",")
        lines.append(f"- {label}: {value}" if value else f"- {label}: chưa có thông tin")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Compact memory
# ---------------------------------------------------------------------------


def _snippet(text: str, words: int = 8) -> str:
    parts = normalize_text(text).split()
    return " ".join(parts[:words]) + ("…" if len(parts) > words else "")


def _render_summary(facts: dict[str, str], topics: list[str], compacted_messages: int) -> str:
    lines = [f"[Tóm tắt {compacted_messages} message cũ]"]
    if facts:
        lines.append("Fact: " + " | ".join(f"{k}={v}" for k, v in facts.items()))
    if topics:
        lines.append("Ý chính: " + " | ".join(topics))
    return "\n".join(lines)


def _summarize_into(
    messages: list[dict[str, str]], facts: dict[str, str], topics: list[str], max_items: int
) -> tuple[dict[str, str], list[str]]:
    facts = dict(facts)
    topics = list(topics)
    for message in messages:
        if message.get("role") != "user":
            continue
        facts = merge_profile_facts(facts, extract_profile_updates(message.get("content", "")))
        topics.append(_snippet(message.get("content", "")))
    return facts, topics[-max_items:]


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt heuristic: giữ fact ổn định đã trích + vài ý chính ngắn của user."""

    facts, topics = _summarize_into(messages, {}, [], max_items)
    return _render_summary(facts, topics, len(messages))


@dataclass
class CompactMemoryManager:
    """Giữ nguyên `keep_messages` message gần nhất; phần cũ hơn được nén vào summary.

    Summary là tích luỹ: fact của các lần nén trước được giữ và cập nhật (correction thắng).
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)
    max_topics: int = 6

    def _thread(self, thread_id: str) -> dict[str, object]:
        return self.state.setdefault(
            thread_id,
            {"messages": [], "summary": "", "compactions": 0, "facts": {}, "topics": [], "compacted": 0},
        )

    def context_tokens(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        if not thread:
            return 0
        return estimate_tokens(str(thread["summary"])) + sum(
            estimate_tokens(m["content"]) for m in thread["messages"]  # type: ignore[union-attr]
        )

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        thread["messages"].append({"role": role, "content": content})  # type: ignore[union-attr]
        if self.context_tokens(thread_id) > self.threshold_tokens:
            self._compact(thread)

    def _compact(self, thread: dict[str, object]) -> None:
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        keep = max(0, self.keep_messages)
        if len(messages) <= keep:
            return  # không có lịch sử cũ để nén: không tăng counter
        old, recent = (messages[:-keep], messages[-keep:]) if keep else (messages, [])
        facts, topics = _summarize_into(old, thread["facts"], thread["topics"], self.max_topics)  # type: ignore[arg-type]
        thread["facts"], thread["topics"] = facts, topics
        thread["compacted"] = int(thread["compacted"]) + len(old)  # type: ignore[arg-type]
        thread["summary"] = _render_summary(facts, topics, int(thread["compacted"]))  # type: ignore[arg-type]
        thread["messages"] = list(recent)
        thread["compactions"] = int(thread["compactions"]) + 1  # type: ignore[arg-type]

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if not thread:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],  # type: ignore[union-attr]
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),  # type: ignore[arg-type]
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0  # type: ignore[arg-type]
