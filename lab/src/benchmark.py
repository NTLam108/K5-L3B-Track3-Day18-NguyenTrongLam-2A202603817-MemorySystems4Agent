from __future__ import annotations

import json
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens

COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)

# Câu trả lời "biết mình không biết": không bị phạt như bịa, nhưng không được điểm "có thông tin".
UNKNOWN_MARKERS = ("chưa có thông tin", "không biết", "không nhớ")
CONCISE_TOKEN_LIMIT = 80


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int
    # Chi tiết từng câu recall (không in trong bảng, dùng để đối chiếu/report).
    details: list[dict[str, Any]] = field(default_factory=list, repr=False, compare=False)


def load_conversations(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a list of conversations")
    return data


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _hits(answer: str, expected: list[str]) -> int:
    normalized = _norm(answer)
    return sum(1 for item in expected if _norm(item) in normalized)


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu đủ mọi chuỗi kỳ vọng, 0.5 nếu một phần, 0 nếu không có (expected rỗng = 0)."""

    if not expected:
        return 0
    hits = _hits(answer, expected)
    if hits == len(expected):
        return 1
    return 0.5 if hits else 0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Điểm 0–5 heuristic, KHÔNG phải đánh giá ngữ nghĩa của model thật.

    quality = 3 × coverage + 1 × concise + 1 × informative
    - coverage    = tỉ lệ chuỗi kỳ vọng xuất hiện (NFC + casefold); expected rỗng → 0
    - concise     = 1 nếu câu trả lời ≤ 80 token ước lượng (người dùng yêu cầu ngắn gọn)
    - informative = 1 nếu không chứa dấu hiệu "chưa có thông tin/không biết" và coverage > 0
    Câu trả lời rỗng = 0.
    """

    if not (answer or "").strip():
        return 0.0
    coverage = _hits(answer, expected) / len(expected) if expected else 0.0
    concise = 1.0 if estimate_tokens(answer) <= CONCISE_TOKEN_LIMIT else 0.0
    normalized = _norm(answer)
    informative = 1.0 if coverage > 0 and not any(m in normalized for m in UNKNOWN_MARKERS) else 0.0
    return round(min(5.0, max(0.0, 3 * coverage + concise + informative)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent trên danh sách conversation theo giao thức chung.

    - Mỗi conversation nạp vào một training thread riêng; ngay sau đó mỗi câu recall dùng
      một thread mới chưa có message.
    - Token/prompt/compaction cộng trên mọi thread (training + recall).
    - Memory growth = tổng (kích thước sau - kích thước trước) của mọi user trong suite.
    - `expected_contains` chỉ được dùng để chấm, không bao giờ truyền vào agent.
    """

    threads: list[str] = []
    initial_sizes: dict[str, int] = {}
    recall_scores: list[float] = []
    quality_scores: list[float] = []
    details: list[dict[str, Any]] = []

    for index, conversation in enumerate(conversations):
        user_id = conversation["user_id"]
        conv_id = conversation.get("id", f"conv-{index}")
        if user_id not in initial_sizes:
            initial_sizes[user_id] = agent.memory_file_size(user_id)

        train_thread = f"{agent_name}:{index:03d}:{conv_id}:train"
        threads.append(train_thread)
        for turn in conversation["turns"]:
            agent.reply(user_id, train_thread, turn)

        for q_index, item in enumerate(conversation.get("recall_questions", [])):
            recall_thread = f"{agent_name}:{index:03d}:{conv_id}:recall-{q_index}"
            threads.append(recall_thread)
            answer = str(agent.reply(user_id, recall_thread, item["question"]).get("response", ""))
            expected = list(item.get("expected_contains", []))
            score = recall_points(answer, expected)
            quality = heuristic_quality(answer, expected)
            recall_scores.append(score)
            quality_scores.append(quality)
            details.append(
                {"conversation": conv_id, "question": item["question"], "answer": answer, "recall": score, "quality": quality}
            )

    growth = sum(agent.memory_file_size(user) - before for user, before in initial_sizes.items())
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0,
        response_quality=round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0,
        memory_growth_bytes=growth,
        compactions=sum(agent.compaction_count(t) for t in threads),
        details=details,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    table = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    try:
        from tabulate import tabulate

        return tabulate(table, headers=COLUMNS, tablefmt="github")
    except ImportError:  # pragma: no cover - tabulate nằm trong requirements offline
        lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
        lines += ["| " + " | ".join(str(cell) for cell in r) + " |" for r in table]
        return "\n".join(lines)


def run_suite(config, conversations: list[dict[str, Any]]) -> list[BenchmarkRow]:
    """Mỗi agent chạy trong một thư mục state tạm mới, tự dọn khi xong."""

    rows = []
    for name, agent_cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        with tempfile.TemporaryDirectory(prefix=f"day18-{name.lower()}-") as tmp:
            suite_config = replace(config, state_dir=Path(tmp))
            agent = agent_cls(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
    return rows


def _describe(conversations: list[dict[str, Any]]) -> str:
    turns = sum(len(c["turns"]) for c in conversations)
    questions = sum(len(c.get("recall_questions", [])) for c in conversations)
    return f"{len(conversations)} conversation / {turns} lượt / {questions} câu recall"


def main() -> None:
    """Chạy Standard và Long-Context Stress, in hai bảng Baseline vs Advanced."""

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    config = load_config(Path(__file__).resolve().parents[2])
    suites = (
        ("Standard", config.data_dir / "conversations.json"),
        ("Long-Context Stress", config.data_dir / "advanced_long_context.json"),
    )
    print(
        f"Offline deterministic benchmark | compact threshold={config.compact_threshold_tokens} tokens, "
        f"keep={config.compact_keep_messages} messages | estimator: ceil(chars/4)"
    )
    for title, path in suites:
        conversations = load_conversations(path)
        rows = run_suite(config, conversations)
        print(f"\n## {title} ({_describe(conversations)})\n")
        print(format_rows(rows))
        advanced = rows[-1]
        print("\nAdvanced recall answers:")
        for item in advanced.details:
            answer = item["answer"].replace("\n", " ")
            print(f"- [{item['conversation']}] recall={item['recall']} quality={item['quality']} | {answer}")


if __name__ == "__main__":
    main()
