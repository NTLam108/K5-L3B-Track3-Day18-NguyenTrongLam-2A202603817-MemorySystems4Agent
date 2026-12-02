from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates


def make_config(tmp_path: Path):
    """Config cô lập: state nằm trong tmp_path, ngưỡng compact nhỏ để nén xảy ra nhanh."""

    base = load_config(tmp_path)
    return replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=120,
        compact_keep_messages=2,
    )


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def ask(agent, user: str, thread: str, message: str) -> str:
    result = agent.reply(user, thread, message)
    assert isinstance(result, dict) and isinstance(result["response"], str)
    return norm(result["response"])


# ---------------------------------------------------------------------------
# 4 test cốt lõi (CP5)
# ---------------------------------------------------------------------------


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """User.md: tạo, đọc lại từ instance mới, edit đúng 1 lần, không lẫn user, không thoát root."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("khoa") == "" and store.file_size("khoa") == 0

    path = store.write_text("khoa", "- location: Cần Thơ\n- note: Cần Thơ mùa nước nổi\n")
    store.write_text("mai", "- location: Vinh\n")
    assert path == store.path_for("khoa") and path.name == "User.md"
    assert path.resolve().is_relative_to((tmp_path / "profiles").resolve())

    assert store.edit_text("khoa", "Cần Thơ", "Quy Nhơn") is True
    assert store.read_text("khoa") == "- location: Quy Nhơn\n- note: Cần Thơ mùa nước nổi\n"
    assert store.edit_text("khoa", "Hải Phòng", "x") is False
    assert store.edit_text("khoa", "", "x") is False

    reopened = UserProfileStore(tmp_path / "profiles")
    assert reopened.facts("khoa")["location"] == "Quy Nhơn"
    assert reopened.read_text("mai") == "- location: Vinh\n"
    assert reopened.file_size("khoa") == len(reopened.read_text("khoa").encode("utf-8"))

    # Hai ID khác nhau sau khi làm sạch không được dùng chung file; ID nguy hiểm vẫn nằm trong root.
    assert store.path_for("a.b") != store.path_for("a/b") != store.path_for("a_b")
    for unsafe in ("../../etc", "..", "C:\\Windows", "/abs/path"):
        assert store.path_for(unsafe).resolve().is_relative_to(store.root_dir.resolve())


def test_compact_trigger(tmp_path: Path) -> None:
    """Thread dài kích hoạt compact: giữ đúng recent, summary kế thừa fact cũ, thread khác độc lập."""

    config = make_config(tmp_path)
    manager = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    manager.append("t", "user", "Mình tên là Hoàng Yến. Mình đang sống ở Hải Phòng.")
    texts = [f"Nhật ký vận hành số {i}: " + "pipeline dữ liệu chạy ổn định, cần theo dõi thêm. " * 8 for i in range(12)]
    for text in texts:
        manager.append("t", "user", text)

    ctx = manager.context("t")
    assert manager.compaction_count("t") >= 2 and ctx["compactions"] == manager.compaction_count("t")
    assert ctx["messages"] == [{"role": "user", "content": t} for t in texts[-2:]]
    summary = norm(ctx["summary"])
    assert "hoàng yến" in summary and "hải phòng" in summary  # fact từ lần nén đầu vẫn còn
    replaced = sum(estimate_tokens(t) for t in texts[:-2])
    assert estimate_tokens(ctx["summary"]) < replaced  # summary thực sự ngắn hơn phần bị thay

    # Ngắn hơn ngưỡng thì không nén; thread khác không dùng chung counter.
    manager.append("short", "user", "Xin chào")
    assert manager.compaction_count("short") == 0
    assert manager.context("short") == {"messages": [{"role": "user", "content": "Xin chào"}], "summary": "", "compactions": 0}


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced nhớ qua instance + thread mới; Baseline chỉ nhớ trong thread cũ."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    teach = "Chào bạn, mình tên là Trần Bảo. Mình đang sống ở Quy Nhơn và làm data analyst."
    for agent in (baseline, advanced):
        agent.reply("bao", "s1", teach)

    assert "trần bảo" in ask(baseline, "bao", "s1", "Mình tên gì?")
    fresh_baseline = ask(baseline, "bao", "s2", "Tên mình là gì và mình ở đâu?")
    assert "trần bảo" not in fresh_baseline and "quy nhơn" not in fresh_baseline
    assert baseline.memory_file_size("bao") == 0 and advanced.memory_file_size("bao") > 0

    restarted = AdvancedAgent(config, force_offline=True)
    answer = ask(restarted, "bao", "s2", "Tên mình là gì, mình ở đâu và làm nghề gì?")
    assert "trần bảo" in answer and "quy nhơn" in answer and "data analyst" in answer


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Cùng thread dài: Advanced có compact và tổng prompt nhỏ hơn hẳn Baseline."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for i in range(30):
        text = f"Ghi chú số {i}: " + "phân tích log hệ thống và độ trễ API trong giờ cao điểm. " * 6
        baseline.reply("ops", "long", text)
        advanced.reply("ops", "long", text)

    assert baseline.compaction_count("long") == 0
    assert advanced.compaction_count("long") > 0
    base_load = baseline.prompt_token_usage("long")
    adv_load = advanced.prompt_token_usage("long")
    assert 0 < adv_load < base_load * 0.5
    # Token hội thoại (user + assistant) không phụ thuộc compact: hai bên cùng bậc.
    assert advanced.token_usage("long") > 0 and baseline.token_usage("long") > 0


# ---------------------------------------------------------------------------
# Ca bổ sung ngoài dataset: correction / nhiễu / tách user / confidence (bonus B1)
# ---------------------------------------------------------------------------


def test_correction_noise_and_isolation_outside_dataset(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)
    agent.reply("linh", "a", "Mình tên là Phương Linh. Mình sống ở Cần Thơ và là frontend developer.")
    agent.reply("linh", "a", "Mình không còn ở Cần Thơ nữa, giờ mình chuyển về sống ở Đà Lạt.")
    agent.reply("linh", "a", "Tuần sau mình đi công tác ở Tokyo ba ngày.")
    agent.reply("linh", "a", "Data scientist chỉ là câu đùa của sếp, mình vẫn là frontend developer.")
    agent.reply("linh", "a", "Mình có còn ở Cần Thơ không?")
    agent.reply("other", "a", "Mình tên là Quốc Huy. Mình ở Vũng Tàu.")

    answer = ask(agent, "linh", "fresh", "Mình đang ở đâu và làm nghề gì?")
    assert "đà lạt" in answer and "frontend developer" in answer
    for wrong in ("cần thơ", "tokyo", "data scientist", "vũng tàu"):
        assert wrong not in answer
    assert "quốc huy" not in ask(agent, "linh", "fresh-2", "Tên mình là gì?")
    profile = agent.profile_store.read_text("linh")
    assert "Cần Thơ" not in profile and "Tokyo" not in profile


@pytest.mark.parametrize(
    "threshold,stored",
    [(0.7, False), (0.4, True)],
)
def test_confidence_threshold_controls_hedged_facts(tmp_path: Path, threshold: float, stored: bool) -> None:
    """Bonus B1: câu rào đón ("hình như") có confidence thấp; chỉ ghi khi ngưỡng cho phép."""

    assert extract_profile_updates("Hình như mình sẽ chuyển ra Hà Nội.") == {}
    assert extract_profile_updates("Hình như mình sẽ chuyển ra Hà Nội.", min_confidence=0.4) == {"location": "Hà Nội"}

    config = replace(make_config(tmp_path), confidence_threshold=threshold)
    agent = AdvancedAgent(config, force_offline=True)
    agent.reply("u", "t", "Mình đang sống ở Huế.")
    agent.reply("u", "t", "Hình như mình sẽ chuyển ra Hà Nội.")
    answer = ask(agent, "u", "fresh", "Mình đang ở đâu?")
    assert ("hà nội" in answer) is stored
    assert ("huế" in answer) is (not stored)
