from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated config for tests with a low compaction threshold."""
    base = load_config()
    return replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=120,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, updated, edited once, and isolated per user."""
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("alice") == ""
    assert store.file_size("alice") == 0

    path = store.write_text("alice", "# User\n- **location**: Hà Nội\n- **note**: Hà Nội\n")
    assert path.exists()
    assert store.file_size("alice") > 0

    assert store.edit_text("alice", "Hà Nội", "Huế") is True
    updated = store.read_text("alice")
    # Only the first occurrence should be replaced.
    assert updated.count("Huế") == 1
    assert updated.count("Hà Nội") == 1
    assert store.edit_text("alice", "không có trong file", "X") is False

    # Other user remains isolated
    assert store.read_text("bob") == ""


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction and preserve recent messages + summary."""
    manager = CompactMemoryManager(threshold_tokens=60, keep_messages=2)
    manager.append("t1", "user", "Mình tên là Minh Tuấn.")
    for i in range(6):
        manager.append("t1", "user", f"Ghi chú dài số {i} " + ("nội dung kỹ thuật " * 10))

    ctx = manager.context("t1")
    assert manager.compaction_count("t1") >= 1
    assert ctx["compactions"] == manager.compaction_count("t1")
    assert len(ctx["messages"]) == 2
    assert "Ghi chú dài số 5" in ctx["messages"][-1]["content"]
    assert "minh tuấn" in _norm(str(ctx["summary"]))
    assert manager.compaction_count("t2") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify AdvancedAgent recalls across fresh threads and restarts, while Baseline forgets."""
    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    baseline.reply("minh_tuan", "s1", "Mình tên là Minh Tuấn và đang ở Hải Phòng.")
    base_same = _norm(baseline.reply("minh_tuan", "s1", "Mình tên gì?")["response"])
    base_new = _norm(baseline.reply("minh_tuan", "s2", "Mình tên gì?")["response"])
    assert "minh tuấn" in base_same
    assert "minh tuấn" not in base_new
    assert baseline.memory_file_size("minh_tuan") == 0

    advanced.reply("minh_tuan", "s1", "Mình tên là Minh Tuấn và đang ở Hải Phòng.")
    assert advanced.memory_file_size("minh_tuan") > 0

    restarted = AdvancedAgent(cfg, force_offline=True)
    adv_new = _norm(restarted.reply("minh_tuan", "s2", "Mình tên gì và đang ở đâu?")["response"])
    assert "minh tuấn" in adv_new
    assert "hải phòng" in adv_new


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare cumulative prompt load of BaselineAgent vs AdvancedAgent on a long thread."""
    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for i in range(20):
        msg = f"Lượt {i}: " + ("Phân tích hệ thống memory và đánh đổi chi phí token. " * 8)
        baseline.reply("stress_user", "long_thread", msg)
        advanced.reply("stress_user", "long_thread", msg)

    assert advanced.compaction_count("long_thread") > 0
    assert baseline.compaction_count("long_thread") == 0
    assert 0 < advanced.prompt_token_usage("long_thread") < baseline.prompt_token_usage("long_thread")


def test_outside_dataset_correction_and_user_isolation(tmp_path: Path) -> None:
    """Verify correction overwrites old fact, ignores noise, and isolates users."""
    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("u1", "t1", "Mình tên là Thảo Vy. Mình đang sống ở Cần Thơ.")
    agent.reply("u1", "t1", "Mình không còn ở Cần Thơ, giờ chuyển sang sống ở Đà Lạt.")
    agent.reply("u1", "t1", "Tokyo chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("u2", "t2", "Mình tên là Hoàng Nam. Mình ở Vinh.")

    ans_u1 = _norm(agent.reply("u1", "t3", "Mình tên gì và hiện đang ở đâu?")["response"])
    assert "thảo vy" in ans_u1
    assert "đà lạt" in ans_u1
    assert "cần thơ" not in ans_u1
    assert "tokyo" not in ans_u1
    assert "hoàng nam" not in ans_u1

    ans_u2 = _norm(agent.reply("u2", "t4", "Mình tên gì và hiện đang ở đâu?")["response"])
    assert "hoàng nam" in ans_u2
    assert "vinh" in ans_u2
    assert "thảo vy" not in ans_u2
