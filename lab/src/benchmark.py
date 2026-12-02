from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from vi_text import normalize_text


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0 / 0.5 / 1 depending on how many expected facts appear (NFC + casefold)."""
    if not expected:
        return 0.0
    norm_answer = normalize_text(answer).casefold()
    hits = sum(1 for item in expected if normalize_text(item).casefold() in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight deterministic quality score in [0, 5] for offline mode.

    Formula:
    - 0.0 if empty/whitespace
    - Up to 3.5 points from recall_points(answer, expected)
    - +0.5 if length >= 8 chars
    - +0.5 if length <= 400 chars (concise)
    - +0.5 if not an evasion ("chưa có thông tin")
    """
    cleaned = normalize_text(answer)
    if not cleaned:
        return 0.0
    score = 3.5 * recall_points(cleaned, expected)
    if len(cleaned) >= 8:
        score += 0.5
    if len(cleaned) <= 400:
        score += 0.5
    if "chưa có thông tin" not in cleaned.casefold():
        score += 0.5
    return round(min(5.0, max(0.0, score)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over conversations using fresh recall threads after each conversation."""
    unique_users = list(dict.fromkeys(conv["user_id"] for conv in conversations))
    initial_mem = {uid: agent.memory_file_size(uid) for uid in unique_users}

    all_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = conv["user_id"]
        conv_id = conv.get("id", f"conv-{conv_idx}")
        train_thread = f"{conv_id}-train-{conv_idx}"
        all_threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, turn)

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}-recall-{conv_idx}-{q_idx}"
            all_threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, item["question"])
            answer = result.get("response", "")
            expected = item.get("expected_contains", [])
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(agent.token_usage(tid) for tid in all_threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(tid) for tid in all_threads)
    compactions = sum(agent.compaction_count(tid) for tid in all_threads)
    memory_growth_bytes = sum(agent.memory_file_size(uid) - initial_mem[uid] for uid in unique_users)

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a Markdown comparison table."""
    header = (
        "| Agent | Agent tokens only | Prompt tokens processed | "
        "Cross-session recall | Response quality | Memory growth (bytes) | Compactions |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for row in rows:
        lines.append(
            f"| {row.agent_name} | {row.agent_tokens_only} | {row.prompt_tokens_processed} | "
            f"{row.recall_score:.4f} | {row.response_quality:.2f} | "
            f"{row.memory_growth_bytes} | {row.compactions} |"
        )
    return "\n".join(lines)


def _run_suite(title: str, conversations: list[dict[str, Any]], base_config) -> None:
    with tempfile.TemporaryDirectory() as tmp_base, tempfile.TemporaryDirectory() as tmp_adv:
        cfg_base = replace(base_config, state_dir=Path(tmp_base))
        cfg_adv = replace(base_config, state_dir=Path(tmp_adv))

        baseline = BaselineAgent(cfg_base, force_offline=True)
        advanced = AdvancedAgent(cfg_adv, force_offline=True)

        row_base = run_agent_benchmark("Baseline", baseline, conversations, cfg_base)
        row_adv = run_agent_benchmark("Advanced", advanced, conversations, cfg_adv)

        print(f"## {title}")
        print(format_rows([row_base, row_adv]))
        print()


def main() -> None:
    """Run Standard and Long-Context Stress benchmark suites offline with isolated state."""
    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard = load_conversations(root / "lab/raw-data/conversations.json")
    stress = load_conversations(root / "lab/raw-data/advanced_long_context.json")

    _run_suite("Standard Benchmark (10 conversations, 101 turns, 14 recall)", standard, config)
    _run_suite("Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall)", stress, config)


if __name__ == "__main__":
    main()
