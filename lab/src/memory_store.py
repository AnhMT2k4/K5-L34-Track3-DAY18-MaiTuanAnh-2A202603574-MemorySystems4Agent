from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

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

_SAFE_USER_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

_QUESTION_MARKERS = (
    "phải không",
    "là gì",
    "ở đâu",
    "tên gì",
    "nghề gì",
    "như thế nào",
    "thế nào",
    "nuôi con gì",
    "nhắc lại giúp",
    "nhắc lại xem",
)

_NEGATION_OR_NOISE_MARKERS = (
    "không còn",
    "không phải",
    "không sống",
    "chỉ là",
    "câu đùa",
    "nói đùa",
    "đùa thôi",
    "đi họp",
    "ra họp",
    "công tác",
    "lúc đầu",
    "trước đây",
    "ví dụ cũ",
    "đừng lấy",
    "đừng nói",
    "nếu sau này",
    "nếu có dịp",
)

_LOCATION_CONTEXT_MARKERS = (
    "ở ",
    "sống ở",
    "đang ở",
    "hiện ở",
    "chuyển sang",
    "chuyển tới",
    "chuyển về",
    "làm việc ở",
    "nơi ở",
    "cập nhật từ",
)

_PROFESSION_RE = re.compile(
    r"(?:nghề(?:\s+nghiệp)?(?:\s+hiện\s+tại)?(?:\s+của\s+mình)?(?:\s+vẫn)?\s+là|"
    r"làm\s+nghề|đang\s+làm|chuyển\s+sang|(?:mình|tôi|em|anh|chị)\s+làm|nghề)\s+"
    r"([A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9 _-]{1,40}?"
    r"(?:engineer|developer|scientist|analyst|manager|designer|architect|lead|dev|"
    r"kỹ\s+sư|lập\s+trình\s+viên|giáo\s+viên|bác\s+sĩ|sinh\s+viên|nhà\s+nghiên\s+cứu))",
    re.IGNORECASE,
)

_NAME_RE = re.compile(
    r"(?:(?:mình|tôi|em|anh|chị)\s+(?:tên\s+là|tên)|tên\s+(?:mình|tôi)\s+là|tên\s+là|tên)\s+"
    r"([A-Za-zÀ-ỹĐđ][A-Za-zÀ-ỹĐđ0-9 _-]{0,40})",
    re.IGNORECASE,
)

_DRINK_RE = re.compile(
    r"(?:đồ\s+uống\s+yêu\s+thích(?:\s+của\s+mình)?\s+(?:là|:)|"
    r"(?:vẫn\s+uống|hay\s+uống|thích\s+uống))\s+([^,.!?\n]+)",
    re.IGNORECASE,
)

_FOOD_RE = re.compile(
    r"(?:món(?:\s+ăn)?\s+yêu\s+thích(?:\s+của\s+mình)?\s+(?:là|:)|"
    r"buổi\s+trưa\s+mình\s+ăn)\s+([^,.!?\n]+)",
    re.IGNORECASE,
)

_PET_RE = re.compile(
    r"(?:nuôi(?:\s+một)?(?:\s+bé|\s+con|\s+chú)?|con)\s+"
    r"((?:corgi|mèo|chó|cún|hamster|thỏ|chim)[^,.!?\n]*)",
    re.IGNORECASE,
)

_TECH_KEYWORDS = (
    "Python",
    "AI ứng dụng",
    "AI agent",
    "AI",
    "MLOps",
    "RAG",
    "evaluation",
    "memory architecture",
    "benchmark memory",
    "async Python",
)

_STYLE_KEYWORDS = (
    "ngắn gọn",
    "ngắn",
    "3 bullet",
    "bullet ngắn",
    "bullet",
    "rõ ý",
    "có cấu trúc",
    "ví dụ thực tế",
    "ví dụ thực chiến",
    "trade-off",
    "định lượng",
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from character length."""
    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        """Validate user_id and return `<root_dir>/<user_id>/User.md` safely."""
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        cleaned = user_id.strip()
        if cleaned in {".", ".."} or ".." in cleaned or not _SAFE_USER_ID_RE.fullmatch(cleaned):
            raise ValueError(f"Unsafe user_id: {user_id!r}")
        root_resolved = self.root_dir.resolve()
        candidate = (root_resolved / cleaned / "User.md").resolve()
        if not candidate.is_relative_to(root_resolved):
            raise ValueError(f"Path escapes profile root: {user_id!r}")
        return candidate

    def read_text(self, user_id: str) -> str:
        """Return User.md content or empty string if the user has no file yet."""
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        """Write markdown content to disk and return the file path."""
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        """Replace one occurrence inside User.md and return whether it changed."""
        if not search_text:
            return False
        path = self.path_for(user_id)
        if not path.exists():
            return False
        content = path.read_text(encoding="utf-8")
        if search_text not in content:
            return False
        updated = content.replace(search_text, replacement, 1)
        path.write_text(updated, encoding="utf-8")
        return True

    def file_size(self, user_id: str) -> int:
        """Return current User.md file size in bytes (0 if missing)."""
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def read_facts(self, user_id: str) -> dict[str, str]:
        """Parse structured `- **key**: value` facts from User.md."""
        text = self.read_text(user_id)
        facts: dict[str, str] = {}
        for line in text.splitlines():
            match = re.match(r"^\s*-\s+\*\*([a-zA-Z0-9_]+)\*\*:\s*(.+?)\s*$", line)
            if match:
                facts[match.group(1)] = match.group(2)
        return facts

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path | None:
        """Merge extracted facts into User.md without losing existing unaffected fields."""
        if not updates:
            return None
        facts = self.read_facts(user_id)
        for key, value in updates.items():
            cleaned = normalize_text(value)
            if not cleaned:
                continue
            if key in {"interests", "response_style"} and key in facts:
                existing_items = [x.strip() for x in facts[key].split(",") if x.strip()]
                for item in [x.strip() for x in cleaned.split(",") if x.strip()]:
                    if item.casefold() not in {e.casefold() for e in existing_items}:
                        existing_items.append(item)
                facts[key] = ", ".join(existing_items)
            else:
                facts[key] = cleaned
        lines = [f"# User Profile: {user_id}", ""]
        for key in PROFILE_FIELDS:
            if key in facts:
                lines.append(f"- **{key}**: {facts[key]}")
        for key, value in facts.items():
            if key not in PROFILE_FIELDS:
                lines.append(f"- **{key}**: {value}")
        return self.write_text(user_id, "\n".join(lines) + "\n")


def _is_question(sentence: str) -> bool:
    normed = normalize_text(sentence).casefold()
    if not normed or normed.endswith("?"):
        return True
    return any(marker in normed for marker in _QUESTION_MARKERS)


def _split_clauses(sentence: str) -> list[str]:
    """Split a sentence into clauses on commas, semicolons, or contrast conjunctions."""
    parts = re.split(
        r"[,;:]|\b(?:nhưng|chứ|dù\s+trước\s+đó|tuy\s+nhiên)\b",
        sentence,
        flags=re.IGNORECASE,
    )
    return [normalize_text(p) for p in parts if p and p.strip()]


def _has_noise_or_negation(clause: str) -> bool:
    low = clause.casefold()
    return any(marker in low for marker in _NEGATION_OR_NOISE_MARKERS)


def _clean_tail(value: str) -> str:
    cleaned = normalize_text(value)
    cleaned = re.sub(
        r"\s+(?:nhé|ạ|đây|rồi|nữa|trong\s+giai\s+đoạn\s+này|cho\s+.*|và\s+đang.*)$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned.strip(" .,:;\"'")


def extract_profile_updates(message: str) -> dict[str, str]:
    """Extract stable profile facts from raw user text, ignoring questions and noise."""
    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue
        low_sentence = sentence.casefold()
        if any(w in low_sentence for w in ("nếu sau này", "ví dụ cũ", "câu đùa", "đùa với")):
            continue

        for clause in _split_clauses(sentence):
            if _has_noise_or_negation(clause):
                continue
            low_clause = clause.casefold()

            # Name
            name_match = _NAME_RE.search(clause)
            if name_match:
                candidate_name = _clean_tail(name_match.group(1))
                # Avoid capturing non-name phrases like "gì" or "Bơ" from pet mentions
                if candidate_name and "corgi" not in low_clause and len(candidate_name.split()) <= 4:
                    updates["name"] = candidate_name

            # Location
            if any(marker in low_clause for marker in _LOCATION_CONTEXT_MARKERS):
                locs = find_known_locations(clause)
                if locs:
                    updates["location"] = locs[-1][0]

            # Profession
            prof_match = _PROFESSION_RE.search(clause)
            if prof_match:
                updates["profession"] = _clean_tail(prof_match.group(1))

            # Favorite drink
            drink_match = _DRINK_RE.search(clause)
            if drink_match:
                drink_val = _clean_tail(drink_match.group(1))
                drink_val = re.sub(r"\s+như\s+cũ$", "", drink_val, flags=re.IGNORECASE).strip()
                if drink_val:
                    updates["favorite_drink"] = drink_val
            elif "cà phê sữa đá" in low_clause and "thích" in low_clause:
                updates["favorite_drink"] = "cà phê sữa đá"

            # Favorite food
            food_match = _FOOD_RE.search(clause)
            if food_match:
                food_val = _clean_tail(food_match.group(1))
                food_val = re.sub(r"\s+và\s+thấy.*$", "", food_val, flags=re.IGNORECASE).strip()
                if food_val:
                    updates["favorite_food"] = food_val

            # Pet
            pet_match = _PET_RE.search(clause)
            if pet_match:
                pet_val = _clean_tail(pet_match.group(1))
                pet_val = re.sub(r"\s+(?:dạo\s+này|hôm\s+nay|vì\s+mình).*$", "", pet_val, flags=re.IGNORECASE).strip()
                if pet_val:
                    updates["pet"] = pet_val

            # Response style
            if any(k in low_clause for k in ("trả lời", "style", "giải thích", "câu trả lời")):
                matched_styles = [kw for kw in _STYLE_KEYWORDS if kw.casefold() in low_clause]
                if matched_styles:
                    existing = updates.get("response_style", "")
                    parts = [p.strip() for p in existing.split(",") if p.strip()]
                    for kw in matched_styles:
                        if kw.casefold() not in {p.casefold() for p in parts}:
                            parts.append(kw)
                    updates["response_style"] = ", ".join(parts)

            # Technical interests
            if any(k in low_clause for k in ("thích", "quan tâm", "liên quan", "ôn lại", "học thêm")):
                matched_tech = [kw for kw in _TECH_KEYWORDS if kw.casefold() in low_clause]
                if matched_tech:
                    existing = updates.get("interests", "")
                    parts = [p.strip() for p in existing.split(",") if p.strip()]
                    for kw in matched_tech:
                        if kw.casefold() not in {p.casefold() for p in parts}:
                            parts.append(kw)
                    updates["interests"] = ", ".join(parts)

        # Sentence-level technical interests when a sentence lists items after commas
        if any(k in low_sentence for k in ("thích", "quan tâm", "liên quan", "ôn lại", "học thêm")):
            positive_text = " ".join(c for c in _split_clauses(sentence) if not _has_noise_or_negation(c)).casefold()
            matched_tech = [kw for kw in _TECH_KEYWORDS if kw.casefold() in positive_text]
            if matched_tech:
                existing = updates.get("interests", "")
                parts = [p.strip() for p in existing.split(",") if p.strip()]
                for kw in matched_tech:
                    if kw.casefold() not in {p.casefold() for p in parts}:
                        parts.append(kw)
                updates["interests"] = ", ".join(parts)

    return updates


def _is_fact_bearing(text: str) -> bool:
    return bool(extract_profile_updates(text))


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages while preserving key facts."""
    if not messages or max_items <= 0:
        return ""
    fact_lines: list[str] = []
    other_lines: list[str] = []
    seen: set[str] = set()
    for msg in messages:
        role = msg.get("role", "user")
        content = normalize_text(msg.get("content", ""))
        if not content:
            continue
        first_sentence = split_sentences(content)[0] if split_sentences(content) else content
        snippet = first_sentence[:140].rstrip()
        if len(first_sentence) > 140:
            snippet += "..."
        line = f"- [{role}] {snippet}"
        key = line.casefold()
        if key in seen:
            continue
        seen.add(key)
        if _is_fact_bearing(content):
            fact_lines.append(line)
        else:
            other_lines.append(line)

    selected = fact_lines[:max_items]
    remaining = max_items - len(selected)
    if remaining > 0 and other_lines:
        selected.extend(other_lines[-remaining:])
    return "\n".join(selected)


def _merge_summaries(existing: str, new_summary: str, max_items: int = 8) -> str:
    """Merge previous summary with newly compacted summary, keeping earlier facts."""
    combined_lines = [line.strip() for line in (existing + "\n" + new_summary).splitlines() if line.strip()]
    fact_lines: list[str] = []
    other_lines: list[str] = []
    seen: set[str] = set()
    for line in combined_lines:
        key = line.casefold()
        if key in seen:
            continue
        seen.add(key)
        body = re.sub(r"^-\s*\[[^\]]+\]\s*", "", line)
        if _is_fact_bearing(body):
            fact_lines.append(line)
        else:
            other_lines.append(line)
    selected = fact_lines[:max_items]
    remaining = max_items - len(selected)
    if remaining > 0 and other_lines:
        selected.extend(other_lines[-remaining:])
    return "\n".join(selected)


@dataclass
class CompactMemoryManager:
    """Compact memory for long threads: keeps recent messages and summarizes older ones."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def append(self, thread_id: str, role: str, content: str) -> None:
        """Append a message and compact older history if token threshold is exceeded."""
        thread = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        summary = str(thread["summary"])
        total_tokens = estimate_tokens(summary) + sum(estimate_tokens(m["content"]) for m in messages)
        keep = max(0, self.keep_messages)
        if total_tokens > self.threshold_tokens and len(messages) > keep:
            older = messages[:-keep] if keep > 0 else list(messages)
            recent = messages[-keep:] if keep > 0 else []
            if older:
                new_summary = summarize_messages(older)
                thread["summary"] = _merge_summaries(summary, new_summary)
                thread["messages"] = recent
                thread["compactions"] = int(thread["compactions"]) + 1  # type: ignore[arg-type]

    def context(self, thread_id: str) -> dict[str, object]:
        """Return per-thread context dict with `messages`, `summary`, and `compactions`."""
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        thread = self.state[thread_id]
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        return {
            "messages": [dict(m) for m in messages],
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),  # type: ignore[arg-type]
        }

    def compaction_count(self, thread_id: str) -> int:
        """Return number of compactions for this thread."""
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])  # type: ignore[arg-type]
