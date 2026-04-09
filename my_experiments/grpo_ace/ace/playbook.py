"""
Playbook management for the IFC ACE outer-service setup.

Text format:
    [section_slug-00001] helpful=X harmful=Y :: content
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


SECTION_SLUGS = {
    "strategies_and_insights": "str",
    "tool_calling_patterns": "tcp",
    "constraint_rules": "cst",
    "common_mistakes_to_avoid": "mis",
    "domain_knowledge": "dom",
    "others": "oth",
}

SECTION_HEADERS = {
    "strategies_and_insights": "## STRATEGIES & INSIGHTS",
    "tool_calling_patterns": "## TOOL CALLING PATTERNS",
    "constraint_rules": "## CONSTRAINT RULES",
    "common_mistakes_to_avoid": "## COMMON MISTAKES TO AVOID",
    "domain_knowledge": "## DOMAIN KNOWLEDGE",
    "others": "## OTHERS",
}

EMPTY_PLAYBOOK = "\n\n".join(SECTION_HEADERS.values())


def normalize_section_name(section_name: str) -> str:
    normalized = section_name.strip().lower().replace(" ", "_").replace("&", "and")
    return normalized or "others"


def get_section_slug(section_name: str) -> str:
    return SECTION_SLUGS.get(normalize_section_name(section_name), "oth")


def get_section_header(section_name: str) -> str:
    return SECTION_HEADERS.get(normalize_section_name(section_name), SECTION_HEADERS["others"])


def _header_to_section(line: str) -> str:
    raw = line.strip()[2:].strip().lower()
    return normalize_section_name(raw)


def parse_playbook_line(line: str) -> dict | None:
    pattern = r"\[([^\]]+)\]\s*helpful=(\d+)\s*harmful=(\d+)\s*::\s*(.*)"
    match = re.match(pattern, line.strip())
    if not match:
        return None
    return {
        "id": match.group(1),
        "helpful": int(match.group(2)),
        "harmful": int(match.group(3)),
        "content": match.group(4),
        "raw_line": line,
    }


def format_playbook_line(bullet_id: str, helpful: int, harmful: int, content: str) -> str:
    return f"[{bullet_id}] helpful={helpful} harmful={harmful} :: {content}"


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _tokenize_text(text: str) -> set[str]:
    text = _normalize_text(text)
    latin = set(re.findall(r"[a-z0-9_]+", text))
    cjk_chars = [c for c in text if "\u4e00" <= c <= "\u9fff"]
    cjk_ngrams = set(cjk_chars)
    cjk_ngrams.update("".join(cjk_chars[i : i + 2]) for i in range(len(cjk_chars) - 1))
    return {token for token in latin | cjk_ngrams if token}


def text_similarity(text_a: str, text_b: str) -> float:
    tokens_a = _tokenize_text(text_a)
    tokens_b = _tokenize_text(text_b)
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = len(tokens_a & tokens_b)
    union = len(tokens_a | tokens_b)
    return intersection / union if union else 0.0


@dataclass
class PlaybookEntry:
    id: str
    helpful: int
    harmful: int
    content: str
    section: str

    def to_line(self) -> str:
        return format_playbook_line(self.id, self.helpful, self.harmful, self.content)


class Playbook:
    """
    Single playbook file with backward-compatible helpers plus upsert primitives for
    the ACE outer-service workflow.
    """

    def __init__(self, path: str = "playbook.txt", initial_content: str | None = None):
        self.path = path
        self.next_global_id = 1
        self.text = initial_content if initial_content is not None else self._load_or_create()
        self._sync_next_id()

    def _load_or_create(self) -> str:
        try:
            return Path(self.path).read_text(encoding="utf-8")
        except FileNotFoundError:
            return EMPTY_PLAYBOOK

    def _sync_next_id(self):
        max_id = 0
        for line in self.text.splitlines():
            parsed = parse_playbook_line(line)
            if not parsed:
                continue
            id_match = re.search(r"-(\d+)$", parsed["id"])
            if id_match:
                max_id = max(max_id, int(id_match.group(1)))
        self.next_global_id = max_id + 1

    def save(self, path: str | None = None):
        target = path or self.path
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        Path(target).write_text(self.text, encoding="utf-8")

    def list_entries(self) -> list[PlaybookEntry]:
        entries: list[PlaybookEntry] = []
        current_section = "others"
        for line in self.text.splitlines():
            if line.strip().startswith("##"):
                current_section = _header_to_section(line)
                continue
            parsed = parse_playbook_line(line)
            if parsed:
                entries.append(
                    PlaybookEntry(
                        id=parsed["id"],
                        helpful=parsed["helpful"],
                        harmful=parsed["harmful"],
                        content=parsed["content"],
                        section=current_section,
                    )
                )
        return entries

    def get_entry(self, bullet_id: str) -> PlaybookEntry | None:
        for entry in self.list_entries():
            if entry.id == bullet_id:
                return entry
        return None

    def _rebuild_from_entries(self, entries: list[PlaybookEntry]):
        grouped: dict[str, list[PlaybookEntry]] = {section: [] for section in SECTION_HEADERS}
        for entry in entries:
            grouped.setdefault(normalize_section_name(entry.section), []).append(entry)

        lines: list[str] = []
        for idx, section in enumerate(SECTION_HEADERS):
            lines.append(get_section_header(section))
            lines.extend(entry.to_line() for entry in grouped.get(section, []))
            if idx < len(SECTION_HEADERS) - 1:
                lines.append("")

        self.text = "\n".join(lines).strip()
        self._sync_next_id()

    def retrieve_for_prompt(self) -> str:
        if not self.list_entries():
            return "(Playbook为空，暂无操作经验)"
        return self.text

    def get_stats(self) -> dict:
        stats = {
            "total_bullets": 0,
            "high_performing": 0,
            "problematic": 0,
            "unused": 0,
            "by_section": {},
        }
        for entry in self.list_entries():
            stats["total_bullets"] += 1
            if entry.helpful > 5 and entry.harmful < 2:
                stats["high_performing"] += 1
            elif entry.harmful >= entry.helpful and entry.harmful > 0:
                stats["problematic"] += 1
            elif entry.helpful + entry.harmful == 0:
                stats["unused"] += 1

            bucket = stats["by_section"].setdefault(
                entry.section,
                {"count": 0, "helpful": 0, "harmful": 0},
            )
            bucket["count"] += 1
            bucket["helpful"] += entry.helpful
            bucket["harmful"] += entry.harmful
        return stats

    def find_similar_entry(
        self,
        content: str,
        *,
        section: str | None = None,
        similarity_threshold: float = 0.88,
    ) -> PlaybookEntry | None:
        normalized_section = normalize_section_name(section) if section else None
        best_match: PlaybookEntry | None = None
        best_score = 0.0
        for entry in self.list_entries():
            if normalized_section and entry.section != normalized_section:
                continue
            score = text_similarity(entry.content, content)
            if score >= similarity_threshold and score > best_score:
                best_match = entry
                best_score = score
        return best_match

    def update_bullet_counts(self, bullet_tags: list[dict]):
        if not bullet_tags:
            return

        tag_totals: dict[str, dict[str, int]] = defaultdict(lambda: {"helpful": 0, "harmful": 0})
        for tag in bullet_tags:
            if not isinstance(tag, dict):
                continue
            bullet_id = tag.get("id")
            label = tag.get("tag", "neutral")
            if not bullet_id:
                continue
            if label == "helpful":
                tag_totals[bullet_id]["helpful"] += 1
            elif label == "harmful":
                tag_totals[bullet_id]["harmful"] += 1

        if not tag_totals:
            return

        entries = self.list_entries()
        for entry in entries:
            totals = tag_totals.get(entry.id)
            if not totals:
                continue
            entry.helpful += totals["helpful"]
            entry.harmful += totals["harmful"]
        self._rebuild_from_entries(entries)

    def upsert_entry(
        self,
        *,
        section: str,
        content: str,
        helpful: int = 0,
        harmful: int = 0,
        similarity_threshold: float = 0.88,
    ) -> tuple[str, bool]:
        target_section = normalize_section_name(section)
        existing = self.find_similar_entry(
            content,
            section=target_section,
            similarity_threshold=similarity_threshold,
        )
        entries = self.list_entries()

        if existing is not None:
            for entry in entries:
                if entry.id == existing.id:
                    entry.helpful += helpful
                    entry.harmful += harmful
                    break
            self._rebuild_from_entries(entries)
            return existing.id, False

        new_id = f"{get_section_slug(target_section)}-{self.next_global_id:05d}"
        self.next_global_id += 1
        entries.append(
            PlaybookEntry(
                id=new_id,
                helpful=helpful,
                harmful=harmful,
                content=content,
                section=target_section,
            )
        )
        self._rebuild_from_entries(entries)
        return new_id, True

    def apply_operations(self, operations: list[dict]):
        if not operations:
            return

        entries = self.list_entries()
        entry_map = {entry.id: entry for entry in entries}

        for op in operations:
            if not isinstance(op, dict):
                continue

            op_type = op.get("type")
            if op_type == "ADD" and op.get("content"):
                section = op.get("section", "others")
                helpful = int(op.get("helpful", 0))
                harmful = int(op.get("harmful", 0))
                similarity_threshold = float(op.get("similarity_threshold", 0.88))
                self.upsert_entry(
                    section=section,
                    content=op["content"],
                    helpful=helpful,
                    harmful=harmful,
                    similarity_threshold=similarity_threshold,
                )
                entry_map = {entry.id: entry for entry in self.list_entries()}
            elif op_type == "DELETE" and op.get("id") in entry_map:
                del entry_map[op["id"]]
            elif op_type == "UPDATE_COUNTS" and op.get("id") in entry_map:
                entry = entry_map[op["id"]]
                entry.helpful += int(op.get("helpful_delta", 0))
                entry.harmful += int(op.get("harmful_delta", 0))

        self._rebuild_from_entries(list(entry_map.values()))

    def add_insight(
        self,
        content: str,
        section: str = "strategies_and_insights",
        helpful: int = 0,
        harmful: int = 0,
        similarity_threshold: float = 0.88,
    ) -> tuple[str, bool]:
        return self.upsert_entry(
            section=section,
            content=content,
            helpful=helpful,
            harmful=harmful,
            similarity_threshold=similarity_threshold,
        )

    def prune(self, min_ratio: float = 1.0, min_harmful: int = 1) -> int:
        del min_ratio
        kept: list[PlaybookEntry] = []
        removed = 0
        for entry in self.list_entries():
            if entry.harmful >= entry.helpful and entry.harmful >= min_harmful:
                removed += 1
                continue
            kept.append(entry)
        self._rebuild_from_entries(kept)
        return removed

    def delete_entries(self, entry_ids: list[str]) -> int:
        entry_id_set = set(entry_ids)
        kept = [entry for entry in self.list_entries() if entry.id not in entry_id_set]
        removed = len(self.list_entries()) - len(kept)
        self._rebuild_from_entries(kept)
        return removed

    def extract_bullets_by_ids(self, bullet_ids: list[str]) -> str:
        if not bullet_ids:
            return "(No bullets used)"
        bullet_id_set = set(bullet_ids)
        found = [entry.to_line() for entry in self.list_entries() if entry.id in bullet_id_set]
        return "\n".join(found) if found else "(Referenced bullet IDs not found)"


class PlaybookStore:
    """
    Versioned store with active/candidate/snapshot layers.
    """

    def __init__(
        self,
        *,
        active_path: str,
        candidate_path: str | None = None,
        snapshot_dir: str | None = None,
    ):
        self.active_path = active_path
        self.candidate_path = candidate_path or self._default_candidate_path(active_path)
        self.snapshot_dir = snapshot_dir or self._default_snapshot_dir(active_path)
        self.active = Playbook(path=self.active_path)
        self.candidate = Playbook(path=self.candidate_path)

    @staticmethod
    def _default_candidate_path(active_path: str) -> str:
        path = Path(active_path)
        return str(path.with_name(f"{path.stem}_candidate{path.suffix or '.txt'}"))

    @staticmethod
    def _default_snapshot_dir(active_path: str) -> str:
        return str(Path(active_path).parent / "playbook_snapshots")

    def save(self):
        self.active.save(self.active_path)
        self.candidate.save(self.candidate_path)

    def snapshot(self, label: str):
        snapshot_dir = Path(self.snapshot_dir)
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.active.save(str(snapshot_dir / f"active_{label}.txt"))
        self.candidate.save(str(snapshot_dir / f"candidate_{label}.txt"))

    def get_stats(self) -> dict:
        return {
            "active": self.active.get_stats(),
            "candidate": self.candidate.get_stats(),
        }

    def update_active_bullet_feedback(self, bullet_tags: list[dict]):
        self.update_bullet_feedback(bullet_tags)

    def update_bullet_feedback(self, bullet_tags: list[dict]) -> dict:
        active_tags = []
        candidate_tags = []
        for tag in bullet_tags:
            if not isinstance(tag, dict) or not tag.get("id"):
                continue

            normalized = {"id": tag["id"], "tag": tag.get("tag", "neutral")}
            store = tag.get("store") or tag.get("source_store") or "active"
            if store == "candidate":
                candidate_tags.append(normalized)
            else:
                active_tags.append(normalized)

        if active_tags:
            self.active.update_bullet_counts(active_tags)
        if candidate_tags:
            self.candidate.update_bullet_counts(candidate_tags)

        return {
            "active_updates": len(active_tags),
            "candidate_updates": len(candidate_tags),
        }

    def add_candidate_insights(
        self,
        insights: list[dict],
        *,
        novelty_threshold: float = 0.70,
        dedup_similarity_threshold: float = 0.88,
        max_additions: int | None = None,
    ) -> dict:
        added = 0
        updated = 0
        skipped = 0
        created_ids: list[str] = []

        for insight in insights:
            if max_additions is not None and added >= max_additions:
                skipped += 1
                continue

            content = (insight.get("content") or "").strip()
            if not content:
                skipped += 1
                continue

            section = insight.get("section", "strategies_and_insights")

            active_match = self.active.find_similar_entry(
                content,
                similarity_threshold=novelty_threshold,
            )
            if active_match is not None:
                skipped += 1
                continue

            candidate_match = self.candidate.find_similar_entry(
                content,
                similarity_threshold=dedup_similarity_threshold,
            )
            if candidate_match is not None:
                self.candidate.apply_operations(
                    [
                        {
                            "type": "UPDATE_COUNTS",
                            "id": candidate_match.id,
                            "helpful_delta": 1,
                            "harmful_delta": 0,
                        }
                    ]
                )
                updated += 1
                created_ids.append(candidate_match.id)
                continue

            bullet_id, created = self.candidate.add_insight(
                content=content,
                section=section,
                helpful=1,
                harmful=0,
                similarity_threshold=dedup_similarity_threshold,
            )
            if created:
                added += 1
            else:
                updated += 1
            created_ids.append(bullet_id)

        return {
            "added": added,
            "updated": updated,
            "skipped": skipped,
            "candidate_ids": created_ids,
        }

    def promote_candidates(
        self,
        *,
        helpful_threshold: int = 3,
        helpful_margin: int = 2,
        max_promotions: int = 4,
        active_max_bullets: int = 80,
        dedup_similarity_threshold: float = 0.88,
    ) -> dict:
        promoted = 0
        removed_ids: list[str] = []
        active_stats = self.active.get_stats()

        candidate_entries = sorted(
            self.candidate.list_entries(),
            key=lambda item: (item.helpful - item.harmful, item.helpful, -item.harmful),
            reverse=True,
        )

        for entry in candidate_entries:
            if promoted >= max_promotions:
                break
            if active_stats["total_bullets"] >= active_max_bullets:
                break
            if entry.helpful < helpful_threshold:
                continue
            if entry.helpful - entry.harmful < helpful_margin:
                continue

            self.active.add_insight(
                content=entry.content,
                section=entry.section,
                helpful=entry.helpful,
                harmful=entry.harmful,
                similarity_threshold=dedup_similarity_threshold,
            )
            removed_ids.append(entry.id)
            promoted += 1
            active_stats = self.active.get_stats()

        if removed_ids:
            self.candidate.delete_entries(removed_ids)

        return {"promoted": promoted, "removed_candidate_ids": removed_ids}

    def prune_active(self, min_harmful: int = 2) -> int:
        return self.active.prune(min_harmful=min_harmful)
