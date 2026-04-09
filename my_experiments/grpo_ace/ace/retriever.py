"""
Retriever for ACE outer-service playbooks.
"""

from __future__ import annotations

from dataclasses import dataclass

from .playbook import Playbook, PlaybookEntry, text_similarity


SCENARIO_SECTION_HINTS = {
    "collision_resolution": {"strategies_and_insights", "tool_calling_patterns"},
    "change_order": {"tool_calling_patterns", "constraint_rules"},
    "spec_compliance": {"constraint_rules", "domain_knowledge"},
    "spatial_arrangement": {"constraint_rules", "strategies_and_insights"},
    "multi_discipline": {"strategies_and_insights", "constraint_rules"},
}


@dataclass
class RetrieverConfig:
    top_k: int = 3
    max_bullets_per_scenario: int = 6
    min_score_to_inject: float = 0.35
    duplicate_suppression_threshold: float = 0.85
    scenario_type_aware: bool = True


class PlaybookRetriever:
    def __init__(self, config: RetrieverConfig | None = None):
        self.config = config or RetrieverConfig()

    def retrieve(self, playbook: Playbook, scenario: dict) -> list[dict]:
        return self.retrieve_from_playbooks([("active", playbook)], scenario)

    def retrieve_from_playbooks(
        self,
        playbooks: list[tuple[str, Playbook]],
        scenario: dict,
    ) -> list[dict]:
        scored = []
        for store_name, playbook in playbooks:
            entries = playbook.list_entries()
            if not entries:
                continue

            for entry in entries:
                score = self._score_entry(entry, scenario)
                if score <= 0:
                    continue
                scored.append(
                    {
                        "id": entry.id,
                        "section": entry.section,
                        "content": entry.content,
                        "helpful": entry.helpful,
                        "harmful": entry.harmful,
                        "score": round(score, 4),
                        "source_store": store_name,
                    }
                )

        scored.sort(
            key=lambda item: (item["score"], item["source_store"] == "active"),
            reverse=True,
        )
        selected: list[dict] = []
        for candidate in scored:
            if candidate["score"] < self.config.min_score_to_inject:
                continue
            if len(selected) >= self.config.max_bullets_per_scenario:
                break

            is_duplicate = False
            for kept in selected:
                if text_similarity(candidate["content"], kept["content"]) >= self.config.duplicate_suppression_threshold:
                    is_duplicate = True
                    break
            if is_duplicate:
                continue

            selected.append(candidate)
            if len(selected) >= self.config.top_k:
                break

        return selected

    def _score_entry(self, entry: PlaybookEntry, scenario: dict) -> float:
        query = scenario.get("query", "")
        scenario_type = scenario.get("type", "")
        reference_standards = scenario.get("reference_standards") or []
        entities = scenario.get("entities") or {}

        searchable_parts = [query, scenario_type]
        searchable_parts.extend(reference_standards)
        for entity_data in entities.values():
            searchable_parts.extend(str(value) for value in entity_data.values())
        scenario_text = " ".join(str(part) for part in searchable_parts if part)

        overlap_score = min(0.45, 2.5 * text_similarity(entry.content, scenario_text))
        helpful_bias = min(0.25, 0.05 * entry.helpful)
        harmful_penalty = min(0.25, 0.06 * entry.harmful)

        scenario_bonus = 0.0
        if self.config.scenario_type_aware and scenario_type:
            lowered_content = entry.content.lower()
            if scenario_type.lower() in lowered_content:
                scenario_bonus += 0.22
            hinted_sections = SCENARIO_SECTION_HINTS.get(scenario_type, set())
            if entry.section in hinted_sections:
                scenario_bonus += 0.08

        standard_bonus = 0.0
        lowered_content = entry.content.lower()
        for standard in reference_standards:
            if str(standard).lower() in lowered_content:
                standard_bonus = 0.12
                break

        cleanliness_bonus = 0.04 if entry.harmful == 0 else 0.0
        return max(0.0, overlap_score + helpful_bias + scenario_bonus + standard_bonus + cleanliness_bonus - harmful_penalty)
