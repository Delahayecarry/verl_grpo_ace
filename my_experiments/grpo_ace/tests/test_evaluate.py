from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from my_experiments.grpo_ace.eval import evaluate as evaluate_mod


class EvaluateTest(unittest.TestCase):
    def test_evaluate_with_model_returns_summary_and_details(self):
        scenario = {
            "id": "scene-1",
            "type": "collision_resolution",
            "difficulty": "easy",
            "query": "解决净高冲突",
            "reference_standards": ["GB50016"],
            "entities": {},
        }
        prompt_bundle = {
            "system_prompt": "system",
            "user_prompt": "user",
            "retrieved_entries": [
                {
                    "id": "cand-00001",
                    "section": "strategies_and_insights",
                    "content": "当处理净高冲突时，应该先查规范再闭环验证。",
                    "score": 0.93,
                    "source_store": "candidate",
                }
            ],
            "retrieved_bullet_ids": ["cand-00001"],
            "retrieved_bullet_refs": [{"id": "cand-00001", "store": "candidate"}],
            "retrieved_active_bullet_ids": [],
            "retrieved_candidate_bullet_ids": ["cand-00001"],
        }
        rollout_results = [
            {
                "tool_accuracy": 1.0,
                "task_completed": 1.0,
                "collision_resolution_rate": 1.0,
                "reward": 1.0,
                "num_steps": 2,
                "scenario_id": "scene-1",
                "scenario_type": "collision_resolution",
                "difficulty": "easy",
                "trajectory": [],
                "messages": [],
                "sample_idx": 0,
            },
            {
                "tool_accuracy": 0.5,
                "task_completed": 0.0,
                "collision_resolution_rate": 0.0,
                "reward": 0.0,
                "num_steps": 4,
                "scenario_id": "scene-1",
                "scenario_type": "collision_resolution",
                "difficulty": "easy",
                "trajectory": [],
                "messages": [],
                "sample_idx": 1,
            },
        ]
        state = {"idx": 0}

        def fake_run_single_rollout(**kwargs):
            result = dict(rollout_results[state["idx"]])
            state["idx"] += 1
            return result

        with (
            mock.patch.object(evaluate_mod, "load_jsonl", return_value=[scenario]),
            mock.patch.object(evaluate_mod, "build_prompt_bundle", return_value=prompt_bundle),
            mock.patch.object(
                evaluate_mod,
                "_build_prompt_formatter",
                return_value=lambda _messages, _tools: "formatted-prompt",
            ),
            mock.patch.object(
                evaluate_mod,
                "_build_text_generator",
                return_value=("mock", lambda _prompt: ""),
            ),
            mock.patch.object(evaluate_mod, "_run_single_rollout", side_effect=fake_run_single_rollout),
        ):
            summary, details = evaluate_mod.evaluate_with_model(
                model_path="mock-model",
                test_path="unused.jsonl",
                playbook_path="active.txt",
                candidate_playbook_path="candidate.txt",
                group_size=2,
            )

        self.assertIsInstance(summary, dict)
        self.assertAlmostEqual(summary["tool_accuracy"], 0.75)
        self.assertAlmostEqual(summary["completion_rate"], 0.5)
        self.assertEqual(len(details), 2)
        self.assertAlmostEqual(details[0]["group_advantage_proxy"], 1.0)
        self.assertAlmostEqual(details[1]["group_advantage_proxy"], -1.0)
        self.assertEqual(details[0]["group_advantage_source"], "eval_reward_zscore_proxy")
        self.assertEqual(
            details[0]["retrieved_bullet_refs"],
            [{"id": "cand-00001", "store": "candidate"}],
        )
        self.assertEqual(details[0]["retrieved_candidate_bullet_ids"], ["cand-00001"])


if __name__ == "__main__":
    unittest.main()
