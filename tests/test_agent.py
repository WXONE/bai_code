import json
import sys
import tempfile
import unittest
from pathlib import Path


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from agent import KnowledgeStore, build_evidence, build_messages, canonical_category


class EvidenceTests(unittest.TestCase):
    def test_high_confidence_prediction_has_low_uncertainty(self):
        evidence = build_evidence(["plant", "animal", "combined"], [0.8, 0.12, 0.08])
        self.assertEqual(evidence["primary_category"], "plant")
        self.assertEqual(evidence["uncertainty"], "low")
        self.assertAlmostEqual(evidence["margin"], 0.68)

    def test_ambiguous_prediction_preserves_alternatives(self):
        evidence = build_evidence(["plant", "animal", "combined"], [0.42, 0.36, 0.22])
        self.assertEqual(evidence["uncertainty"], "high")
        self.assertEqual(len(evidence["ranked_categories"]), 3)

    def test_category_alias(self):
        self.assertEqual(canonical_category("chinese_characters"), "Chinese character")


class GroundingTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            {
                "record_id": "plant_1",
                "category": "plant",
                "supported_claims": ["A supported statement"],
                "visual_cues": ["Leaves"],
                "design_operations": ["Preserve branching"],
                "caution_rules": ["Do not infer species"],
                "sources": [{"source_id": "s1", "citation": "Source one"}],
            },
            {
                "record_id": "animal_1",
                "category": "animal",
                "supported_claims": ["Another supported statement"],
                "visual_cues": ["Body contour"],
                "design_operations": ["Preserve silhouette"],
                "caution_rules": ["Do not infer symbolism"],
                "sources": [{"source_id": "s2", "citation": "Source two"}],
            },
        ]

    def test_medium_uncertainty_retrieves_two_categories(self):
        evidence = build_evidence(["plant", "animal", "combined"], [0.55, 0.30, 0.15])
        retrieved = KnowledgeStore(self.records).retrieve(evidence)
        self.assertEqual({item["record_id"] for item in retrieved}, {"plant_1", "animal_1"})

    def test_grounded_prompt_contains_record_and_citation_rule(self):
        evidence = build_evidence(["plant", "animal"], [0.8, 0.2])
        messages = build_messages(evidence, [self.records[0]])
        prompt = messages[1]["content"]
        self.assertIn("plant_1", prompt)
        self.assertIn("Cite every sourced statement", prompt)

    def test_store_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "knowledge.json"
            path.write_text(json.dumps({"records": [{"record_id": "bad"}]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                KnowledgeStore.load(path)


if __name__ == "__main__":
    unittest.main()
